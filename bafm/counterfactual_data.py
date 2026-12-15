"""Episode NPZ shard를 제한된 메모리로 읽는 counterfactual dataset.

Train/validation reader는 oracle 경로를 열지 않는다. 매 epoch의 episode block과
그 안의 snapshot 순서를 seed로 정하며, 대조군별 같은 batch를 재현한다.
"""
from collections import OrderedDict
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from bafm.counterfactual_predictor import FEATURE_VERSION, SCALAR_DIM


KEYS = ('patches','scalars','prior_upper','prior_bounds','posterior_bounds','costs',
        'valid','executed_mask','executed_gain','feedback_valid','source_id',
        'map_index','seed','step','feedback_acquisition_step','episode_id','map_local_index')


def _resolve(root, relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root):raise ValueError('Shard path escapes the dataset directory')
    return path


def validate_shard(data, episode, lag):
    if set(KEYS)-set(data):raise ValueError('Missing production shard arrays')
    if any('oracle' in key.lower() for key in data):raise ValueError('Oracle must be physically separate')
    valid=data['valid']
    if valid.ndim!=2 or not all(valid.shape):raise ValueError('Empty shard')
    rows,candidates=valid.shape
    shapes={'patches':(rows,candidates,3,33,33),'scalars':(rows,candidates,SCALAR_DIM),
        'prior_bounds':(rows,candidates,2),'posterior_bounds':(rows,candidates,2)}
    for key in ('prior_upper','costs','valid','executed_mask','executed_gain'):shapes[key]=(rows,candidates)
    for key in ('feedback_valid','source_id','map_index','seed','step','feedback_acquisition_step','episode_id','map_local_index'):shapes[key]=(rows,)
    for key in KEYS:
        value=data[key]
        if value.shape!=shapes[key] or value.dtype.kind not in 'biuf' or not np.isfinite(value).all():
            raise ValueError(f'Invalid shard array {key}')
    for key in ('valid','executed_mask','feedback_valid'):
        if data[key].dtype.kind!='b':raise ValueError('Masks must be boolean')
    for key in ('source_id','map_index','seed','step','feedback_acquisition_step','episode_id','map_local_index'):
        if data[key].dtype.kind not in 'iu' or np.any(data[key] < (-1 if key=='feedback_acquisition_step' else 0)):
            raise ValueError('Invalid identity column')
    for key,expected in (('episode_id',episode['episode_id']),('source_id',episode['episode_id']),
                         ('map_index',episode['map_id']),('map_local_index',episode['map_local_index'])):
        if not np.all(data[key]==expected):raise ValueError(f'Shard/manifest identity mismatch: {key}')
    if rows!=episode['rows'] or len(np.unique(data['step']))!=rows:
        raise ValueError('Shard row count or snapshot identity differs')
    if len(np.unique(data['seed']))!=1 or ('seed' in episode and not np.all(data['seed']==episode['seed'])):
        raise ValueError('Episode seed identity differs')
    if not valid.any(axis=1).all() or np.any(data['executed_mask']&~valid) or not np.all(data['executed_mask'].sum(axis=1)==1):
        raise ValueError('Every retained snapshot requires one executed edge')
    prior,post=data['prior_bounds'],data['posterior_bounds']
    if (np.any(prior[valid]<0) or np.any(prior[valid,0]>prior[valid,1])
            or not np.allclose(data['prior_upper'][valid],prior[valid,1],rtol=0,atol=1e-8)
            or np.any(post[valid,0]<prior[valid,0]-1e-7) or np.any(post[valid,1]>prior[valid,1]+1e-7)
            or np.any(post[valid,0]>post[valid,1]+1e-7) or np.any(data['costs'][valid]<0)):
        raise ValueError('Invalid nested bounds/costs')
    chosen=data['executed_mask'];gain=data['executed_gain']
    if np.any(gain[chosen]<post[chosen,0]-1e-7) or np.any(gain[chosen]>post[chosen,1]+1e-7):
        raise ValueError('Actual executed label contradicts bounds')
    available=data['feedback_valid']
    if (np.any(data['feedback_acquisition_step'][available]!=data['step'][available]+lag)
            or np.any(data['feedback_acquisition_step'][~available]!=-1)
            or not np.array_equal(post[~available],prior[~available])):
        raise ValueError('Invalid feedback acquisition/censoring')
    for value in data.values():value.flags.writeable=False


class ShardedData:
    def __init__(self, directory, cache_shards=32):
        self.root=Path(directory).resolve()
        if type(cache_shards) is not int or cache_shards<1:raise ValueError('Positive cache_shards required')
        self.cache_shards=cache_shards;self.cache=OrderedDict();self.verified={}
        self.peak_cached_shards=0;self.peak_cached_bytes=0;self.shard_loads=0
        raw=(self.root/'manifest.json').read_bytes()
        self.manifest_sha256=hashlib.sha256(raw).hexdigest()
        self.manifest=json.loads(raw)
        m=self.manifest
        if m.get('schema')!='counterfactual_shards_v1' or not m.get('complete') or m.get('plan_kind')!='edge':
            raise ValueError('Complete edge shard manifest required')
        if m.get('feature_version')!=FEATURE_VERSION or m.get('scalar_dimension')!=SCALAR_DIM:
            raise ValueError('Feature version mismatch')
        if type(m.get('feedback_lag')) is not int or m['feedback_lag']<1:raise ValueError('Invalid feedback lag')
        if not np.isfinite(m['gain_weight']) or m['gain_weight']<=0:raise ValueError('Invalid gain weight')
        self.partitions={name:[] for name in ('train','validation','test')}
        self.episodes={};layouts={name:set() for name in self.partitions};map_layout={};shard_paths=set()
        for episode in m['episodes']:
            eid=episode['episode_id'];part=episode['partition']
            if type(eid) is not int or eid<0 or eid in self.episodes or part not in self.partitions:
                raise ValueError('Invalid/duplicate episode identity or partition')
            if type(episode['rows']) is not int or episode['rows']<1:raise ValueError('Empty retained episode')
            if part!='test' and any(key in episode for key in ('oracle','oracle_sha256')):
                raise ValueError('Only test episodes may have an oracle sidecar')
            path=_resolve(self.root,episode['shard'])
            if str(path) in shard_paths:raise ValueError('An episode shard is duplicated')
            shard_paths.add(str(path))
            key=episode['map_id'];layout=episode['layout_sha256']
            if key in map_layout and map_layout[key]!=layout:raise ValueError('Global map identity has conflicting layouts')
            map_layout[key]=layout;layouts[part].add(layout)
            self.episodes[eid]=episode;self.partitions[part].append(eid)
        for part,eids in self.partitions.items():
            eids.sort()
            if not eids or set(m['split_layouts'][part])!=layouts[part]:raise ValueError('Split layout manifest differs from episode membership')
        if m.get('expected_episodes')!={part:len(ids) for part,ids in self.partitions.items()}:
            raise ValueError('Expected episode counts differ from manifest membership')
        if any(layouts[a]&layouts[b] for a,b in (('train','validation'),('train','test'),('validation','test'))):
            raise ValueError('Canonical layout leakage across partitions')
        self.layout_sets=layouts
        self.counts={part:sum(self.episodes[e]['rows'] for e in eids) for part,eids in self.partitions.items()}

    def check_unchanged(self):
        if hashlib.sha256((self.root/'manifest.json').read_bytes()).hexdigest()!=self.manifest_sha256:
            raise ValueError('Dataset manifest changed during training')
        for path,(signature,_) in self.verified.items():
            stat=Path(path).stat()
            if (stat.st_size,stat.st_mtime_ns)!=signature:raise ValueError('Previously verified shard changed')

    def load(self, episode_id):
        episode=self.episodes[episode_id];path=_resolve(self.root,episode['shard'])
        stat=path.stat();signature=(stat.st_size,stat.st_mtime_ns)
        verified=self.verified.get(str(path))
        if verified and verified[0]!=signature:raise ValueError('Previously verified shard changed')
        if episode_id in self.cache:
            self.cache.move_to_end(episode_id);return self.cache[episode_id]
        raw=path.read_bytes()
        if not verified:
            digest=hashlib.sha256(raw).hexdigest()
            if digest!=episode['shard_sha256']:raise ValueError('Shard checksum mismatch')
            self.verified[str(path)]=(signature,digest)
        with np.load(BytesIO(raw),allow_pickle=False) as archive:
            if any('oracle' in key.lower() for key in archive.files):raise ValueError('Oracle field in training shard')
            data={key:archive[key].copy() for key in KEYS}
        validate_shard(data,episode,self.manifest['feedback_lag'])
        self.shard_loads+=1;self.cache[episode_id]=data
        while len(self.cache)>self.cache_shards:self.cache.popitem(last=False)
        self.peak_cached_shards=max(self.peak_cached_shards,len(self.cache))
        self.peak_cached_bytes=max(self.peak_cached_bytes,sum(v.nbytes for d in self.cache.values() for v in d.values()))
        return data

    def iter_batches(self, partition, batch_size, *, seed=0, epoch=0, shuffle=False, block_shards=32):
        """episode block shuffle → block 내부 row shuffle; 마지막 batch도 버리지 않는다."""
        if min(batch_size,block_shards)<1:raise ValueError('Positive batch/block size required')
        episodes=np.asarray(self.partitions[partition],dtype=np.int64)
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
        if shuffle:episodes=rng.permutation(episodes)
        for offset in range(0,len(episodes),block_shards):
            ids=episodes[offset:offset+block_shards]
            shards=[self.load(int(eid)) for eid in ids]
            block={key:np.concatenate([data[key] for data in shards],axis=0) for key in KEYS}
            order=rng.permutation(len(block['step'])) if shuffle else np.arange(len(block['step']))
            for start in range(0,len(order),batch_size):
                rows=order[start:start+batch_size]
                yield {key:value[rows] for key,value in block.items()}

    def metadata(self, partition):
        """Feature tensor 없이 작은 label/identity 배열만 모은다."""
        keys=[key for key in KEYS if key not in ('patches','scalars')]
        rows={key:[] for key in keys}
        for eid in self.partitions[partition]:
            data=self.load(eid)
            for key in keys:rows[key].append(data[key])
        return {key:np.concatenate(values,axis=0) for key,values in rows.items()}

    def oracle_test_only(self):
        """훈련 완료 후 evaluator에서만 호출한다. 각 test oracle 파일은 한 번 읽는다."""
        rows=[]
        for eid in self.partitions['test']:
            episode=self.episodes[eid];data=self.load(eid)
            raw=_resolve(self.root,episode['oracle']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=episode['oracle_sha256']:raise ValueError('Test oracle checksum mismatch')
            with np.load(BytesIO(raw),allow_pickle=False) as archive:
                for key in ('source_id','map_index','seed','step','episode_id','valid'):
                    if not np.array_equal(archive[key],data[key]):raise ValueError('Test oracle identity mismatch')
                oracle=archive['oracle_gain'].copy()
            if oracle.shape!=data['valid'].shape or not np.isfinite(oracle).all() or np.any(oracle[data['valid']]<0):
                raise ValueError('Invalid test oracle values')
            rows.append(oracle)
        return np.concatenate(rows,axis=0)

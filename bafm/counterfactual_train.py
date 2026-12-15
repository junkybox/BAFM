"""동일 입력/초기화로 edge gain predictor의 feedback 효과를 검증한다.

Integration 및 layout-disjoint production dataset을 지원한다. Workers는
관측 기반 training arrays만 읽고, 전체 checkpoint 선택 뒤 evaluator가
별도 test oracle를 읽는다. Predictor 결과는 closed-loop 탐사 성능이 아니다.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import csv
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch

from bafm.counterfactual_predictor import FEATURE_VERSION, SCALAR_DIM, GainPredictor, feedback_loss
from bafm.counterfactual_data import ShardedData
from bafm.paths import PROJECT_ROOT, project_path, validate_output


MODES = ('executed', 'interval', 'pairwise')
ARRAY_KEYS = ('patches', 'scalars', 'prior_upper', 'prior_bounds', 'posterior_bounds',
              'costs', 'valid', 'executed_mask', 'executed_gain', 'feedback_valid',
              'source_id', 'map_index', 'seed', 'step', 'feedback_acquisition_step')


def _json(path, value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): value.update(block)
    return value.hexdigest()


def _state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_config(cfg):
    purpose=cfg.get('purpose')
    if purpose not in ('development_map_integration_only','layout_diversity_integration','layout_diversity_production'):
        raise ValueError('Unknown counterfactual training purpose')
    if tuple(cfg.get('modes', [])) != MODES:
        raise ValueError('All three predefined controls must be run in the same order')
    for key in ('epochs','batch_size','hidden','torch_threads'):
        if type(cfg.get(key)) is not int or cfg[key] < (4 if key == 'hidden' else 1):
            raise ValueError(f'Invalid {key}')
    for key in ('learning_rate','gradient_clip','interval_weight','pair_weight'):
        value = cfg.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid {key}')
    seeds = cfg.get('model_seeds', [])
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('Unique nonnegative model seeds required')
    if purpose=='development_map_integration_only':
        split = cfg.get('map_split', {})
        if set(split) != {'train','validation','test'} or any(not v for v in split.values()):
            raise ValueError('Explicit train/validation/test maps required')
        flat = [m for values in split.values() for m in values]
        if any(type(m) is not int or m < 0 for m in flat) or len(flat) != len(set(flat)):
            raise ValueError('Map split must be disjoint')
    else:
        if 'map_split' in cfg:raise ValueError('Sharded splits must come from the immutable episode manifest')
        for key in ('cache_shards','block_shards','min_training_episodes','min_validation_episodes','min_test_episodes'):
            if type(cfg.get(key)) is not int or cfg[key]<1:raise ValueError(f'Invalid {key}')
        if purpose=='layout_diversity_production':
            if cfg['epochs']<200 or cfg['min_training_episodes']<5000 or cfg['min_validation_episodes']<500 or cfg['min_test_episodes']<20:
                raise ValueError('Production requires at least 5,000 train / 500 validation / 20 test episodes and 200 epochs')
            if seeds!=[0,1,2]:raise ValueError('Production comparison requires the predefined model seeds [0, 1, 2]')
    return cfg


def load_training(dataset, cfg):
    """Oracle 파일을 열거나 hash하지 않는 유일한 training data loader."""
    dataset = Path(dataset)
    manifest = json.loads((dataset/'manifest.json').read_text(encoding='utf-8'))
    if not manifest.get('complete') or manifest.get('plan_kind') != 'edge':
        raise ValueError('Complete edge-only dataset required')
    if manifest.get('feature_version') != FEATURE_VERSION or manifest.get('scalar_dimension') != SCALAR_DIM:
        raise ValueError('Feature version or scalar dimensions differ')
    expected = manifest['files_sha256']['train_data.npz']
    if _sha(dataset/'train_data.npz') != expected: raise ValueError('Training array hash mismatch')
    with np.load(dataset/'train_data.npz', allow_pickle=False) as archive:
        if any('oracle' in name.lower() for name in archive.files):
            raise ValueError('Oracle fields must not be stored with training arrays')
        missing = set(ARRAY_KEYS)-set(archive.files)
        if missing: raise ValueError(f'Missing training arrays: {sorted(missing)}')
        data = {name:archive[name].copy() for name in ARRAY_KEYS}
    valid = data['valid']
    if valid.ndim != 2 or not all(valid.shape): raise ValueError('Empty or malformed valid mask')
    b,n = valid.shape
    shapes = {'patches':(b,n,3,33,33),'scalars':(b,n,SCALAR_DIM),
              'prior_bounds':(b,n,2),'posterior_bounds':(b,n,2)}
    for key in ('prior_upper','costs','valid','executed_mask','executed_gain'): shapes[key]=(b,n)
    for key in ('feedback_valid','source_id','map_index','seed','step','feedback_acquisition_step'): shapes[key]=(b,)
    for name, array in data.items():
        if array.shape != shapes[name] or array.dtype.kind not in 'biuf' or not np.isfinite(array).all():
            raise ValueError(f'Invalid finite numeric array: {name}')
    for name in ('source_id','map_index','seed','step','feedback_acquisition_step'):
        if data[name].dtype.kind not in 'iu' or np.any(data[name] < (-1 if name=='feedback_acquisition_step' else 0)):
            raise ValueError(f'Invalid integer identity array: {name}')
    if any(data[k].dtype.kind != 'b' for k in ('valid','executed_mask','feedback_valid')):
        raise ValueError('Dataset masks must be boolean')
    if (not valid.any(axis=1).all() or np.any(data['executed_mask'] & ~valid)
            or not np.all(data['executed_mask'].sum(axis=1)==1)):
        raise ValueError('Every snapshot must have one valid executed edge')
    if any(np.any(data[k][valid] < 0) for k in ('prior_upper','costs','executed_gain')):
        raise ValueError('Negative gains or costs')
    prior,post = data['prior_bounds'],data['posterior_bounds']
    if (np.any(prior[valid,0] < 0) or np.any(prior[valid,0] > prior[valid,1])
            or not np.allclose(data['prior_upper'][valid],prior[valid,1],atol=1e-8,rtol=0)
            or np.any(post[valid,0] < prior[valid,0]-1e-7)
            or np.any(post[valid,1] > prior[valid,1]+1e-7)
            or np.any(post[valid,0] > post[valid,1]+1e-7)):
        raise ValueError('Invalid nested bounds')
    chosen = data['executed_mask']
    if (np.any(data['executed_gain'][chosen] < post[chosen,0]-1e-7)
            or np.any(data['executed_gain'][chosen] > post[chosen,1]+1e-7)):
        raise ValueError('Executed gain contradicts interval')
    feedback = data['feedback_valid']
    lag = manifest['feedback_lag']
    if type(lag) is not int or lag < 1: raise ValueError('Positive integer feedback lag required')
    if (np.any(data['feedback_acquisition_step'][feedback] != data['step'][feedback]+lag)
            or np.any(data['feedback_acquisition_step'][~feedback] != -1)
            or not np.array_equal(post[~feedback],prior[~feedback])):
        raise ValueError('Invalid fixed-lag censoring')
    ids = np.stack([data[k] for k in ('source_id','map_index','seed','step')],axis=1)
    if len(np.unique(ids,axis=0)) != b: raise ValueError('Duplicate snapshot identity')
    split = {name:np.flatnonzero(np.isin(data['map_index'], maps)) for name,maps in cfg['map_split'].items()}
    if any(not len(index) for index in split.values()): raise ValueError('Every split must contain snapshots')
    layout_sets = {}
    for name, maps in cfg['map_split'].items():
        layout_sets[name] = {manifest['layouts'][str(m)]['layout_sha256'] for m in maps}
    if any(layout_sets[a]&layout_sets[c] for a,c in (('train','validation'),('train','test'),('validation','test'))):
        raise ValueError('Canonical layout leakage across splits')
    gain_weight = float(manifest['gain_weight'])
    if not math.isfinite(gain_weight) or gain_weight <= 0: raise ValueError('Positive gain weight required')
    return data,manifest,split


def _seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True


def _sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def _batch(data, indices, device, gain_weight):
    names = ('patches','scalars','prior_upper','posterior_bounds','costs','valid',
             'executed_mask','executed_gain','feedback_valid')
    batch = {name:torch.as_tensor(data[name][indices],device=device) for name in names}
    batch['gain_weight'] = gain_weight
    return batch


def predict(model, data, indices, device, batch_size):
    model.eval(); outputs=[]
    _sync(device); started=time.perf_counter()
    with torch.inference_mode():
        for offset in range(0,len(indices),batch_size):
            batch=_batch(data,indices[offset:offset+batch_size],device,1.)
            values=model(batch['patches'],batch['scalars'],batch['prior_upper'])
            outputs.append(values.cpu().numpy())
    _sync(device)
    return np.concatenate(outputs,axis=0),time.perf_counter()-started


def executed_mse(prediction, data, indices):
    mask=data['executed_mask'][indices]&data['valid'][indices]
    errors=(prediction-data['executed_gain'][indices])[mask]
    if not len(errors): raise ValueError('Validation has no actual executed labels')
    return float(np.mean(errors**2))


def _device_worker(dataset, output, cfg, device, seeds):
    """한 spawn worker가 하나의 GPU만 소유하며 담당 seed의 세 대조군을 순차 학습한다."""
    torch.set_num_threads(cfg['torch_threads'])
    if device.startswith('cuda'): torch.cuda.set_device(torch.device(device))
    data,manifest,split=load_training(dataset,cfg)
    gain_weight=float(manifest['gain_weight']); results=[]
    for seed in seeds:
        _seed(seed); base=GainPredictor(hidden=cfg['hidden'])
        initial={k:v.detach().clone() for k,v in base.state_dict().items()}
        initial_hash=_state_hash(initial)
        rng=np.random.default_rng(seed)
        orders=[rng.permutation(split['train']) for _ in range(cfg['epochs'])]
        schedule_hash=hashlib.sha256(np.stack(orders).tobytes()).hexdigest()
        seed_root=Path(output)/f'seed_{seed}';seed_root.mkdir(parents=True,exist_ok=False)
        base=base.to(device)
        initial_prediction,initial_seconds=predict(base,data,split['test'],device,cfg['batch_size'])
        np.savez_compressed(seed_root/'untrained_test.npz',indices=split['test'],predicted_gain=initial_prediction)
        del base
        for mode in MODES:
            _seed(seed)
            model=GainPredictor(hidden=cfg['hidden']).to(device);model.load_state_dict(initial)
            optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
            directory=seed_root/mode;directory.mkdir(exist_ok=False)
            history=[];best=math.inf;best_epoch=None;steps=0
            started=time.perf_counter(); gradient_seconds=validation_seconds=0.
            for epoch,order in enumerate(orders,1):
                model.train(); totals={k:0. for k in ('loss','executed','prior','interval','pairwise')}
                counts={k:0 for k in ('executed_count','interval_count','pair_count')}
                _sync(device);epoch_started=time.perf_counter()
                for offset in range(0,len(order),cfg['batch_size']):
                    indices=order[offset:offset+cfg['batch_size']]
                    batch=_batch(data,indices,device,gain_weight)
                    optimizer.zero_grad(set_to_none=True)
                    prediction=model(batch['patches'],batch['scalars'],batch['prior_upper'])
                    details=feedback_loss(prediction,batch,mode,alpha=cfg['interval_weight'],
                                          pair_weight=cfg['pair_weight'],return_details=True)
                    loss=details['loss']
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
                    optimizer.step();steps+=1
                    for key in totals: totals[key]+=float(details[key].detach())*len(indices)
                    for key in counts: counts[key]+=int(details[key])
                _sync(device);gradient_seconds+=time.perf_counter()-epoch_started
                val,seconds=predict(model,data,split['validation'],device,cfg['batch_size']);validation_seconds+=seconds
                mse=executed_mse(val,data,split['validation'])
                if not math.isfinite(mse):raise FloatingPointError('Nonfinite validation MSE')
                history.append(dict(epoch=epoch,**{k:v/len(order) for k,v in totals.items()},
                                    validation_executed_mse_m4=mse,optimizer_steps=steps,**counts))
                if mse < best:
                    best,best_epoch=mse,epoch
                    torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                        hidden=cfg['hidden'],feature_version=FEATURE_VERSION,mode=mode,model_seed=seed,
                        epoch=epoch,validation_executed_mse_m4=mse,initial_state_sha256=initial_hash,
                        batch_schedule_sha256=schedule_hash,training_data_sha256=manifest['files_sha256']['train_data.npz']),
                        directory/'best.pt')
                _json(directory/'history.json',history)
            torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                hidden=cfg['hidden'],feature_version=FEATURE_VERSION,mode=mode,model_seed=seed,
                epoch=cfg['epochs'],optimizer_steps=steps),directory/'last.pt')
            training_seconds=time.perf_counter()-started
            state=torch.load(directory/'best.pt',map_location=device,weights_only=True)
            model.load_state_dict(state['model'])
            predictions,inference_seconds=predict(model,data,split['test'],device,cfg['batch_size'])
            np.savez_compressed(directory/'predictions_test.npz',indices=split['test'],predicted_gain=predictions)
            record=dict(mode=mode,model_seed=seed,device=device,epochs=cfg['epochs'],optimizer_steps=steps,
                best_epoch=best_epoch,best_validation_executed_mse_m4=best,initial_state_sha256=initial_hash,
                batch_schedule_sha256=schedule_hash,training_seconds=training_seconds,
                gradient_seconds=gradient_seconds,validation_seconds=validation_seconds,
                test_inference_seconds=inference_seconds,test_snapshots=len(split['test']),
                test_candidate_slots=int(np.prod(data['valid'][split['test']].shape)),
                test_valid_candidates=int(data['valid'][split['test']].sum()),
                untrained_test_inference_seconds=initial_seconds,checkpoint=str(directory/'best.pt'),
                checkpoint_sha256=_sha(directory/'best.pt'),oracle_access=False)
            _json(directory/'training_metrics.json',record);results.append(record)
            print(json.dumps(record),flush=True)
            del model,optimizer
    return results


def prediction_metrics(prediction, oracle, data, indices, gain_weight):
    """고정 candidate bank의 oracle 평가이며 실제 이동/coverage 비교가 아니다."""
    valid=data['valid'][indices];costs=data['costs'][indices]
    if prediction.shape!=oracle.shape or prediction.shape!=valid.shape or not np.isfinite(prediction).all():
        raise ValueError('Invalid evaluation predictions')
    truth_utility=gain_weight*oracle-costs
    predicted_utility=gain_weight*prediction-costs
    selected=np.where(valid,predicted_utility,-np.inf).argmax(axis=1)
    best=np.where(valid,truth_utility,-np.inf).max(axis=1)
    regret=best-truth_utility[np.arange(len(indices)),selected]
    rows=[]
    for i,index in enumerate(indices):
        candidates=np.flatnonzero(valid[i]);correct=0.;pair_count=0
        for at,a in enumerate(candidates):
            for b in candidates[at+1:]:
                actual=truth_utility[i,a]-truth_utility[i,b]
                if abs(actual)<=1e-9:continue
                estimated=predicted_utility[i,a]-predicted_utility[i,b]
                correct+=.5 if abs(estimated)<=1e-9 else float(actual*estimated>0)
                pair_count+=1
        error=(prediction[i]-oracle[i])[valid[i]]
        executed=(data['executed_mask'][index]&valid[i])
        observed_error=(prediction[i]-data['executed_gain'][index])[executed]
        rows.append(dict(source_id=int(data['source_id'][index]),map_index=int(data['map_index'][index]),
            trajectory_seed=int(data['seed'][index]),step=int(data['step'][index]),
            candidates=len(candidates),squared_error_sum=float(np.sum(error**2)),
            absolute_error_sum=float(np.sum(np.abs(error))),executed_squared_error=float(observed_error[0]**2),
            comparable_utility_pairs=pair_count,correct_utility_pairs=correct,
            selected_index=int(selected[i]),oracle_utility_regret=float(regret[i])))
    def aggregate(items):
        n=sum(r['candidates'] for r in items);pairs=sum(r['comparable_utility_pairs'] for r in items)
        return dict(snapshots=len(items),candidates=n,
            all_candidate_rmse_m2=math.sqrt(sum(r['squared_error_sum'] for r in items)/n),
            all_candidate_mae_m2=sum(r['absolute_error_sum'] for r in items)/n,
            executed_rmse_m2=math.sqrt(sum(r['executed_squared_error'] for r in items)/len(items)),
            utility_pair_accuracy=sum(r['correct_utility_pairs'] for r in items)/pairs if pairs else None,
            comparable_utility_pairs=pairs,mean_oracle_utility_regret=float(np.mean([r['oracle_utility_regret'] for r in items])))
    result=aggregate(rows)
    result['per_map']={str(m):aggregate([r for r in rows if r['map_index']==m]) for m in sorted({r['map_index'] for r in rows})}
    groups=sorted({(r['source_id'],r['map_index'],r['trajectory_seed']) for r in rows})
    result['per_episode']=[dict(source_id=s,map_index=m,trajectory_seed=t,
        **aggregate([r for r in rows if (r['source_id'],r['map_index'],r['trajectory_seed'])==(s,m,t)])) for s,m,t in groups]
    return result,rows


def evaluate_completed(dataset, output, cfg, results):
    """전체 job 완료를 확인한 뒤 oracle sidecar를 딱 한 번 연다."""
    expected={(seed,mode) for seed in cfg['model_seeds'] for mode in MODES}
    if {(r['model_seed'],r['mode']) for r in results}!=expected or len(results)!=len(expected):
        raise ValueError('Oracle evaluation requires all training jobs to finish')
    data,manifest,split=load_training(dataset,cfg)
    path=Path(dataset)/'oracle_eval.npz'
    # Read once: hash verification and numpy loading use these same bytes.
    from io import BytesIO
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest['files_sha256']['oracle_eval.npz']:
        raise ValueError('Oracle sidecar hash mismatch')
    with np.load(BytesIO(raw),allow_pickle=False) as archive:
        for name in ('source_id','map_index','seed','step','valid'):
            if not np.array_equal(archive[name],data[name]):raise ValueError(f'Oracle alignment mismatch: {name}')
        oracle=archive['oracle_gain'].copy()
    if oracle.shape!=data['valid'].shape or not np.isfinite(oracle).all() or np.any(oracle[data['valid']]<0):
        raise ValueError('Invalid oracle gain')
    indices=split['test'];truth=oracle[indices];weight=float(manifest['gain_weight'])
    metrics=[];detail_rows=[]
    def add(name,seed,prediction):
        result,rows=prediction_metrics(prediction,truth,data,indices,weight)
        metrics.append(dict(mode=name,model_seed=seed,**result))
        detail_rows.extend(dict(mode=name,model_seed=seed,**row) for row in rows)
    add('geometry_upper',None,data['prior_upper'][indices])
    for seed in cfg['model_seeds']:
        seed_root=Path(output)/f'seed_{seed}'
        for mode,path in [('untrained',seed_root/'untrained_test.npz')]+[(mode,seed_root/mode/'predictions_test.npz') for mode in MODES]:
            with np.load(path,allow_pickle=False) as archive:
                if not np.array_equal(archive['indices'],indices):raise ValueError('Prediction indices differ')
                add(mode,seed,archive['predicted_gain'].copy())
    report=dict(purpose='held-out development-map predictor integration; not exploration performance',
        checkpoint_selection='validation actual executed gain MSE only; earliest epoch wins exact ties',
        oracle_access='parent evaluator read once, after all jobs and checkpoints completed',
        oracle_sha256=hashlib.sha256(raw).hexdigest(),test_maps=cfg['map_split']['test'],
        independent_test_layouts=len({manifest['layouts'][str(m)]['layout_sha256'] for m in cfg['map_split']['test']}),
        uncertainty_reporting='model seeds are descriptive repeats, not independent map generalization samples; no map CI',
        pair_accuracy='oracle utility ties excluded; predicted ties receive 0.5',
        latency_scope='batched offline scorer forward plus CPU-to-device transfer; not end-to-end robot planning latency',
        metrics=metrics,training=results)
    _json(Path(output)/'evaluation.json',report)
    with (Path(output)/'evaluation_snapshots.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(detail_rows[0]));writer.writeheader();writer.writerows(detail_rows)
    flat=[{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in metrics]
    with (Path(output)/'evaluation_summary.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return report


def save_plots(output, cfg, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font_path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font=FontProperties(fname=str(font_path)) if font_path.exists() else None
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    colors={'executed':'#3268b2','interval':'#168777','pairwise':'#bf6734'}
    for mode in MODES:
        for seed in cfg['model_seeds']:
            history=json.loads((Path(output)/f'seed_{seed}'/mode/'history.json').read_text(encoding='utf-8'))
            for ax,key in zip(axes,('executed','validation_executed_mse_m4')):
                ax.plot([r['epoch'] for r in history],[r[key] for r in history],color=colors[mode],alpha=.65,
                        label=mode if seed==cfg['model_seeds'][0] else None)
    for ax,title in zip(axes,('Training: 실제 실행 gain loss','Validation: 실제 실행 gain MSE')):
        ax.set_title(title,fontproperties=font);ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Normalized squared error');axes[1].set_ylabel('MSE (m⁴)')
    title='Layout-disjoint predictor 학습' if cfg['purpose']=='layout_diversity_production' else 'Development map predictor integration'
    fig.suptitle(title+' · 탐사 성능 결과 아님',fontproperties=font)
    fig.savefig(Path(output)/'learning_curves.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    order=['geometry_upper','untrained',*MODES]
    for ax,key,title in zip(axes,('all_candidate_rmse_m2','utility_pair_accuracy','mean_oracle_utility_regret'),
                           ('모든 후보 gain RMSE (m²)','Oracle utility pair accuracy','고정 후보군 선택의 utility regret')):
        for i,mode in enumerate(order):
            values=[r[key] for r in report['metrics'] if r['mode']==mode and r[key] is not None]
            if values:
                ax.bar(i,np.mean(values),color=colors.get(mode,'#8d939a'),alpha=.6)
                ax.scatter(np.full(len(values),i),values,color='#222',s=20,zorder=3)
        ax.set_xticks(range(len(order)),order,rotation=30,ha='right');ax.set_title(title,fontproperties=font);ax.grid(axis='y',alpha=.2)
    title='사전 지정 held-out test layouts' if cfg['purpose']=='layout_diversity_production' else 'Test development map'
    fig.suptitle(title+' · 점은 model seed이며 환경 일반화 CI가 아님',fontproperties=font)
    fig.savefig(Path(output)/'predictor_comparison.png',dpi=150);plt.close(fig)


def _atomic_checkpoint(path, state):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    torch.save(state,temporary);temporary.replace(path)


def _cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {key:_cpu_tree(item) for key,item in value.items()}
    if isinstance(value,list):return [_cpu_tree(item) for item in value]
    if isinstance(value,tuple):return tuple(_cpu_tree(item) for item in value)
    return value


def predict_sharded(model, reader, partition, device, cfg):
    model.eval();outputs=[];_sync(device);started=time.perf_counter()
    with torch.inference_mode():
        for arrays in reader.iter_batches(partition,cfg['batch_size'],block_shards=cfg['block_shards']):
            if getattr(reader,'cancel_path',None) and reader.cancel_path.exists():
                raise RuntimeError('Another training worker failed; resume from completed epochs')
            batch=_batch(arrays,np.arange(len(arrays['step'])),device,reader.manifest['gain_weight'])
            outputs.append(model(batch['patches'],batch['scalars'],batch['prior_upper']).cpu().numpy())
    _sync(device)
    return np.concatenate(outputs),time.perf_counter()-started


def _job_complete(directory, cfg, fingerprint):
    path=directory/'training_metrics.json'
    if not path.exists():return None
    record=json.loads(path.read_text(encoding='utf-8'))
    if record.get('protocol_sha256')!=fingerprint or record.get('epochs')!=cfg['epochs']:
        raise ValueError('Completed job protocol differs')
    for name,key in (('best.pt','checkpoint_sha256'),('last.pt','last_sha256'),
                     ('predictions_test.npz','predictions_sha256'),('history.json','history_sha256')):
        if not (directory/name).exists() or _sha(directory/name)!=record.get(key):
            raise ValueError(f'Completed job artifact differs: {directory/name}')
    if record.get('mode')=='executed':
        path=directory.parent/'untrained_test.npz'
        if not path.exists() or _sha(path)!=record.get('untrained_predictions_sha256'):
            raise ValueError('Completed untrained baseline artifact differs')
    return record


def _sharded_worker(dataset, output, cfg, device, jobs, fingerprint, resume):
    """하나의 GPU에서 독립 (seed, mode) jobs를 순차 실행하고 epoch 경계에서 저장한다."""
    torch.set_num_threads(cfg['torch_threads'])
    if device.startswith('cuda'):torch.cuda.set_device(torch.device(device))
    reader=ShardedData(dataset,cfg['cache_shards'])
    reader.cancel_path=Path(output)/'_training_cancel.json'
    validation=reader.metadata('validation')
    validation_indices=np.arange(reader.counts['validation']);test_indices=np.arange(reader.counts['test'])
    results=[]
    for seed,mode in jobs:
        if reader.cancel_path.exists():raise RuntimeError('Training cancelled after a worker failure')
        seed_root=Path(output)/f'seed_{seed}';seed_root.mkdir(parents=True,exist_ok=True)
        directory=seed_root/mode;directory.mkdir(exist_ok=True)
        _seed(seed);model=GainPredictor(hidden=cfg['hidden'])
        initial_hash=_state_hash(model.state_dict());model=model.to(device)
        initial_seconds=None
        completed=_job_complete(directory,cfg,fingerprint) if resume else None
        if completed:
            results.append(completed);continue
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
        history=[];best=math.inf;best_epoch=None;best_model=None;steps=0;start_epoch=0
        gradient_seconds=validation_seconds=training_seconds=0.;resume_count=0
        if resume and (directory/'last.pt').exists():
            state=torch.load(directory/'last.pt',map_location='cpu',weights_only=True)
            if (state['protocol_sha256']!=fingerprint or state['model_seed']!=seed or state['mode']!=mode
                    or state['initial_state_sha256']!=initial_hash or state['target_epochs']!=cfg['epochs']):
                raise ValueError('Resume checkpoint belongs to a different protocol')
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            history=state['history'];steps=state['optimizer_steps'];start_epoch=state['epoch']
            if start_epoch>cfg['epochs'] or len(history)!=start_epoch:raise ValueError('Malformed resume history')
            best=state['best_validation_executed_mse_m4'];best_epoch=state['best_epoch'];best_model=state['best_model']
            gradient_seconds=state['gradient_seconds'];validation_seconds=state['validation_seconds']
            training_seconds=state['training_seconds'];resume_count=state['resume_count']+1
            torch.set_rng_state(state['torch_rng'])
            if device.startswith('cuda') and state['cuda_rng'] is not None:torch.cuda.set_rng_state(state['cuda_rng'],device)
            random.setstate(state['python_rng'])
            numpy_rng=state['numpy_rng'];np.random.set_state((numpy_rng[0],np.asarray(numpy_rng[1],dtype=np.uint32),*numpy_rng[2:]))
        _json(directory/'status.json',dict(stage='training',pid=os.getpid(),device=device,mode=mode,model_seed=seed,
            completed_epochs=start_epoch,target_epochs=cfg['epochs'],optimizer_steps=steps,resume_count=resume_count))
        try:
            for epoch in range(start_epoch+1,cfg['epochs']+1):
                wall_started=time.perf_counter();model.train()
                totals={key:0. for key in ('loss','executed','prior','interval','pairwise')}
                counts={key:0 for key in ('executed_count','interval_count','pair_count')}
                order_digest=hashlib.sha256();seen=0;_sync(device);gradient_started=time.perf_counter()
                for arrays in reader.iter_batches('train',cfg['batch_size'],seed=seed,epoch=epoch-1,
                                                  shuffle=True,block_shards=cfg['block_shards']):
                    if reader.cancel_path.exists():raise RuntimeError('Another training worker failed; resume from completed epochs')
                    count=len(arrays['step']);seen+=count
                    identity=np.stack([arrays['episode_id'],arrays['step']],axis=1).astype('<i8')
                    order_digest.update(np.asarray([count],dtype='<i8').tobytes());order_digest.update(identity.tobytes())
                    batch=_batch(arrays,np.arange(count),device,reader.manifest['gain_weight'])
                    optimizer.zero_grad(set_to_none=True)
                    prediction=model(batch['patches'],batch['scalars'],batch['prior_upper'])
                    details=feedback_loss(prediction,batch,mode,alpha=cfg['interval_weight'],pair_weight=cfg['pair_weight'],return_details=True)
                    if not torch.isfinite(details['loss']):raise FloatingPointError('Nonfinite training loss')
                    details['loss'].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
                    optimizer.step();steps+=1
                    for key in totals:totals[key]+=float(details[key].detach())*count
                    for key in counts:counts[key]+=int(details[key])
                if seen!=reader.counts['train']:raise ValueError('Epoch omitted or repeated retained snapshots')
                _sync(device);gradient_seconds+=time.perf_counter()-gradient_started
                prediction,seconds=predict_sharded(model,reader,'validation',device,cfg);validation_seconds+=seconds
                mse=executed_mse(prediction,validation,validation_indices)
                if not math.isfinite(mse):raise FloatingPointError('Nonfinite validation MSE')
                if mse<best:best,best_epoch,best_model=mse,epoch,_cpu_tree(model.state_dict())
                history.append(dict(epoch=epoch,**{key:value/seen for key,value in totals.items()},**counts,
                    validation_executed_mse_m4=mse,optimizer_steps=steps,training_snapshots=seen,device=device,
                    batch_schedule_sha256=order_digest.hexdigest()))
                reader.check_unchanged();training_seconds+=time.perf_counter()-wall_started
                nr=np.random.get_state()
                checkpoint=dict(model=_cpu_tree(model.state_dict()),optimizer=_cpu_tree(optimizer.state_dict()),
                    best_model=best_model,best_epoch=best_epoch,best_validation_executed_mse_m4=best,
                    epoch=epoch,target_epochs=cfg['epochs'],optimizer_steps=steps,history=history,
                    hidden=cfg['hidden'],feature_version=FEATURE_VERSION,mode=mode,model_seed=seed,
                    protocol_sha256=fingerprint,initial_state_sha256=initial_hash,
                    gradient_seconds=gradient_seconds,validation_seconds=validation_seconds,training_seconds=training_seconds,
                    resume_count=resume_count,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device).cpu() if device.startswith('cuda') else None,
                    python_rng=random.getstate(),numpy_rng=(nr[0],nr[1].tolist(),nr[2],nr[3],nr[4]))
                # last.pt is the transaction boundary; mirrors can be reconstructed after interruption.
                _atomic_checkpoint(directory/'last.pt',checkpoint)
                _json(directory/'history.json',history)
                _json(directory/'status.json',dict(stage='training',pid=os.getpid(),device=device,mode=mode,model_seed=seed,
                    completed_epochs=epoch,target_epochs=cfg['epochs'],optimizer_steps=steps,
                    best_epoch=best_epoch,resume_count=resume_count,training_seconds=training_seconds))
                print(json.dumps(dict(mode=mode,model_seed=seed,epoch=epoch,epochs=cfg['epochs'],
                    validation_executed_mse_m4=mse,optimizer_steps=steps,device=device)),flush=True)
            if best_model is None:raise ValueError('No completed checkpoint available')
            schedule_hash=hashlib.sha256(''.join(row['batch_schedule_sha256'] for row in history).encode()).hexdigest()
            _atomic_checkpoint(directory/'best.pt',dict(model=best_model,hidden=cfg['hidden'],feature_version=FEATURE_VERSION,
                mode=mode,model_seed=seed,epoch=best_epoch,validation_executed_mse_m4=best,
                protocol_sha256=fingerprint,initial_state_sha256=initial_hash,batch_schedule_sha256=schedule_hash))
            _json(directory/'history.json',history)
            model.load_state_dict(best_model)
            prediction,inference_seconds=predict_sharded(model,reader,'test',device,cfg)
            np.savez_compressed(directory/'predictions_test.npz',indices=test_indices,predicted_gain=prediction)
            test=reader.metadata('test')
            if mode=='executed':
                _seed(seed);untrained=GainPredictor(hidden=cfg['hidden']).to(device)
                if _state_hash(untrained.state_dict())!=initial_hash:raise ValueError('Untrained initialization differs')
                initial_prediction,initial_seconds=predict_sharded(untrained,reader,'test',device,cfg)
                np.savez_compressed(seed_root/'untrained_test.npz',indices=test_indices,predicted_gain=initial_prediction)
                del untrained
            record=dict(mode=mode,model_seed=seed,device=device,epochs=cfg['epochs'],optimizer_steps=steps,
                best_epoch=best_epoch,best_validation_executed_mse_m4=best,initial_state_sha256=initial_hash,
                batch_schedule_sha256=schedule_hash,training_seconds=training_seconds,gradient_seconds=gradient_seconds,
                validation_seconds=validation_seconds,test_inference_seconds=inference_seconds,
                test_snapshots=reader.counts['test'],test_candidate_slots=int(test['valid'].size),
                test_valid_candidates=int(test['valid'].sum()),untrained_test_inference_seconds=initial_seconds,
                checkpoint=str(directory/'best.pt'),checkpoint_sha256=_sha(directory/'best.pt'),
                last_sha256=_sha(directory/'last.pt'),history_sha256=_sha(directory/'history.json'),
                predictions_sha256=_sha(directory/'predictions_test.npz'),protocol_sha256=fingerprint,
                untrained_predictions_sha256=_sha(seed_root/'untrained_test.npz') if mode=='executed' else None,
                resume_count=resume_count,oracle_access=False,peak_cached_shards=reader.peak_cached_shards,
                peak_cached_bytes=reader.peak_cached_bytes,shard_loads=reader.shard_loads,
                memory_note='Cache bytes exclude current concatenated block, batches, tensor copies and process overhead; not RSS',
                timing_note='Committed training/validation phase only, excluding checkpoint writes; interrupted partial-epoch work is not reconstructible. Parent session elapsed includes all overhead.')
            _json(directory/'training_metrics.json',record)
            _json(directory/'status.json',dict(stage='complete',completed_epochs=cfg['epochs'],optimizer_steps=steps,device=device))
            results.append(record)
        except BaseException as error:
            committed=torch.load(directory/'last.pt',map_location='cpu',weights_only=True)['epoch'] if (directory/'last.pt').exists() else 0
            _json(directory/'status.json',dict(stage='failed',error=repr(error),device=device,completed_epochs=committed))
            raise
    reader.check_unchanged()
    return results


def paired_layout_regret_intervals(metrics, samples=2000, seed=20261214):
    """Model seeds를 layout 안에서 평균한 뒤 layout 단위 paired bootstrap을 수행한다."""
    by_mode={mode:[row for row in metrics if row['mode']==mode] for mode in MODES}
    results={}
    for mode,baseline in (('interval','executed'),('pairwise','executed'),('pairwise','interval')):
        rows=by_mode[mode]+by_mode[baseline]
        maps=sorted(set.intersection(*(set(row['per_map']) for row in rows))) if rows else []
        clusters={}
        for map_id in maps:
            hashes={row['per_map'][map_id].get('layout_sha256',f'map:{map_id}') for row in rows}
            if len(hashes)!=1:raise ValueError('Metric layout identity differs across controls')
            clusters.setdefault(next(iter(hashes)),[]).append(map_id)
        layouts=sorted(clusters)
        differences=[]
        for layout in layouts:
            group=clusters[layout]
            value=np.mean([np.mean([row['per_map'][map_id]['mean_oracle_utility_regret'] for map_id in group]) for row in by_mode[mode]])
            reference=np.mean([np.mean([row['per_map'][map_id]['mean_oracle_utility_regret'] for map_id in group]) for row in by_mode[baseline]])
            differences.append(float(value-reference))
        record=dict(layouts=len(layouts),layout_sha256=layouts,map_ids_by_layout=clusters,per_layout_regret_difference=differences,
            mean_regret_difference=float(np.mean(differences)) if differences else None,
            direction='negative favors the first method',ci95=None)
        if len(layouts)>=2:
            rng=np.random.default_rng(seed);values=np.asarray(differences)
            draws=values[rng.integers(0,len(values),size=(samples,len(values)))].mean(axis=1)
            record['ci95']=np.quantile(draws,[.025,.975]).tolist()
        else:record['ci_unavailable_reason']='At least two independent test layouts are required'
        results[f'{mode}_minus_{baseline}']=record
    return dict(unit='Canonical test layout; model seeds averaged inside each layout',
        samples=samples,seed=seed,interval='95% paired percentile bootstrap',comparisons=results)


def evaluate_sharded_completed(dataset, output, cfg, results):
    expected={(seed,mode) for seed in cfg['model_seeds'] for mode in MODES}
    if {(row['model_seed'],row['mode']) for row in results}!=expected or len(results)!=len(expected):
        raise ValueError('Oracle evaluation requires all training jobs to finish')
    for seed in cfg['model_seeds']:
        records=[row for row in results if row['model_seed']==seed]
        for field in ('initial_state_sha256','batch_schedule_sha256','optimizer_steps'):
            if len({row[field] for row in records})!=1:raise ValueError(f'Unequal comparison {field}')
        if any(row['epochs']!=cfg['epochs'] for row in records):raise ValueError('Incomplete training epochs')
    reader=ShardedData(dataset,cfg['cache_shards']);data=reader.metadata('test');indices=np.arange(reader.counts['test'])
    truth=reader.oracle_test_only();metrics=[];detail_rows=[]
    def add(mode,seed,prediction):
        result,rows=prediction_metrics(prediction,truth,data,indices,reader.manifest['gain_weight'])
        for key,value in result['per_map'].items():
            value['layout_sha256']=next(e['layout_sha256'] for e in reader.episodes.values() if e['map_id']==int(key))
        metrics.append(dict(mode=mode,model_seed=seed,**result))
        detail_rows.extend(dict(mode=mode,model_seed=seed,**row) for row in rows)
    add('geometry_upper',None,data['prior_upper'])
    for seed in cfg['model_seeds']:
        seed_root=Path(output)/f'seed_{seed}'
        for mode,path in [('untrained',seed_root/'untrained_test.npz')]+[(m,seed_root/m/'predictions_test.npz') for m in MODES]:
            with np.load(path,allow_pickle=False) as archive:
                if not np.array_equal(archive['indices'],indices):raise ValueError('Prediction indices differ')
                add(mode,seed,archive['predicted_gain'].copy())
    production=cfg['purpose']=='layout_diversity_production'
    report=dict(purpose='layout-disjoint offline predictor evaluation; not closed-loop exploration performance',
        integration=not production,episode_counts={p:len(v) for p,v in reader.partitions.items()},
        snapshot_counts=reader.counts,canonical_layout_counts={p:len(v) for p,v in reader.layout_sets.items()},
        training_provenance='Existing recorded training/validation episodes replayed with counterfactual labels; not newly collected 5,000 episodes',
        checkpoint_selection='validation actual executed gain MSE only; earliest epoch wins exact ties',
        oracle_access='Parent evaluator reads each test-only sidecar once, after every job has completed',
        test_maps=sorted(set(data['map_index'].tolist())),independent_test_layouts=len(reader.layout_sets['test']),
        uncertainty_reporting='Model seeds averaged within each layout; 95% paired layout bootstrap for regret differences when at least two test layouts exist',
        pair_accuracy='Oracle utility ties excluded; predicted ties receive 0.5',
        latency_scope='Offline batching, shard loading, CPU-to-device transfer and scorer; not robot planning latency',
        dataset_manifest_sha256=reader.manifest_sha256,plan_sha256=reader.manifest['plan_sha256'],metrics=metrics,training=results,
        paired_layout_bootstrap=paired_layout_regret_intervals(metrics))
    _json(Path(output)/'evaluation.json',report)
    for name,rows in [('evaluation_snapshots.csv',detail_rows),('evaluation_summary.csv',[
            {key:value for key,value in row.items() if not isinstance(value,(dict,list))} for row in metrics])]:
        with (Path(output)/name).open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Counterfactual predictor 평가','',
        '기존에 실제 수집한 training/validation episodes를 replay하여 새로운 interval labels를 구성했습니다. 새로 5,000 episodes를 수집한 결과가 아닙니다.',
        'Test는 사전에 분리한 layout에서 수행합니다. 이 보고서의 fixed-bank gain/utility 결과는 실제 탐사 coverage 또는 이동 거리 개선의 증거가 아닙니다.','',
        '| Partition | Episodes | Snapshots | Canonical layouts |','|---|---:|---:|---:|']
    for part in reader.partitions:lines.append(f"| {part} | {len(reader.partitions[part])} | {reader.counts[part]} | {len(reader.layout_sets[part])} |")
    lines+=['',f"각 대조군은 {cfg['epochs']} epochs, model seeds {cfg['model_seeds']}로 학습했습니다. 동일 seed의 초기 weights와 실제 batch 순서 및 optimizer steps가 일치하는지 검증했습니다.",
        'Checkpoint는 validation의 실제 실행 gain MSE로만 선택했습니다. Test oracle은 모든 학습이 끝난 후 별도 파일에서 읽었습니다.',
        '', '| Mode | Gain RMSE (m²) | Utility pair accuracy | Utility regret |','|---|---:|---:|---:|']
    for mode in ('geometry_upper','untrained',*MODES):
        values=[row for row in metrics if row['mode']==mode]
        averages=[np.mean([row[key] for row in values if row[key] is not None]) if any(row[key] is not None for row in values) else None
                  for key in ('all_candidate_rmse_m2','utility_pair_accuracy','mean_oracle_utility_regret')]
        formatted=['해당 없음' if value is None else f'{value:.6f}' for value in averages]
        lines.append(f"| {mode} | {' | '.join(formatted)} |")
    lines+=['','표의 model-seed 평균은 독립 환경 표본 수를 늘리지 않습니다. Per-layout 및 per-episode 값은 evaluation.json, snapshot 값은 evaluation_snapshots.csv에 저장했습니다.',
        'Utility regret 차이는 각 layout 안에서 model seeds를 먼저 평균한 뒤, layout 단위 paired bootstrap 2,000회(seed=20261214)로 95% CI를 산출합니다. Test layout이 2개 미만이면 CI를 산출하지 않습니다. 음의 차이는 앞에 적은 방법이 유리함을 뜻합니다.',
        '선택된 snapshots와 counterfactual labels는 서로 상관되어 있으며, 실제 GPU/loader 시간은 training_metrics.json에 기록했습니다. Equal epochs만으로 동일 wall-clock cost를 주장하지 않습니다.','']
    (Path(output)/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    return report


def run_sharded(args, cfg_path, cfg):
    production=cfg['purpose']=='layout_diversity_production'
    if production!=bool(getattr(args,'production',False)) or production==bool(getattr(args,'integration',False)):
        raise ValueError('Configuration purpose must match --production or --integration')
    dataset=project_path(args.dataset).resolve();output=project_path(args.output).resolve();validate_output(output)
    reader=ShardedData(dataset,cfg['cache_shards'])
    if bool(reader.manifest.get('integration'))==production:raise ValueError('Dataset integration flag differs from training purpose')
    for part,key in (('train','min_training_episodes'),('validation','min_validation_episodes'),('test','min_test_episodes')):
        if len(reader.partitions[part])<cfg[key]:raise ValueError(f'Insufficient {part} episodes: {len(reader.partitions[part])} < {cfg[key]}')
    for eid in reader.partitions['test']:
        episode=reader.episodes[eid]
        if not episode.get('oracle_sha256') or not (dataset/episode['oracle']).is_file():raise ValueError('Separate test oracle is missing')
    devices=list(args.devices or (['cuda:0','cuda:1'] if torch.cuda.device_count()>1 else ['cuda:0'] if torch.cuda.is_available() else ['cpu']))
    if len(devices)!=len(set(devices)) or ('cpu' in devices and devices!=['cpu']):raise ValueError('Use unique CUDA devices or sequential cpu')
    for device in devices:
        parsed=torch.device(device)
        if parsed.type not in ('cpu','cuda') or (parsed.type=='cuda' and (not torch.cuda.is_available() or parsed.index is None or parsed.index<0 or parsed.index>=torch.cuda.device_count())):
            raise ValueError(f'Requested device unavailable: {device}; inspect CUDA visibility or explicitly select --devices cpu')
    source_paths=[Path(cfg_path),PROJECT_ROOT/'bafm/counterfactual_train.py',PROJECT_ROOT/'bafm/counterfactual_data.py',
                  PROJECT_ROOT/'bafm/counterfactual_predictor.py',dataset/'manifest.json']
    hashes={str(path):_sha(path) for path in source_paths}
    immutable=dict(config=cfg,dataset=str(dataset),source_sha256=hashes,plan_sha256=reader.manifest['plan_sha256'])
    fingerprint=hashlib.sha256(json.dumps(immutable,sort_keys=True).encode()).hexdigest()
    resume=bool(getattr(args,'resume',False))
    if output.exists():
        if not resume:raise FileExistsError(output)
        previous=json.loads((output/'protocol.json').read_text(encoding='utf-8'))
        if previous.get('protocol_sha256')!=fingerprint:raise ValueError('Resume protocol/source/data mismatch; use the original frozen source and config')
    elif resume:raise FileNotFoundError('Cannot resume an output without a protocol')
    else:
        output.mkdir(parents=True,exist_ok=False)
        _json(output/'protocol.json',dict(**immutable,protocol_sha256=fingerprint,devices=devices,
            created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),integration=not production,
            episode_counts={p:len(ids) for p,ids in reader.partitions.items()},snapshot_counts=reader.counts,
            canonical_layout_counts={p:len(values) for p,values in reader.layout_sets.items()},
            oracle_opened_before_training=False,common_initial_weights_per_seed=True,common_batches=True,
            scheduling='One worker per device; round-robin (seed, mode) jobs, 5/4 on two GPUs',
            resume_boundary='Last completed epoch, including optimizer state, best model, RNG and history',
            limitations=['기존 실제 수집 episode를 replay한 dataset이며 새로 5,000회를 수집한 것이 아니다.',
                          'Counterfactual labels와 같은 scan의 후보는 correlated samples이다.',
                          'Offline predictor 개선은 closed-loop exploration 개선을 입증하지 않는다.']))
    lock=(output/'.training.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close();raise RuntimeError('Another trainer already holds this output; do not resume it concurrently')
    cancel_path=output/'_training_cancel.json'
    if cancel_path.exists():cancel_path.unlink()
    started=time.perf_counter();jobs=[(seed,mode) for seed in cfg['model_seeds'] for mode in MODES]
    _json(output/'status.json',dict(stage='training',pid=os.getpid(),devices=devices,jobs=len(jobs),resume=resume,oracle_opened=False))
    try:
        if len(devices)==1:
            results=_sharded_worker(str(dataset),str(output),cfg,devices[0],jobs,fingerprint,resume)
        else:
            with ProcessPoolExecutor(max_workers=len(devices),mp_context=multiprocessing.get_context('spawn')) as pool:
                futures=[pool.submit(_sharded_worker,str(dataset),str(output),cfg,device,jobs[i::len(devices)],fingerprint,resume)
                         for i,device in enumerate(devices)]
                results=[]
                try:
                    for future in as_completed(futures):
                        results.extend(future.result())
                        _json(output/'status.json',dict(stage='training',pid=os.getpid(),devices=devices,
                            completed_jobs=len(results),total_jobs=len(jobs),elapsed_seconds=time.perf_counter()-started,oracle_opened=False))
                except BaseException as error:
                    _json(cancel_path,dict(error=repr(error),pid=os.getpid()))
                    _json(output/'status.json',dict(stage='worker_failed',pid=os.getpid(),error=repr(error),
                        elapsed_seconds=time.perf_counter()-started,oracle_opened=False))
                    for future in futures:future.cancel()
                    raise
        results.sort(key=lambda row:(row['model_seed'],MODES.index(row['mode'])))
        for path,digest in hashes.items():
            if _sha(path)!=digest:raise ValueError(f'Source changed during training: {path}')
        _json(output/'status.json',dict(stage='evaluating',pid=os.getpid(),completed_jobs=len(results),oracle_opened=False))
        report=evaluate_sharded_completed(dataset,output,cfg,results);save_plots(output,cfg,report)
        _json(output/'status.json',dict(stage='complete',pid=os.getpid(),completed_jobs=len(results),oracle_opened=True,elapsed_seconds=time.perf_counter()-started))
        return report
    except BaseException as error:
        _json(output/'FAILED.json',dict(error=repr(error),elapsed_seconds=time.perf_counter()-started))
        _json(output/'status.json',dict(stage='failed',pid=os.getpid(),error=repr(error),resume_supported=True,elapsed_seconds=time.perf_counter()-started))
        raise
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def run(args):
    if not getattr(args,'integration',False) and not getattr(args,'production',False):
        raise ValueError('--integration or --production is required')
    cfg_path=project_path(args.config);cfg=validate_config(json.loads(cfg_path.read_text(encoding='utf-8')))
    if cfg['purpose']!='development_map_integration_only':return run_sharded(args,cfg_path,cfg)
    if not args.integration or getattr(args,'production',False):raise ValueError('Legacy dataset requires --integration')
    if getattr(args,'resume',False):raise ValueError('Legacy integration resume is not supported; use a new output directory')
    dataset=project_path(args.dataset).resolve();output=project_path(args.output).resolve();validate_output(output)
    if output.exists():raise FileExistsError(output)
    data,manifest,split=load_training(dataset,cfg)
    if 'oracle_eval.npz' not in manifest['files_sha256'] or not (dataset/'oracle_eval.npz').is_file():
        raise ValueError('Separate oracle sidecar is required for final evaluation; it is not opened yet')
    devices=list(args.devices or (['cuda:0','cuda:1'] if torch.cuda.device_count()>1 else ['cuda:0'] if torch.cuda.is_available() else ['cpu']))
    if len(devices)!=len(set(devices)):raise ValueError('Device assignment must be unique')
    if not torch.cuda.is_available():devices=['cpu']
    if 'cpu' in devices and devices!=['cpu']:raise ValueError('CPU fallback is sequential, not mixed with GPUs')
    for device in devices:
        parsed=torch.device(device)
        if parsed.type not in ('cpu','cuda') or (parsed.type=='cuda' and (parsed.index is None or parsed.index>=torch.cuda.device_count())):
            raise ValueError(f'Unsupported device {device}')
    devices=devices[:len(cfg['model_seeds'])]
    source_paths=[cfg_path,PROJECT_ROOT/'bafm/counterfactual_train.py',PROJECT_ROOT/'bafm/counterfactual_predictor.py',dataset/'manifest.json',dataset/'train_data.npz']
    hashes={str(p):_sha(p) for p in source_paths}
    output.mkdir(parents=True,exist_ok=False)
    protocol=dict(created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),integration=True,config=cfg,
        devices=devices,dataset=str(dataset),source_sha256=hashes,
        snapshots={k:len(v) for k,v in split.items()},layouts=manifest['layouts'],
        gain_weight=manifest['gain_weight'],common_input_feature_version=FEATURE_VERSION,
        fixed_scaling='defined constants in predictor; no validation/test fitted normalizer',
        common_batches=True,common_initial_weights_per_seed=True,oracle_opened_before_training=False,
        cost_note='equal optimizer steps and candidate forward slots; actual wall time is reported separately',
        limitations=['이 실험은 기존 development map의 predictor integration이다. 5,000 episodes production 학습이 아니다.',
          '실제 scan에서 유도한 후보 label과 snapshot은 correlated되며 독립 환경 표본이 아니다.',
          '고정 후보군 utility regret는 실제 탐사 distance95/coverage 개선을 의미하지 않는다.'])
    _json(output/'protocol.json',protocol);_json(output/'status.json',dict(stage='training',oracle_opened=False))
    del data
    started=time.perf_counter()
    try:
        results=[]
        if devices==['cpu'] or len(devices)==1:
            results=_device_worker(str(dataset),str(output),cfg,devices[0],cfg['model_seeds'])
        else:
            context=multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=len(devices),mp_context=context) as pool:
                futures=[pool.submit(_device_worker,str(dataset),str(output),cfg,device,cfg['model_seeds'][i::len(devices)])
                         for i,device in enumerate(devices)]
                for future in futures:results.extend(future.result())
        results.sort(key=lambda r:(r['model_seed'],MODES.index(r['mode'])))
        for path,digest in hashes.items():
            if _sha(path)!=digest:raise ValueError(f'Source changed during training: {path}')
        _json(output/'status.json',dict(stage='evaluating',completed_jobs=len(results),oracle_opened=False))
        report=evaluate_completed(dataset,output,cfg,results)
        save_plots(output,cfg,report)
        _json(output/'status.json',dict(stage='complete',completed_jobs=len(results),oracle_opened=True,
            elapsed_seconds=time.perf_counter()-started,source_sha256=hashes))
    except BaseException as error:
        _json(output/'FAILED.json',dict(error=repr(error),elapsed_seconds=time.perf_counter()-started))
        _json(output/'status.json',dict(stage='failed',error=repr(error)))
        raise
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--config',default='bafm/configs/predictor/integration.json')
    parser.add_argument('--devices',nargs='+',help='Unique CUDA devices; default uses both GPUs when available')
    purpose=parser.add_mutually_exclusive_group(required=True)
    purpose.add_argument('--integration',action='store_true',help='작은 integration test임을 명시')
    purpose.add_argument('--production',action='store_true',help='최소 5,000/500/20 episodes 및 200 epochs')
    parser.add_argument('--resume',action='store_true',help='동일 protocol의 마지막 완료 epoch부터 재개')
    run(parser.parse_args())


if __name__=='__main__':main()

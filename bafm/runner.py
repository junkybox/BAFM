"""DARE simulator integration and independent reproducible experiment entry point."""
import argparse
from collections import deque
import json
import hashlib
from pathlib import Path
from bafm.paths import validate_output, normalize_args, project_path, PROJECT_ROOT
import random
import time
import numpy as np
import torch
from classes.env.env import Env
from classes.utils import MapInfo
from classes.agent.agent import Agent
from classes.agent.node_manager import NodeManager
from parameter import FREE
from bafm.belief import build_belief, edge_key, safe_target, segment_safe
from bafm.flow import PrefixFlow
from bafm.reward import RewardModel, score_sequences, utility
from bafm.adaptation import Adapter
from bafm.config import CF_MODES, SELECTIVE_MODES, load
from bafm.coverage import CoverageProgress, coverage_target


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def episode(config, map_index, seed, checkpoint=None, training=False, collect=False):
    if checkpoint is not None: checkpoint = project_path(checkpoint)
    seed_all(seed)
    cfg = config
    torch.set_num_threads(cfg['torch_threads'])
    device = torch.device(cfg['device'])
    env = Env(map_index, test=not training)
    manager = NodeManager()
    robot = Agent(0, manager, str(device))
    robot.update_graph(env.belief_info, env.robot_locations[0].copy())
    policy = PrefixFlow(hidden=cfg['hidden'], belief=cfg['belief']).to(device)
    if checkpoint and cfg['mode'] != 'dare':
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state['belief'] != cfg['belief'] or state['hidden'] != cfg['hidden']:
            raise ValueError('Checkpoint architecture differs from config; train ablation separately')
        policy.load_state_dict(state['model'])
    reward = RewardModel(device, cfg['uncertainty'], cfg['gain_only'])
    frozen = None
    if cfg['mode'] in CF_MODES:
        if collect:
            raise ValueError('Frozen gain policies are evaluation-only')
        from bafm.counterfactual_policy import FrozenGain
        frozen = FrozenGain(cfg, env.belief_info, env.sensor_range)
    selective = None
    if cfg['mode'] in SELECTIVE_MODES:
        if collect:
            raise ValueError('Selective planning is evaluation-only')
        from bafm.selective import SelectivePlanner
        selective = SelectivePlanner(cfg, env.belief_info, env.sensor_range)
    adapter = Adapter(policy, reward, cfg) if frozen is None and selective is None else None
    dare = None
    if cfg['mode'] == 'dare':
        if not checkpoint:
            raise ValueError('DARE requires a node-policy checkpoint')
        from bafm.dare import DarePolicy
        dare = DarePolicy(checkpoint, device)
    # The legacy workspace constructor resets RNGs; restore the evaluation seed.
    seed_all(seed)
    candidate_generator = torch.Generator(device=device).manual_seed(seed)
    # Independent stream preserves the reference proposal regardless of how
    # many active candidates are generated. All gated controls share this law.
    reference_generator = torch.Generator(device=device).manual_seed(seed)
    visits, records, demonstrations = {}, [], []
    distance = redundant = elapsed = adapt_total = 0.
    failures = fallbacks = collisions = 0
    # Privileged denominator lives only in evaluator, never in planner or rewards.
    denominator = int(np.sum(env.ground_truth == FREE))
    initial_coverage = float(np.sum(env.robot_belief == FREE)/denominator)
    progress = CoverageProgress(denominator, cfg.get('coverage_target', .95))
    progress.observe(int(np.sum(env.robot_belief == FREE)), 0., 0.)
    completion_reason = f'coverage{progress.target*100:g}'
    stop_reason = 'max_steps'
    terminal_execution = None
    for step in range(cfg['max_steps']):
        if progress.complete:
            stop_reason = completion_reason; break
        cycle_start = time.perf_counter()
        location = env.robot_locations[0].copy()
        belief = build_belief(manager, location, env.belief_info, visits,
                              cfg['max_frontiers'], cfg['radius'], cfg['speed'])
        if not len(belief.features):
            failures += 1; stop_reason = 'no_reachable_frontier'; break
        features = torch.as_tensor(belief.features, device=device)
        reward_features = features
        if cfg.get('edge_proposal', False):
            from bafm.edge_proposal import edge_features
            reward_features = torch.as_tensor(edge_features(belief), device=device)
        # Adapt using the NEW belief and only feedback from completed segments.
        update = adapter.update(belief, step) if step > 0 and adapter is not None and dare is None and cfg['mode'] != 'classical' else {}
        overhead = update.get('adapt_seconds', 0.)
        adapt_total += overhead
        synchronize(device); inference_start = time.perf_counter()
        predicted = None
        selected_sequence = None
        proposal_diagnostics = {}
        execution_decision = None
        if cfg['mode'] == 'classical' or collect:
            first = int(np.argmin(belief.distances[0, 1:]))
            # Belief-only greedy tour teacher, refreshed at every decision.
            if collect:
                remaining = list(range(len(belief.features))); seq = []; last = 0
                while remaining and len(seq) < cfg['horizon']:
                    i = min(remaining, key=lambda i: belief.distances[last, i+1]/max(len(belief.frontiers[i]), 1))
                    seq.append(i); remaining.remove(i); last = i+1
                demonstrations.append({'features': features.cpu(), 'sequence': torch.tensor(seq)})
        elif dare is not None:
            robot.update_planning_state(env.robot_locations)
            proposals = dare.propose(robot, cfg['candidates'], location)
            # First feasible proposal: no reward reranking added to DARE.
            target = next((p for p in proposals if np.linalg.norm(p-location)>0 and
                           any(np.array_equal(p, n) for n in manager.nodes_dict.find(location.tolist()).data.neighbor_list) and
                           segment_safe(location, p, env.belief_info, cfg['radius'])), None)
            first = None
        elif selective is not None:
            sequence, selective_prediction, proposal_diagnostics = selective.choose(
                policy, features, belief, location, env.belief_info, candidate_generator)
            first = int(sequence[0])
            selected_sequence = belief.coords[sequence.cpu().numpy()].tolist()
        elif cfg.get('execution_control', False):
            from bafm.execution_control import plan_execution
            execution_decision = plan_execution(
                adapter.base, belief, reward, cfg, location, env.belief_info, candidate_generator)
            first = execution_decision.executed_index
            predicted = execution_decision.predicted
            selected_sequence = execution_decision.selected_sequence
            proposal_diagnostics.update(execution_decision.diagnostics)
        else:
            count = cfg['candidates']
            if cfg['mode'] == 'rerank' and step > 0 and step % cfg['adapt_frequency'] == 0:
                count += cfg['rerank_extra_samples']
            if cfg.get('edge_proposal', False):
                from bafm.edge_proposal import sample_edges
                extra = int(cfg.get('decision_gate', False))
                sequences, proposal_diagnostics = sample_edges(policy, belief, reward, cfg, count-extra, candidate_generator)
                if extra:
                    reference = adapter.base.sample(features, 1, cfg['horizon'], generator=reference_generator)
                    sequences = torch.cat([reference, sequences], 0)
            else:
                sequences = policy.sample(features, count, cfg['horizon'], generator=candidate_generator)
            proposal_diagnostics.update(candidate_unique_first_targets=len(set(sequences[:, 0].cpu().tolist())),
                candidate_unique_first_edges=len({tuple(belief.paths[int(i)][0]) for i in sequences[:, 0]}))
            with torch.no_grad():
                scores = None
                if frozen is not None:
                    synchronize(device)
                    started = time.perf_counter()
                    scores, gains, upper, n_edges = frozen.score(belief, sequences, location, env.belief_info)
                    synchronize(device)
                    proposal_diagnostics.update(cf_seconds=time.perf_counter()-started, cf_scored_edges=n_edges)
                mean, std = score_sequences(belief, sequences, reward, cfg, segment_scores=scores)
                index = 0 if cfg['mode'] == 'static' else int((mean-cfg['reward_lcb']*std).argmax())
                if cfg.get('decision_gate', False) and cfg['mode'] != 'static':
                    from bafm.decision_gate import choose_with_gate
                    index, gate_diagnostics = choose_with_gate(belief, sequences, mean, std, reward, cfg)
                    proposal_diagnostics.update(gate_diagnostics)
                first = int(sequences[index, 0]); predicted = float(mean[index])
                if frozen is not None:
                    proposal_diagnostics.update(cf_selected_edge=belief.paths[first][0].tolist(),
                                                cf_predicted_gain=float(gains[index]), cf_gain_upper=float(upper[index]))
                selected_sequence = belief.coords[sequences[index].cpu().numpy()].tolist()
        synchronize(device); inference_seconds = time.perf_counter()-inference_start
        if execution_decision is not None:
            from bafm.execution_control import validate_execution
            target = execution_decision.target
            executed = execution_decision.executed_index
            # No original frontier is sampled before the command-class draw.
            # Preaggregated fallback probability is logged separately; this
            # flag counts only an actual post-selection target replacement.
            fallback = False
            if not validate_execution(
                    execution_decision, belief, location, env.belief_info, cfg['radius']):
                # A changed safety snapshot invalidates the probability record.
                # Do not silently reselect/fallback under a different action law.
                terminal_execution = dict(**proposal_diagnostics, execution_certificate_valid=False)
                failures += 1; stop_reason = 'stale_execution_snapshot'; break
            proposal_diagnostics['execution_certificate_valid'] = True
            fallbacks += int(fallback)
        elif dare is None or target is None:
            target, executed, fallback = safe_target(belief, first, location, env.belief_info, cfg['radius'])
            fallbacks += int(fallback)
        else:
            executed = None; fallback = False
        if target is None:
            if execution_decision is not None:
                terminal_execution = proposal_diagnostics
            failures += 1; stop_reason = 'no_safe_route'; break
        segment_prediction = segment_std = None
        if selective is not None:
            if not fallback:
                segment_prediction = selective_prediction
            proposal_diagnostics['selective_executed_change'] = not np.array_equal(
                target, proposal_diagnostics['selective_reference'])
        elif frozen is not None:
            if fallback:
                proposal_diagnostics.update(cf_predicted_gain=None, cf_gain_upper=None)
            else:
                segment_prediction = float(scores[index])
        elif executed is not None:
            with torch.no_grad():
                prior = utility(torch.as_tensor(belief.segment_components[executed:executed+1], device=device), cfg['weights'])
                mu, sigma = reward.predict(reward_features[executed:executed+1], prior,
                    torch.as_tensor(belief.segment_components[executed:executed+1, 0], device=device)*cfg['weights'][0]-prior)
                segment_prediction, segment_std = float(mu[0]), float(sigma[0])
        planning_seconds = time.perf_counter()-cycle_start-overhead
        before = int(np.sum(env.robot_belief == FREE))
        length = float(np.linalg.norm(target-location))
        revisited = length if visits.get(edge_key(location, target), 0) else 0.
        # Execute just one checked graph edge; no latent sequence indices survive.
        env.step(target, 0)
        # Post-execution evaluator diagnostic only; never used for selection or learning.
        truth_info = MapInfo(env.ground_truth, env.belief_origin_x, env.belief_origin_y, env.cell_size)
        collisions += int(not segment_safe(location, target, truth_info, cfg['radius']))
        gain = (int(np.sum(env.robot_belief == FREE))-before)*env.cell_size**2
        if selective is not None:
            selective.observe(gain, length)
        visits[edge_key(location, target)] = visits.get(edge_key(location, target), 0)+1
        distance += length; redundant += revisited
        graph_start = time.perf_counter()
        robot.update_graph(env.belief_info, target.copy())
        graph_seconds = time.perf_counter()-graph_start
        planning_seconds += graph_seconds
        # Risk is a belief proxy; collision count is not substituted for risk labels.
        risk = float(belief.segment_components[executed, 3]) if executed is not None else 0.
        observed_components = torch.tensor([gain, length, length/cfg['speed'], risk, revisited], device=device)
        realized = float(utility(observed_components, cfg['weights']))
        if adapter is not None and executed is not None and dare is None and cfg['mode'] != 'classical':
            adapter.observe(reward_features[executed], realized, float(observed_components[0])*cfg['weights'][0]-realized)
        elapsed += length/cfg['speed'] + planning_seconds + overhead
        coverage = float(np.sum(env.robot_belief == FREE)/denominator)
        progress.observe(int(np.sum(env.robot_belief == FREE)), distance, elapsed)
        records.append(dict(step=step, coverage=coverage, remaining_free_cells=denominator-progress.observed, distance=distance, time=elapsed,
                            location_before=location.tolist(), executed_target=target.tolist(),
                            selected_frontier_sequence=selected_sequence,
                            observed_components=observed_components.cpu().tolist(),
                            predicted_sequence_utility=predicted, realized_segment_utility=realized,
                            predicted_segment_utility=segment_prediction, segment_reward_std=segment_std,
                            gain=gain, redundant_distance=redundant, inference_seconds=inference_seconds,
                            planning_seconds=planning_seconds, graph_update_seconds=graph_seconds, fallback=fallback,
                            **proposal_diagnostics, **update))
        if progress.complete:
            stop_reason = completion_reason
            break
    summary = dict(map_index=map_index, seed=seed, mode=cfg['mode'], training_maps=training,
                   initial_coverage=initial_coverage, coverage=records[-1]['coverage'] if records else initial_coverage,
                   **progress.summary(), distance=distance, modeled_time=elapsed,
                   redundant_distance=redundant,
                   collision_count=collisions, collision_rate=collisions/max(len(records), 1),
                   planning_failures=failures, fallbacks=fallbacks, steps=len(records), stop_reason=stop_reason,
                   inference_mean=float(np.mean([r['inference_seconds'] for r in records])) if records else 0.,
                   adaptation_seconds=adapt_total,
                   efficiency=sum(r['gain'] for r in records)/max(distance, 1e-9),
                   checkpoint=str(checkpoint) if checkpoint else None, untrained=checkpoint is None and cfg['mode'] not in ('classical',))
    if terminal_execution is not None:
        summary['execution_terminal_diagnostics'] = terminal_execution
    predictor = selective.predictor if selective is not None else frozen
    if predictor is not None:
        summary.update(predictor_sha256=predictor.hashes, predictor_protocol_sha256=predictor.protocol)
    return summary, records, demonstrations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True); parser.add_argument('--checkpoint')
    parser.add_argument('--maps', type=int, nargs='+', default=[0]); parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--steps', type=int); parser.add_argument('--device'); parser.add_argument('--output', required=True)
    parser.add_argument('--coverage-target', type=coverage_target, help='Observed free-space fraction to reach, e.g. 1.0 for exact 100%%')
    parser.add_argument('--devices', nargs='+', help='Parallel episode workers, e.g. cuda:0 cuda:1')
    parser.add_argument('--shard-index', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--shard-count', type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument('--save-visuals', action='store_true', default=True, help='Save replay PNG/GIF after each episode; rendering excluded from recorded timing')
    parser.add_argument('--no-save-visuals', dest='save_visuals', action='store_false', help='Explicitly disable default replay rendering')
    parser.add_argument('--gifs-dir', help='Shared GIF directory; defaults to OUTPUT/gifs')
    parser.add_argument('--allow-untrained', action='store_true')
    args = parser.parse_args(); normalize_args(args); validate_output(args.output)
    if args.devices:
        from bafm.parallel import run_evaluation
        run_evaluation(args, args.devices)
        return
    if not 0 <= args.shard_index < args.shard_count:
        parser.error('Invalid shard')
    cfg = load(args.config)
    if args.coverage_target is not None: cfg['coverage_target'] = args.coverage_target
    if args.steps: cfg['max_steps'] = args.steps
    if args.device: cfg['device'] = args.device
    if not args.checkpoint and cfg['mode'] != 'classical' and not args.allow_untrained:
        parser.error('Provide --checkpoint; --allow-untrained is only for integration smoke tests')
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    (output/'config.json').write_text(json.dumps(cfg, indent=2))
    map_names = sorted(p.name for p in project_path('maps_test').iterdir())
    checkpoint_hash = None
    if args.checkpoint:
        with open(args.checkpoint, 'rb') as checkpoint_file:
            checkpoint_hash = hashlib.file_digest(checkpoint_file, 'sha256').hexdigest()
    metadata = dict(checkpoint_sha256=checkpoint_hash, torch=torch.__version__, numpy=np.__version__, device=cfg['device'], maps=map_names,
                    coverage_target=cfg['coverage_target'], coverage_denominator='all ground-truth free cells; evaluator only',
                    seeds=args.seeds, shard_index=args.shard_index, shard_count=args.shard_count, protocol='DARE fixed test starts; modeled time = distance/speed + planning + adaptation')
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    with (output/'episodes.jsonl').open('w') as f:
        for mi, index in enumerate(args.maps):
            for si, seed in enumerate(args.seeds):
                if (mi*len(args.seeds)+si) % args.shard_count != args.shard_index:
                    continue
                summary, trace, _ = episode(cfg, index, seed, args.checkpoint)
                summary['map_file'] = map_names[index % len(map_names)]
                summary['device'] = cfg['device']
                f.write(json.dumps(summary)+'\n'); f.flush()
                (output/f'trace_{index}_{seed}.json').write_text(json.dumps(trace, indent=2))
                print(json.dumps(summary), flush=True)
                if args.save_visuals:
                    from bafm.visualize import save_episode_visuals
                    save_episode_visuals(output, index, seed, args.gifs_dir)


if __name__ == '__main__':
    main()

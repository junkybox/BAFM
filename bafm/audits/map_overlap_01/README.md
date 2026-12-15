# Map-overlap audit and split correction

## Findings

The audit examined all **4,000 training images and 100 test images**, using the same grayscale conversion, 2× minimum downsampling and occupancy thresholds as DARE's simulator.

- **No cross-folder exact duplicates** were found in file bytes, decoded pixels, simulator occupancy, or cropped occupancy under rotations/reflections.
- No test map exceeded the chosen **0.90 normalized free-space IoU screening threshold** against its shortlisted training matches. The largest measured match was **0.6144**. This approximate nearest-layout screen is not an exhaustive proof of independent dataset provenance or unrelated geometry.
- **The training folder has only 1,005 distinct canonical layouts.** There are 1,003 repeated-layout groups across the full corpus, despite no byte-identical or direct occupancy-identical files. Rotated/reflected variants explain this distinction.
- **The historical training/validation split leaked layout information.** `maps_train/1004.png` (validation index 7) is the same canonical layout as `maps_train/1002.png` and `maps_train/1003.png` (training indices 5 and 6). See [aligned evidence](validation_overlap.png).
- The eight collected files represented only **five independent canonical layouts**, and the validation layout was already represented in training. The historical held-out loss and best-checkpoint selection therefore were not based on an unseen layout.

Matching filenames across folders do not imply matching maps: `maps_train/10.png` and `maps_test/10.png`, for example, are different layouts.

## Interpretation of existing results

The measured test rollouts and static-versus-B-AFM comparisons remain recorded outcomes on these five test maps. This audit found no exact train/test map leakage explaining those outcomes. However, the earlier validation-based checkpoint choice is compromised, and prior statements calling validation map 7 independent were incorrect. Existing checkpoint weights cannot be made clean by merely relabeling the split; retraining is required for a clean model-selection experiment.

The five already examined test files—`1.png`, `10.png`, `100.png`, `11.png`, `12.png`—are now development/evaluation history. Do not optimize against them and then present them as an untouched final test set.

## Saved artifacts

- `inventory.json`: filename, original sorted index, hashes, shape and free-cell count for all 4,100 maps.
- `duplicates.json`: complete duplicate groups for each identity definition.
- `historical_split.json`: the actual seven training files, validation file and five evaluated test files.
- `near_matches.json`: shortlisted nearest cross-folder layouts, plus the strongest match among the eight used files.
- `summary.json`: machine-readable audit counts and selected-map comparisons.
- `layout_review.png`: visually inspect the closest screened pairs. Images are shown in original orientation; IoU searches rotations/reflections.
- `validation_overlap.png`: three historical training/validation layouts aligned to show exact equivalence.
- `proposed_split.json`: deterministic **group-disjoint** allocation of the full training corpus: 3,603 training files, 397 validation files, and 95 not-yet-evaluated test candidates. Exact-equivalent layout groups never cross partitions. Near similarity within training/validation and dataset generator provenance remain unverified.
- `pilot_split.json`: a smaller reproducible fresh-training plan with **16 distinct training layouts, four distinct validation layouts and 20 untouched test candidates**. One representative per training/validation layout avoids overweighting augmentations in this pilot. Candidate test membership is based on audit/history, not policy performance.

The map generator, augmentation lineage and source environment IDs are not documented in the inspected repository README. This audit cannot establish independence at the original source-environment level. No map was moved or modified.

## Training code correction

`bafm.train.partition_by_layout` now partitions by canonical occupancy layout rather than filenames. By default the final collected map's entire equivalent-layout group is held out. An explicit `--split PATH` loads filename-based train/validation partitions and rejects any exact-layout overlap, uncovered collected maps or empty partition. At least two distinct layouts are required.

For the existing 512-snapshot dataset, the corrected default holds out indices **5, 6 and 7**, leaving **320 training snapshots / 192 validation snapshots**. This contains four training layouts and one validation layout; it fixes exact overlap but remains a very small experiment. It does not retroactively change old `training.json`, checkpoints or sweep results.

For broader retraining, use `pilot_split.json`. Its `collection_indices` can be passed to `bafm.train --maps`, along with `--split bafm/audits/map_overlap_01/pilot_split.json`. Use its `test_indices` only after model/hyperparameter decisions are frozen. The original integer indices remain valid because files were not moved; the manifests also record explicit paths to avoid confusing lexicographic sorting with numeric filename order.

## Screening method and limits

Canonical identity crops to the free-space bounding box, then hashes all eight square-grid rotations/reflections with shape included. This removes empty-border placement and orientation, but does not rescale shapes. Simulator preprocessing removes start-marker distinctions from occupancy; distinct starts on the same layout count as one layout group.

Near screening normalizes cropped free occupancy to 32×32, ranks training candidates by IoU over eight orientations, and refines the top 12 plus all eight historically used maps at 128×128. The threshold 0.90 is an explicit heuristic, not a learned equivalence criterion. It can miss related submaps, nonrigid variations and matches outside the shortlist, and normalization changes aspect ratio. Absence of flags is not a guarantee against every possible form of leakage.

## Fix verification

The existing 512-snapshot dataset partitions into 320 training / 192 validation samples with disjoint layout hashes. An explicitly leaking manifest was rejected with `ValueError`. A one-epoch CPU training/plotting smoke completed successfully in `/tmp/bafm_group_split_smoke`; this is not a replacement research checkpoint. No full retraining or new test evaluation was run.

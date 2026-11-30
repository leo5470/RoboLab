# How to evaluate trained handles_pnp policies

This guide covers PPS proxy pairs (`v_ref`, `v_task`) trained on the jugs_pnp_train datasets. Their
evaluation runs on the handles_pnp suite, against the frozen pi05 base. For the general PPS method
and how to read the report, see [pps_proxy_evaluation.md](pps_proxy_evaluation.md). This page covers
what is specific to handles_pnp.

## What gets evaluated

**Training data.** Each object has one T50 PPS file: 50 demonstrations, 10 human and 40 MimicGen
(milkjug_a01 has 9 human and 41 MimicGen). All 50 come from distinct training layouts in zone A.
The latest set was built 2026-11-29. Its MimicGen demos used `--interpolation-s 0.4`, and its
prompts are the plain names below. The set is archived in
`output/exports/jugs_pnp_train_7obj_T50_pps_20261129.zip`.

**Evaluation suite.** `robolab/tasks/handles_pnp` holds 550 tasks: 11 objects × 50 layouts. The
layouts are v2 scene layouts 50–99 inside the handle-grasp zone. Their footprint centres lie in
x 0.455–0.7375 and y 0.1125–0.3875, at least 2.5 cm from every training layout. Seven of the 11
objects have training data:

| Object | Prompt | Noise label (`--pps-task`) | Base run folder (run 13) | Base successes |
|---|---|---|---|---|
| milkjug_a01 | Pick up the milk jug and place it in the grey bin. | `SimplePnp230MilkjugA01` | `output/pps_handles_base_milkjug_a01_20261127` | 50/50 |
| milkjug_a02 | Pick up the milk jug and place it in the grey bin. | `SimplePnp231MilkjugA02` | `output/pps_handles_base_milkjug_a02_20261127` | 40/50 |
| milkjug_a03 | Pick up the milk jug and place it in the grey bin. | `SimplePnp232MilkjugA03` | `output/pps_handles_base_milkjug_a03_20261127` | 30/50 |
| mug_301 | Pick up the mug and place it in the grey bin. | `SimplePnp301Mug` | `output/pps_handles_base_mug_301_20261127` | 39/50 |
| pitcher_303 | Pick up the pitcher and place it in the grey bin. | `SimplePnp303Pitcher` | `output/pps_handles_base_pitcher_303_20261127` | 0/50 |
| utilityjug_a01 | Pick up the jug and place it in the grey bin. | `SimplePnp283UtilityjugA01` | `output/pps_handles_base_utilityjug_a01_20261127` | 39/50 |
| utilityjug_a02 | Pick up the jug and place it in the grey bin. | `SimplePnp284UtilityjugA02` | `output/pps_handles_base_utilityjug_a02_20261127` | 30/50 |

An object's 50 eval tasks are the `manifest.json` rows whose `target` is the object. For mug_301 and
pitcher_303, also match `catalog_index` 301 or 303: the suite has a second mug (073) and a second
pitcher (074). Take the `class_name` values in `layout` order. The classes are named
`SimplePnpV2<num><Object><layout>Task`, e.g. `SimplePnpV2230MilkjugA0150Task`.

**Arms.** Each arm runs one episode per layout:

| Arm | Client flags | Meaning |
|---|---|---|
| base | `--mode none --gamma 0` | frozen pi05. Reuse run 13; do not rerun it |
| pure | `--mode naive --gamma 1` | `v_task` alone, i.e. the task proxy without the base |
| PPS γ | `--mode pps --gamma 0.4` (and `0.8`) | base + γ·(`v_task` − `v_ref`) |

## Keep runs comparable with the base

Layout *i* of a new arm is compared with layout *i* of run 13, so everything except the policy must
match run 13:

- **Same tasks and prompts.** Use `--task-dirs handles_pnp`. Run 13 already used the plain-name
  prompts. Run 12 used the old prompts ("milkjug_a01" etc.), so do not compare with it.
- **Same noise keys.** Pass `--pps-task` with the label in the table. The label salts each chunk's
  noise seed, and run 13 used exactly these labels.
- **Same client protocol.** Use one episode per layout (`--num-envs 1 --num-runs 1`), the default
  open-loop horizon, `--video-mode none`, and Kit's rate limiter off. Run no settle step: v2
  scenes start with the object resting on the table. The settle protocol applies only to v1 scenes.
- **One server for all arms.** Load every pair into one PPS server (`MODE=none`, one `--arm` per
  pair), so the base path and the steered paths go through the same code.

## GPU layout

There are two RTX 4090s (24 GB each). A PPS server holding a few pairs takes about 9.5 GB, and one
Isaac simulation takes about 7.7 GB. **Never put the server and two simulations on the same card.**
PhysX then runs out of memory and logs `PxgCudaDeviceMemoryAllocator failed` or
`Scene state is corrupted`, but it does not exit. Every later episode runs to the step limit and is
recorded as an ordinary failure, so the arm looks plausibly bad.

The safe layout:

- the server and one simulation on GPU 1;
- two simulations on GPU 0, which can also carry SteamVR (~4.5 GB) when nobody is collecting;
- simulations started at least 60 s apart, each only when its card has at least 7.5 GB free;
- each simulation pinned to its card with `CUDA_VISIBLE_DEVICES=<gpu>` plus the Kit arguments
  below. `--device cuda:N` alone still lets Kit render on GPU 0.

Throughput is about 100 episodes an hour with three simulations. One arm on all 7 objects is 350
episodes, about 3.5 hours.

## Run it

`scripts/pps_single_stage/eval_proxy_pairs.py` runs everything. It checks the pairs, starts one
server, runs every arm over the object's 50 layouts and writes the paired report. Reuse run 13 as
the base with `--base-run`, and pass `--no-rate-limit`, because run 13 ran with Kit's rate limiter
off:

```bash
PAIRS=/path/to/unzipped/pairs
scripts/pps_single_stage/eval_proxy_pairs.py --task-dir handles_pnp --object milkjug_a01 \
    --pair T50=$PAIRS/SimplePnp230MilkjugA01 \
    --gammas 0.4 0.8 --naive-gammas 1 \
    --base-run output/pps_handles_base_milkjug_a01_20261127 \
    --no-rate-limit --server-gpu 1 --client-gpu 0 0 1 --stagger-s 60 --port 8070
```

- **`--object`** is the name from the first column of the table above. For the second mug and
  pitcher use `mug_301` and `pitcher_303`; a bare `mug` or `pitcher` is refused because it names two
  objects.
- **The pair folder** may hold `v_ref/` and `v_task/`, or `v_ref_rel/` and `v_task_rel/`. Each
  `final.pt` is checked against the hash recorded at training time.
- **The noise label** defaults to the pairs' training task. Pairs trained on the jugs_pnp_train
  files have the task `SimplePnp<num><Object>`, the same label run 13 used. If the script prints
  `note: noise-key label ... differs`, stop and check the pair: its layouts would not pair with run 13.
- **The runs:** `--gammas 0.4 0.8` runs the PPS arms and `--naive-gammas 1` the pure arm.
  `--client-gpu 0 0 1` puts two simulations on GPU 0 and one beside the server on GPU 1.
- **Several objects:** run the script once per object, one after another. Each run starts its own
  server, so two at once would need different `--port` values and break the GPU layout.

Add `--dry-run` first: it prints the server and client commands without starting anything. A rerun
of the same command skips finished arms and resumes an interrupted one.

**Outputs** go under `output/`, named with the default prefix `pps_handles_pnp_<object>_fast`:

| Path | Content |
|---|---|
| `pps_handles_pnp_<object>_fast_<pair>_g04_<tag>/` | PPS γ 0.4 (`episode_results.jsonl`) |
| `pps_handles_pnp_<object>_fast_<pair>_naive_g1_<tag>/` | pure arm |
| `pps_handles_pnp_<object>_fast_eval_<tag>/` | `evaluation.json`, `server.log`, client logs, the paired report |

**PhysX failures.** The script stops a simulation as soon as its log shows
`PxgCudaDeviceMemoryAllocator failed` or `Scene state is corrupted`, and reports the arm as
incomplete. Episodes recorded after the failure are not valid. Delete those rows from
`episode_results.jsonl` and rerun with fewer simulations on that card.

**Stopping.** Send SIGINT to `eval_proxy_pairs.py`; SIGTERM leaves its server and clients running.
If you match processes with `pgrep -f` or `pkill -f`, the pattern can also match your own shell.
Stop processes by PID instead.

### Running the client by hand

To run one arm without the script, start the server once with every pair as an arm:

```bash
PORT=8070 SERVER_GPU=1 MODE=none GAMMA=0.0 \
  scripts/pps_single_stage/start_pps_server.sh \
    --arm p230=$PAIRS/SimplePnp230MilkjugA01/v_ref/final.pt,$PAIRS/SimplePnp230MilkjugA01/v_task/final.pt \
    > server.log 2>&1 &
```

Then run a client from the repository root. This example is PPS γ 0.4 on milkjug_a01, on GPU 0:

```bash
GPU=0
TASKS=$(.venv/bin/python -c "
import json
rows = json.load(open('robolab/tasks/handles_pnp/manifest.json'))['tasks']
print(' '.join(r['class_name'] for r in sorted(rows, key=lambda r: r['layout'])
               if r['target'] == 'milkjug_a01'))")
CUDA_VISIBLE_DEVICES=$GPU OMNI_KIT_ACCEPT_EULA=Y .venv/bin/python policies/pps/run.py \
  --remote-host localhost --remote-port 8070 \
  --mode pps --gamma 0.4 --arm p230 --pps-task SimplePnp230MilkjugA01 \
  --headless --device cuda:0 --num-envs 1 --num-runs 1 --video-mode none \
  --task-dirs handles_pnp --output-folder-name pps_handles_<run>_milkjug_a01_g04_<date> \
  "--kit_args=--/renderer/multiGpu/enabled=false --/renderer/activeGpu=$GPU --/app/runLoops/main/rateLimitEnabled=false" \
  --task $TASKS
```

- `--device cuda:0` is correct even on GPU 1, because `CUDA_VISIBLE_DEVICES` leaves one card visible.
- Pass `--kit_args=...` as one token. As two tokens, argparse reads the value as an option and the
  client exits with code 2.
- For mug_301 and pitcher_303, also filter on `r['catalog_index']` (301 or 303).
- For the pure arm, use `--mode naive --gamma 1`.

When running by hand, you have to watch the client logs for the PhysX markers above yourself.

## Compare with the base

`eval_proxy_pairs.py` writes the paired report into its `_eval_` folder when it finishes. To build a
report yourself, for example for runs made by hand or to compare arms from different runs:

```bash
.venv/bin/python scripts/pps_single_stage/analyse_proxy_pairs.py \
  --base output/pps_handles_base_milkjug_a01_20261127 \
  --arm pure=output/pps_handles_pnp_milkjug_a01_fast_T50_naive_g1_<tag> \
  --arm g04=output/pps_handles_pnp_milkjug_a01_fast_T50_g04_<tag> \
  --csv milkjug_a01_layouts.csv
```

The report gives, for each arm, total successes and the layouts it won and lost against the base. It
also gives an exact two-sided McNemar p-value over the layouts where the two disagree. Report
results per object; the objects differ too much in base success to pool them. Run 13 scored
milkjug_a01 50/50 and pitcher_303 0/50.

## Earlier results on this suite

- **Run 13**, the base with the current prompts: 340/550 over all 11 objects. Per-object numbers for
  the 7 trained objects are in the table above.
- **Run 14**, the released_v1 milkjug T50 pairs (trained before this dataset, on v1 layouts) on
  milkjug_a01/a02: every arm was below the base. milkjug_a01 scored pure 24, γ0.4 28 and γ0.8 30
  against a base of 50. milkjug_a02 scored pure 16, γ0.4 21 and γ0.8 29 against 40. γ0.8 beat
  γ0.4, which beat pure, on both. Folders: `output/pps_handles_rel_<obj>_{pure,g04,g08}_20261127`.

Record every new run, with its folder, pairs, arms, GPUs and status, wherever the team tracks
evaluation runs. Several runs have had to be paused and resumed.

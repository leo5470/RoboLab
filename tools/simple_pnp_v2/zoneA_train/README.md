# zoneA_train scripts (snapshot)

Snapshot, taken 2026-11-30, of the scripts that built the jugs_pnp_train datasets (10 human + 40 MimicGen
demos per object, T50 PPS export). The working copies and all their data (selection/, targets/*_targets.json,
pools, logs) live in `output/simple_pnp_v2_validation/zoneA_train/`, which git ignores. The scripts read and
write that folder, so run them from there; this copy records what was run.

- `mimic_jug.sh JUG [GPU]`: MimicGen to TOTAL demos per object. Per-object options come from
  `targets/JUG_mimic.json`: `over_bin` (false for pitcher_303) and `interpolation_s` (0.4 for all seven since
  2026-11-29; the default of 1.0 s slowed short lift->carry connections to ~0.1 m/s).
- `build_pps.py JUG [--device cuda:N]`: pool, training file and PPS export. Takes the prompt from the
  current task files (freeze_training_plan(instruction=)).
- `write_viewer_selections.py [OBJ ...]`: demo-library viewer selections and human-video labels.
- `view_handles.sh server|worker`: demo-library viewer over these folders.
- `targets/*_pps_humans.json`: which 10 human recordings mug_301 / pitcher_303 export.
- `NOTES_20261126.md`: the original layout and collection notes.

Some scripts (gen_train.py, select_train.py, write_train.py, verify_train.py, write_all_layouts.py) hard-code
the repository path /tmp2/leocheng/forks/RoboLab.

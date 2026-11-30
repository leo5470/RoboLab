#!/usr/bin/env python3
"""Record instruction-only task-file changes so older recordings still pass the task-source check.

Compares original task files (e.g. extracted from a backup) with the current files under
robolab/tasks. For every file that changed, it requires that the two are identical once their
class-level ``instruction = ...`` values are blanked, then appends an entry to
``task_source_history.json`` in that task directory:

    {"recorded_sha256": <original file>, "neutral_sha256": <instruction-blanked digest>,
     "kind": "changed_instruction", "reason": ...}

Any other difference is reported and not recorded (exit 1). Metadata only; imports no tasks.

    .venv/bin/python scripts/record_task_source_history.py --old-root EXTRACTED/robolab/tasks \
        --task-dir jugs_pnp_train --reason "plain object names in prompts (2026-11-27)"
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robolab.core.task.task_index import TASK_SOURCE_HISTORY, instruction_neutral_sha256  # noqa: E402

TASKS = Path(__file__).resolve().parents[1] / "robolab" / "tasks"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old-root", type=Path, required=True, help="directory holding the original task dirs")
    p.add_argument("--task-dir", action="append", required=True, help="task directory under robolab/tasks")
    p.add_argument("--reason", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    bad = 0
    for task_dir in args.task_dir:
        history_path = TASKS / task_dir / TASK_SOURCE_HISTORY
        history = json.loads(history_path.read_text()) if history_path.exists() else {"schema_version": 1, "files": {}}
        added = same = 0
        for old in sorted((args.old_root / task_dir).glob("*.py")):
            current = TASKS / task_dir / old.name
            if not current.is_file():
                continue
            old_bytes, new_bytes = old.read_bytes(), current.read_bytes()
            old_sha = hashlib.sha256(old_bytes).hexdigest()
            if old_sha == hashlib.sha256(new_bytes).hexdigest():
                same += 1
                continue
            try:
                neutral = instruction_neutral_sha256(old_bytes, old)
                ok = neutral == instruction_neutral_sha256(new_bytes, current)
            except (SyntaxError, ValueError) as error:
                print(f"skip {task_dir}/{old.name}: {error}")
                bad += 1
                continue
            if not ok:
                print(f"skip {task_dir}/{old.name}: differs outside the instruction assignment")
                bad += 1
                continue
            entries = history["files"].setdefault(old.name, [])
            if not any(e["recorded_sha256"] == old_sha for e in entries):
                entries.append({"recorded_sha256": old_sha, "neutral_sha256": neutral,
                                "kind": "changed_instruction", "reason": args.reason})
                added += 1
        print(f"{task_dir}: {added} entries added, {same} unchanged files")
        if not args.dry_run and added:
            history_path.write_text(json.dumps(history, indent=1, sort_keys=True) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

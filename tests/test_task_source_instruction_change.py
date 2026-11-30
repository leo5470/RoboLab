"""Recorded task hashes stay valid for instruction-only changes listed in task_source_history.json."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from robolab.core.task.task_index import TASK_SOURCE_HISTORY, ResolvedTask, instruction_neutral_sha256

ROOT = Path(__file__).resolve().parents[1]
OLD = b'''class DemoTask:
    scene = import_scene("demo.usda", ["milkjug_a01"])
    instruction = {
        "default": 'Pick up the milkjug_a01 and place it in the grey bin.',
        "specific": 'Grasp the milkjug_a01 from the tabletop.',
    }
    episode_length_s: int = 50
'''
NEW = OLD.replace(b"the milkjug_a01", "the milk jug \u2014 plain".encode())


def resolved(tmp_path, contents):
    path = tmp_path / "train" / "demo_task.py"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(contents)
    return ResolvedTask("DemoTask", path, tmp_path, ("train",), hashlib.sha256(contents).hexdigest(), "test", 0.)


def recorded(contents):
    return {"schema_version": 1, "task_file": "train/demo_task.py", "class_name": "DemoTask",
            "sha256": hashlib.sha256(contents).hexdigest()}


def write_history(tmp_path, old=OLD, kind="changed_instruction"):
    entry = {"recorded_sha256": hashlib.sha256(old).hexdigest(), "neutral_sha256": instruction_neutral_sha256(old),
             "kind": kind, "reason": "test"}
    (tmp_path / "train" / TASK_SOURCE_HISTORY).write_text(json.dumps({"schema_version": 1,
                                                                      "files": {"demo_task.py": [entry]}}))


def test_neutral_digest_ignores_only_instruction():
    assert instruction_neutral_sha256(OLD) == instruction_neutral_sha256(NEW)
    assert instruction_neutral_sha256(OLD) != instruction_neutral_sha256(OLD.replace(b"50", b"60"))
    with pytest.raises(ValueError):
        instruction_neutral_sha256(b"class A:\n    x = 1\n")


def test_listed_instruction_change_is_allowed_and_described(tmp_path):
    task = resolved(tmp_path, NEW)
    write_history(tmp_path)
    difference = task.verify_expected_source(recorded(OLD))
    assert difference["kind"] == "changed_instruction"
    assert difference["recorded_sha256"] == recorded(OLD)["sha256"]
    assert difference["current_sha256"] == task.sha256


def test_instruction_change_without_history_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="sha256 does not match"):
        resolved(tmp_path, NEW).verify_expected_source(recorded(OLD))


def test_other_changes_are_rejected_even_with_history(tmp_path):
    task = resolved(tmp_path, NEW.replace(b"episode_length_s: int = 50", b"episode_length_s: int = 60"))
    write_history(tmp_path)
    with pytest.raises(ValueError, match="sha256 does not match"):
        task.verify_expected_source(recorded(OLD))


def test_unlisted_recorded_hash_is_rejected(tmp_path):
    other = OLD.replace(b"grey bin", b"blue bin")
    task = resolved(tmp_path, NEW)
    write_history(tmp_path)  # lists OLD only
    with pytest.raises(ValueError, match="sha256 does not match"):
        task.verify_expected_source(recorded(other))


def test_recorder_script_refuses_non_instruction_changes(tmp_path):
    old_root, tasks = tmp_path / "old", ROOT / "robolab" / "tasks"
    (old_root / "single_pnp").mkdir(parents=True)
    # Pick a real task file and alter something outside its instruction: must be refused, nothing written.
    real = next((tasks / "single_pnp").glob("*_task.py"))
    (old_root / "single_pnp" / real.name).write_bytes(real.read_bytes() + b"\n# extra\nX = 1\n")
    run = subprocess.run([sys.executable, str(ROOT / "scripts/record_task_source_history.py"), "--old-root", str(old_root),
                          "--task-dir", "single_pnp", "--reason", "test", "--dry-run"], capture_output=True, text=True)
    assert run.returncode == 1 and "differs outside the instruction assignment" in run.stdout

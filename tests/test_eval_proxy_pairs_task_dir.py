"""eval_proxy_pairs.py: layouts from any task folder, catalog-number object names, both pair folder layouts."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("eval_proxy_pairs", ROOT / "scripts/pps_single_stage/eval_proxy_pairs.py")
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def write_task(folder, number, name, layout):
    cls = f"SimplePnpV2{number}{name.title().replace('_', '')}{layout}Task"
    (folder / f"pnp_{number}_{name}_{layout}_task.py").write_text(f"class {cls}(Task):\n    pass\n")
    return cls


def test_layout_order_and_catalog_number(tmp_path):
    want = [write_task(tmp_path, "301", "mug", layout) for layout in (50, 51, 99)]
    write_task(tmp_path, "073", "mug", 50)
    write_task(tmp_path, "061", "ceramic_mug", 50)
    with pytest.raises(SystemExit, match="mug_073, mug_301"):
        EVAL.object_tasks("mug", tmp_path)
    assert EVAL.object_tasks("mug_301", tmp_path) == ("mug", "301", want)
    assert EVAL.object_tasks("ceramic_mug", tmp_path)[:2] == ("ceramic_mug", "061")
    with pytest.raises(SystemExit, match="No tasks"):
        EVAL.object_tasks("mug_999", tmp_path)


def test_real_handles_pnp_folder():
    name, number, classes = EVAL.object_tasks("pitcher_303", ROOT / "robolab/tasks/handles_pnp")
    assert (name, number, len(classes)) == ("pitcher", "303", 50)
    assert classes[0].endswith("50Task") and classes[-1].endswith("99Task")


@pytest.mark.parametrize("parts", [("v_ref", "v_task"), ("v_ref_rel", "v_task_rel")])
def test_pair_folder_layouts(tmp_path, parts):
    for part in parts:
        (tmp_path / part).mkdir()
        (tmp_path / part / "final.pt").write_bytes(part.encode())
    (tmp_path / parts[1] / "manifest.json").write_text(json.dumps({"meta": {"contract": {"task": "SimplePnp301Mug"}}}))
    info = EVAL.pair_info("p", tmp_path, verify=False)
    assert info["v_ref"].endswith(f"{parts[0]}/final.pt") and info["task"] == "SimplePnp301Mug"


def test_pair_folder_must_be_unambiguous(tmp_path):
    for part in ("v_ref", "v_task", "v_ref_rel", "v_task_rel"):
        (tmp_path / part).mkdir()
    with pytest.raises(SystemExit, match="exactly one"):
        EVAL.pair_info("p", tmp_path, verify=False)

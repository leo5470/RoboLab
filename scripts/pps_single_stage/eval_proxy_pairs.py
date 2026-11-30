#!/usr/bin/env python3
"""Evaluate trained PPS proxy pairs on an object's layouts, paired with the base policy.

The layouts are the object's tasks in one task folder: robolab/tasks/single_pnp_v2 by default, or
another one with --task-dir (e.g. handles_pnp, see docs/handles_pnp_evaluation.md).

One PPS server (default mode none, one --arm per pair) answers every run, so the base policy and
every steered arm go through the same code path, client flags and noise keys, and layout i of one
run can be compared with layout i of another. The runs are

    base            gamma 0 (taken from --base-run when that names a finished run of these layouts)
    PAIR x GAMMA    --mode pps, for every --pair and every gamma

each with one episode per layout, no video, written to output/<prefix>_<run>_<tag>/. A run that is
already complete is skipped and an interrupted one resumes, so the same command can be repeated.
The paired report (analyse_proxy_pairs.py) is written to output/<prefix>_eval_<tag>/ at the end.

    scripts/pps_single_stage/eval_proxy_pairs.py --object utilityjug_a01 \
        --pair T50=/path/SimplePnp283UtilityjugA01_T50 --pair T200=/path/SimplePnp283UtilityjugA01_T200 \
        --gammas 0.4 0.8

A pair folder holds v_ref/ and v_task/, each with final.pt, manifest.json and tracking.json, as the
training job writes them. See docs/pps_proxy_evaluation.md.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASK_ROOT = REPO / "robolab/tasks"
DEFAULT_TASK_DIR = "single_pnp_v2"
SERVER = REPO / "scripts/pps_single_stage/start_pps_server.sh"
NO_RATE_LIMIT = "--/app/runLoops/main/rateLimitEnabled=false"  # Kit's wall-clock pacing of the render loop
ANALYSE = REPO / "scripts/pps_single_stage/analyse_proxy_pairs.py"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def object_tasks(name, folder=TASK_ROOT / DEFAULT_TASK_DIR):
    """(object name, task number, [task class per layout, in layout order]) of an object.

    ``name`` is the object name in the task file names, such as ``utilityjug_a01``. When two catalog
    objects share a name (mug 073 and 301), add the catalog number: ``mug_301``.
    """
    def scan(object_name):
        pattern = re.compile(rf"^pnp_(\d+)_{re.escape(object_name)}_(\d+)_task\.py$")
        return sorted((int(m.group(2)), m.group(1), path) for path in Path(folder).iterdir()
                      if (m := pattern.match(path.name)))

    found, number = scan(name), None
    if not found and (m := re.fullmatch(r"(.+)_(\d{3})", name)):
        name, number = m.group(1), m.group(2)
        found = [row for row in scan(name) if row[1] == number]
    if not found:
        raise SystemExit(f"No tasks for object {name!r}" + (f" number {number}" if number else "") + f" in {folder}")
    numbers = sorted({row[1] for row in found})
    if len(numbers) > 1:
        raise SystemExit(f"{name!r} names several objects in {folder} ({', '.join(numbers)}); "
                         f"pass one of {', '.join(f'{name}_{n}' for n in numbers)}")
    classes = []
    for _, _, path in found:
        match = re.search(r"^class (\w+)\(Task\)", path.read_text(), re.M)
        if not match:
            raise SystemExit(f"No task class in {path}")
        classes.append(match.group(1))
    return name, found[0][1], classes


def parse_layouts(text, count):
    """Indices from ``0-49`` or ``0,3,10-12``."""
    picked = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        picked += range(int(low), int(high or low) + 1)
    if not picked or min(picked) < 0 or max(picked) >= count or len(set(picked)) != len(picked):
        raise SystemExit(f"--layouts {text!r} must name distinct layouts between 0 and {count - 1}")
    return picked


def pair_info(name, folder, verify=True):
    """Paths, hashes and training contract of one pair; checks each file against what training recorded."""
    folder, info = Path(folder).resolve(), {"name": name}
    # Training writes v_ref/ and v_task/; pairs trained on relative joint positions use v_ref_rel/ and v_task_rel/.
    layouts = [parts for parts in (("v_ref", "v_task"), ("v_ref_rel", "v_task_rel"))
               if all((folder / part).is_dir() for part in parts)]
    if len(layouts) != 1:
        raise SystemExit(f"{name}: {folder} must hold exactly one of v_ref/ + v_task/ or v_ref_rel/ + v_task_rel/")
    ref_dir, task_dir = layouts[0]
    info["folders"] = [ref_dir, task_dir]
    for part, sub in (("v_ref", ref_dir), ("v_task", task_dir)):
        checkpoint = folder / sub / "final.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"{name}: missing {checkpoint}")
        info[part] = str(checkpoint)
        tracking = folder / sub / "tracking.json"
        recorded = json.loads(tracking.read_text()).get("final_sha256") if tracking.is_file() else None
        if verify:
            info[f"{part}_sha256"] = actual = sha256(checkpoint)
            if recorded and recorded != actual:
                raise SystemExit(f"{name}: {checkpoint} does not match the hash recorded at training time")
            if not recorded:
                print(f"{name}: no recorded hash for {part} (no tracking.json); not verified", flush=True)
    manifest = folder / task_dir / "manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text()).get("meta", {})
        contract = meta.get("contract", {})
        info.update(task=contract.get("task"), prompt=contract.get("prompt"),
                    dataset_digest=contract.get("dataset_digest"), steps=meta.get("recipe", {}).get("steps"),
                    dataset_rows=meta.get("recipe", {}).get("dataset_size"))
        parent = meta.get("reference_parent_sha256")
        if verify and parent and parent != info["v_ref_sha256"]:
            raise SystemExit(f"{name}: v_task was not trained from this v_ref")
    return info


def gpu_free_mib(index):
    out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=memory.total,memory.used",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    total, used = (int(v) for v in out.strip().split(","))
    return total - used


def wait_for_memory(index, need_mib, what, wait=True):
    told = False
    while gpu_free_mib(index) < need_mib:
        if not wait:
            raise SystemExit(f"GPU {index} has under {need_mib} MiB free for {what}")
        if not told:
            print(f"waiting: GPU {index} has under {need_mib} MiB free for {what}", flush=True)
            told = True
        time.sleep(60)


def gamma_tag(gamma):
    return "g" + f"{gamma:g}".replace(".", "")


def finished(folder, tasks):
    """True when the run folder holds an episode for every layout."""
    path = Path(folder) / "episode_results.jsonl"
    if not path.is_file():
        return False
    done = {json.loads(line)["task_name"] for line in path.read_text().splitlines() if line.strip()}
    return set(tasks) <= done


def client_command(args, tasks, label, folder, arm=None, gamma=0.0, gpu=None, mode=None):
    steer = ["--mode", mode or args.mode, "--gamma", f"{gamma:g}", "--arm", arm] if arm else ["--mode", "none", "--gamma", "0.0"]
    return [str(REPO / ".venv/bin/python"), "policies/pps/run.py", "--remote-host", "localhost",
            "--remote-port", str(args.port), *steer, "--headless", "--device", "cuda:0",
            "--num-envs", "1", "--num-runs", "1", "--video-mode", "none", "--task-dirs", args.task_dir,
            "--pps-task", label, "--output-folder-name", folder,
            *(["--open-loop-horizon", str(args.open_loop_horizon)] if args.open_loop_horizon else []),
            f"--kit_args={pin_kit_args(args.slots[0] if gpu is None else gpu, args.no_rate_limit)}", "--task", *tasks]


def pin_kit_args(gpu, no_rate_limit):
    """Kit arguments that keep a simulation's renderer on one GPU (as tools/simple_pnp_v2/run_pinned.py does).

    --device alone does not: Kit renders on every GPU it can see through Vulkan, whatever CUDA_VISIBLE_DEVICES
    says, and with the simulation's CUDA context on another card a second simulation runs out of memory. The
    client's CUDA side is pinned by CUDA_VISIBLE_DEVICES (see client_env) and then addressed as cuda:0. Written
    as one --kit_args=VALUE token, because argparse reads a separate value starting with -- as an option.
    """
    kit = f"--/renderer/multiGpu/enabled=false --/renderer/activeGpu={gpu}"
    return f"{kit} {NO_RATE_LIMIT}" if no_rate_limit else kit


def client_env(gpu):
    return {**os.environ, "OMNI_KIT_ACCEPT_EULA": "Y", "CUDA_VISIBLE_DEVICES": str(gpu)}


PHYSX_GPU_FAILURE = (b"PxgCudaDeviceMemoryAllocator failed", b"Scene state is corrupted")


def physx_failed(log_path, offset):
    """(failed, new offset): whether the log gained a PhysX GPU allocation failure since offset.

    PhysX does not exit when it cannot allocate GPU memory: the scene is corrupted, every later episode
    runs to the step limit without the object moving, and is recorded as an ordinary failure.
    """
    start = max(0, offset - 64)  # overlap, so a marker split across two reads is still found
    with open(log_path, "rb") as stream:
        stream.seek(start)
        chunk = stream.read()
    return any(marker in chunk for marker in PHYSX_GPU_FAILURE), start + len(chunk)


def port_open(port):
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--object", required=True,
                        help="Object name as in the task files, e.g. utilityjug_a01; add the catalog number when "
                             "two objects share the name, e.g. mug_301")
    parser.add_argument("--task-dir", default=DEFAULT_TASK_DIR,
                        help=f"Task folder under robolab/tasks holding the layouts (default {DEFAULT_TASK_DIR}), "
                             "e.g. handles_pnp")
    parser.add_argument("--pair", action="append", default=[], metavar="NAME=DIR", required=True,
                        help="A trained pair: a short arm name and its folder (v_ref/ + v_task/, or v_ref_rel/ + v_task_rel/); repeat")
    parser.add_argument("--gammas", type=float, nargs="*", default=[0.4],
                        help="Steering strengths of --mode (default 0.4; may be empty when --naive-gammas is given)")
    parser.add_argument("--naive-gammas", type=float, nargs="*", default=[],
                        help="Also run every pair in naive mode at these gammas, in the same invocation and server "
                             "(naive at 1 is the task proxy alone)")
    parser.add_argument("--mode", choices=["pps", "naive"], default="pps",
                        help="Steering of the pair arms: pps adds gamma*(v_task - v_ref); naive adds gamma*(v_task - v_base), "
                             "so naive at gamma 1 is the task proxy alone. Naive runs are named <pair>_naive_g<gamma>")
    parser.add_argument("--layouts", default=None,
                        help="Positions in the object's layout order, e.g. 0-49 (default: all) or 0,3,7; position 0 is "
                             "the first layout, e.g. layout 50 in handles_pnp")
    parser.add_argument("--tag", default=date.today().strftime("%Y%m%d"), help="Suffix of the output folders")
    parser.add_argument("--prefix", default=None,
                        help="Output folder prefix (default pps_v2_<object>, or pps_<task-dir>_<object> with --task-dir)")
    parser.add_argument("--base-run", type=Path, default=None,
                        help="Finished base-policy run of the same layouts to pair with, made with the same "
                             "--pps-task label and flags under the current success rule; skips the base run")
    parser.add_argument("--pps-task", default=None, help="Noise-key label (default: the pairs' training task)")
    parser.add_argument("--port", type=int, default=8018)
    parser.add_argument("--server-gpu", type=int, default=1)
    parser.add_argument("--client-gpu", type=int, nargs="+", default=[0],
                        help="GPU of the simulations. One value: --parallel simulations on it. Several values: one "
                             "simulation slot per value, e.g. 0 0 1 runs two on GPU 0 and one on GPU 1 (--parallel ignored)")
    parser.add_argument("--parallel", type=int, default=3, help="Simulations at once on a single --client-gpu (default 3)")
    parser.add_argument("--stagger-s", type=float, default=90.0, help="Delay between simulation starts")
    parser.add_argument("--server-mib", type=int, default=9500, help="Free memory the server needs on its GPU")
    parser.add_argument("--client-mib", type=int, default=7000, help="Free memory one simulation needs on its GPU")
    parser.add_argument("--no-rate-limit", action="store_true",
                        help="Run every simulation without Kit's wall-clock rate limiter (faster; see docs/pps_proxy_evaluation.md). "
                             "Applies to the base run too; the default prefix gains _fast so that such runs are "
                             "not paired with rate-limited ones by accident")
    parser.add_argument("--open-loop-horizon", type=int, default=None,
                        help="Actions executed per predicted chunk, for every run including base (default: the "
                             "client's pi05 default, 15). When set, the default prefix gains _h<N> so such runs are "
                             "not paired with full-chunk ones by accident")
    parser.add_argument("--no-wait", action="store_true", help="Fail rather than wait when a GPU lacks free memory")
    parser.add_argument("--no-verify", action="store_true", help="Skip hashing the checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Print the server and client commands and stop")
    args = parser.parse_args(argv)
    args.slots = args.client_gpu * args.parallel if len(args.client_gpu) == 1 else list(args.client_gpu)

    if not re.fullmatch(r"[A-Za-z0-9_]+", args.task_dir) or not (TASK_ROOT / args.task_dir).is_dir():
        parser.error(f"--task-dir {args.task_dir!r} is not a folder under {TASK_ROOT}")
    object_name, number, classes = object_tasks(args.object, TASK_ROOT / args.task_dir)
    picked = parse_layouts(args.layouts, len(classes)) if args.layouts else list(range(len(classes)))
    tasks = [classes[i] for i in picked]
    pairs = []
    for item in args.pair:
        name, _, folder = item.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not folder or name in {p["name"] for p in pairs} | {"base"}:
            parser.error(f"--pair needs a unique NAME=DIR with a plain name (got {item})")
        pairs.append(pair_info(name, folder, verify=not (args.no_verify or args.dry_run)))
    expected = "SimplePnp" + number + "".join(part.capitalize() for part in object_name.split("_"))
    trained = {p.get("task") for p in pairs} - {None}
    if len(trained) > 1:
        parser.error(f"The pairs were trained for different tasks: {sorted(trained)}")
    label = args.pps_task or next(iter(trained), expected)
    if label != expected:
        print(f"note: noise-key label {label!r} differs from this object's task {expected!r}", flush=True)
    for pair in pairs:
        print(f"pair {pair['name']}: task {pair.get('task')}, {pair.get('steps')} steps on {pair.get('dataset_rows')} "
              f"rows, data {str(pair.get('dataset_digest'))[:12]}, prompt {pair.get('prompt')!r}", flush=True)

    scope = "v2" if args.task_dir == DEFAULT_TASK_DIR else args.task_dir
    prefix = args.prefix or (f"pps_{scope}_{args.object}" + ("_fast" if args.no_rate_limit else "")
                             + (f"_h{args.open_loop_horizon}" if args.open_loop_horizon else ""))
    report_dir = REPO / "output" / f"{prefix}_eval_{args.tag}"
    base_dir = args.base_run.resolve() if args.base_run else REPO / "output" / f"{prefix}_base_{args.tag}"
    if args.base_run and not finished(base_dir, tasks):
        parser.error(f"--base-run {base_dir} does not hold every requested layout")
    runs = [] if args.base_run else [{"name": "base", "folder": base_dir.name,
                                      "client": (base_dir.name, None, 0.0, None),
                                      "command": client_command(args, tasks, label, base_dir.name)}]
    sweeps = [(args.mode, gamma) for gamma in args.gammas] + [("naive", gamma) for gamma in args.naive_gammas]
    for mode, gamma in sweeps:
        for pair in pairs:
            steer = "" if mode == "pps" else f"_{mode}"
            folder = f"{prefix}_{pair['name']}{steer}_{gamma_tag(gamma)}_{args.tag}"
            runs.append({"name": f"{pair['name']}{steer.replace('_', '@')}@{gamma:g}", "folder": folder, "gamma": gamma,
                         "mode": mode,
                         "client": (folder, pair["name"], gamma, mode),
                         "command": client_command(args, tasks, label, folder, pair["name"], gamma, mode=mode)})
    server_env = {"PORT": str(args.port), "SERVER_GPU": str(args.server_gpu), "MODE": "none", "GAMMA": "0.0"}
    server_command = [str(SERVER), *(x for p in pairs for x in ("--arm", f"{p['name']}={p['v_ref']},{p['v_task']}"))]
    todo = [run for run in runs if not finished(REPO / "output" / run["folder"], tasks)]
    print(f"{len(tasks)} layouts of {args.object} in {args.task_dir}; label {label}; {len(runs)} runs, {len(todo)} to do",
          flush=True)
    if args.dry_run:
        print(" ".join(f"{k}={v}" for k, v in server_env.items()), " ".join(server_command))
        for run in todo:
            print(f"OMNI_KIT_ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES={args.slots[0]}", shlex.join(run["command"]))
        print(f"simulation slots (GPU per slot): {args.slots}")
        return 0

    report_dir.mkdir(parents=True, exist_ok=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    (report_dir / "evaluation.json").write_text(json.dumps({
        "object": args.object, "task_dir": args.task_dir, "layouts": picked, "tasks": tasks, "pps_task": label, "mode": args.mode, "gammas": args.gammas, "naive_gammas": args.naive_gammas,
        "pairs": pairs, "base_run": str(base_dir), "rate_limiter": not args.no_rate_limit, "open_loop_horizon": args.open_loop_horizon, "server": {"env": server_env, "command": server_command},
        "runs": runs, "robolab_revision": revision, "started_unix_s": time.time()}, indent=1) + "\n")
    failed = []
    if todo:
        if port_open(args.port):
            raise SystemExit(f"Port {args.port} is already in use; pass another --port")
        wait_for_memory(args.server_gpu, args.server_mib, "the PPS server", not args.no_wait)
        with (report_dir / "server.log").open("a") as log:
            server = subprocess.Popen(server_command, env={**os.environ, **server_env}, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        active = []
        try:
            for _ in range(240):  # the 3B base model takes a minute or two to load
                if port_open(args.port):
                    break
                if server.poll() is not None:
                    raise SystemExit(f"The PPS server exited ({server.returncode}); see {report_dir / 'server.log'}")
                time.sleep(5)
            else:
                raise SystemExit(f"The PPS server did not open port {args.port}; see {report_dir / 'server.log'}")
            print(f"server up on port {args.port} (GPU {args.server_gpu})", flush=True)
            queue, last_start = list(todo), 0.0
            while queue or active:
                for slot in list(active):
                    run, process = slot["run"], slot["process"]
                    broken, slot["offset"] = physx_failed(slot["log"], slot["offset"])
                    if broken and process.poll() is None:
                        print(f"{run['name']}: PhysX GPU allocation failure on GPU {slot['gpu']}; stopping it. Episodes "
                              f"recorded after the failure are not valid; see {slot['log']}", flush=True)
                        process.terminate()
                        process.wait()
                        failed.append(f"{run['name']} (PhysX GPU failure)")
                    if process.poll() is not None:
                        active.remove(slot)
                        complete = finished(REPO / "output" / run["folder"], tasks)
                        print(f"{run['name']}: client exit {process.returncode}, "
                              f"{'complete' if complete else 'INCOMPLETE'}", flush=True)
                        if not complete and not broken:
                            failed.append(run["name"])
                if server.poll() is not None:
                    raise SystemExit(f"The PPS server died ({server.returncode}); see {report_dir / 'server.log'}")
                free_slots = list(args.slots)
                for slot in active:
                    free_slots.remove(slot["gpu"])
                if queue and free_slots and time.time() - last_start >= args.stagger_s:
                    # the GPU with the most free slots first, so the simulations spread over the cards
                    gpu = max(free_slots, key=free_slots.count)
                    wait_for_memory(gpu, args.client_mib, f"run {queue[0]['name']}", not args.no_wait)
                    run = queue.pop(0)
                    folder, arm, gamma, mode = run["client"]
                    command = client_command(args, tasks, label, folder, arm, gamma, gpu=gpu, mode=mode)
                    log_path = report_dir / f"client_{run['folder']}.log"
                    with log_path.open("a") as log:
                        offset = log.tell()
                        process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                                   env=client_env(gpu))
                    active.append({"run": run, "process": process, "gpu": gpu, "log": log_path, "offset": offset})
                    last_start = time.time()
                    print(f"{run['name']}: started on GPU {gpu} -> output/{run['folder']}", flush=True)
                time.sleep(5)
        finally:
            for slot in active:
                slot["process"].terminate()
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    done = [run for run in runs if finished(REPO / "output" / run["folder"], tasks)]
    if not args.base_run and not finished(base_dir, tasks):
        print("The base run is incomplete; no report written", flush=True)
        return 1
    arms = [x for run in done if run["name"] != "base" for x in ("--arm", f"{run['name']}={REPO / 'output' / run['folder']}")]
    if arms:
        result = subprocess.run([sys.executable, str(ANALYSE), "--base", str(base_dir), *arms,
                                 "--csv", str(report_dir / "per_layout.csv")], capture_output=True, text=True)
        (report_dir / "report.txt").write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end="", flush=True)
        print(f"report: {report_dir / 'report.txt'}", flush=True)
    if failed:
        print(f"incomplete runs: {failed}; rerun the same command to resume them", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

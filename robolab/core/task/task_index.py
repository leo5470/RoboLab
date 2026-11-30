"""Metadata-only, scoped task lookup. Never import tasks, USD, or Isaac Lab."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time

# A generated placement-parameter line whose addition leaves the task otherwise
# byte-identical. speed_source only selects how resting speed is measured
# (simulator-reported vs pose-derived), so recordings made before it was added
# can still be replayed, rendered and used as MimicGen sources.
_SPEED_SOURCE_LINE = re.compile(rb'^[ \t]*"speed_source": "[a-z]+",\r?\n', re.M)

# Instruction (prompt) text never reaches the simulation, so a recording whose task file
# was later changed only in its class-level ``instruction = ...`` assignment still replays
# identically. Such changes are listed per task directory in this file.
TASK_SOURCE_HISTORY = "task_source_history.json"


def instruction_neutral_sha256(contents: bytes, path: Path | str = "<task>") -> str:
    """sha256 of a task file with every class-level ``instruction = ...`` value blanked."""
    text = contents.decode("utf-8")
    tree = ast.parse(text, filename=str(path))
    lines = text.splitlines(keepends=True)
    spans = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, ast.Assign):
                targets = item.targets
            elif isinstance(item, ast.AnnAssign) and item.value is not None:
                targets = [item.target]
            else:
                continue
            if any(isinstance(t, ast.Name) and t.id == "instruction" for t in targets):
                v = item.value
                spans.append((v.lineno, v.col_offset, v.end_lineno, v.end_col_offset))
    if not spans:
        raise ValueError(f"No class-level instruction assignment in {path}")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode("utf-8")))
    raw = text.encode("utf-8")
    def at(lineno, col):  # ast columns are UTF-8 byte offsets
        return offsets[lineno - 1] + col
    out, last = [], 0
    for l0, c0, l1, c1 in sorted(spans):
        out += [raw[last:at(l0, c0)], b"..."]
        last = at(l1, c1)
    out.append(raw[last:])
    return hashlib.sha256(b"".join(out)).hexdigest()


def normalize_task_dirs(task_dirs=None) -> tuple[str, ...]:
    """Keep the evaluation CLI's root-relative directory convention."""
    if task_dirs is None:
        from robolab.constants import DEFAULT_TASK_SUBFOLDERS

        task_dirs = DEFAULT_TASK_SUBFOLDERS
    if not isinstance(task_dirs, (list, tuple)) or not task_dirs:
        raise ValueError("task_dirs must be a nonempty list of task directories")
    result = []
    for name in task_dirs:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Task directory names must be nonempty strings")
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or str(path) == "." or "\\" in name:
            raise ValueError(f"Task directory must be relative to robolab/tasks: {name!r}")
        normalized = path.as_posix()
        if normalized not in result:
            result.append(normalized)
    return tuple(result)


def validate_task_source(source, *, task: str) -> dict | None:
    """Validate portable optional provenance without accessing the filesystem."""
    if source is None:
        return None
    if not isinstance(source, dict) or type(source.get("schema_version")) is not int or source["schema_version"] != 1:
        raise ValueError("Invalid task_source schema; expected version 1")
    path = source.get("task_file")
    if (not isinstance(path, str) or not path or Path(path).is_absolute()
            or ".." in Path(path).parts or "\\" in path or Path(path).suffix != ".py"):
        raise ValueError("task_source.task_file must be a root-relative Python task file")
    if source.get("class_name") != task:
        raise ValueError("task_source class_name conflicts with the recorded task")
    digest = source.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("task_source.sha256 must be a lowercase SHA-256 digest")
    return dict(source)


@dataclass(frozen=True)
class ResolvedTask:
    class_name: str
    task_file: Path
    task_root: Path
    task_dirs: tuple[str, ...]
    sha256: str
    method: str
    lookup_seconds: float

    def metadata(self) -> dict:
        return {
            "schema_version": 1,
            "class_name": self.class_name,
            "task_file": self.task_file.relative_to(self.task_root).as_posix(),
            "sha256": self.sha256,
            "lookup_method": self.method,
        }

    def verify_current(self) -> None:
        if hashlib.sha256(self.task_file.read_bytes()).hexdigest() != self.sha256:
            raise ValueError(f"Task definition changed after lookup: {self.task_file}")

    def _instruction_only_difference(self, source, contents, actual) -> dict | None:
        """Accept a recorded file whose only change is its instruction (prompt) text.

        The recorded file's contents are not kept, so the change must be vouched for by
        ``task_source_history.json`` beside the task file (written by
        scripts/record_task_source_history.py from the original files). An entry gives the
        recorded sha256 and the sha256 of that file with its instruction blocks blanked;
        the current file must blank to the same digest.
        """
        history = self.task_file.parent / TASK_SOURCE_HISTORY
        if not history.is_file():
            return None
        entries = json.loads(history.read_text()).get("files", {}).get(self.task_file.name, [])
        entry = next((e for e in entries if e.get("recorded_sha256") == source["sha256"]
                      and e.get("kind") == "changed_instruction"), None)
        if entry is None or instruction_neutral_sha256(contents, self.task_file) != entry.get("neutral_sha256"):
            return None
        difference = {"kind": "changed_instruction", "recorded_sha256": source["sha256"],
                      "current_sha256": actual["sha256"], "history": history.name,
                      "reason": entry.get("reason")}
        print(f"Task source {actual['task_file']}: recorded definition differs only by its instruction "
              f"text ({history.name})", flush=True)
        return difference

    def verify_expected_source(self, source) -> dict | None:
        """Require the recorded task file, allowing only added speed_source lines
        or an instruction-only change recorded in task_source_history.json.

        Returns None for an exact match (or no recorded source). When the current
        file differs from the recorded one only by added ``"speed_source": ...``
        lines, or only by instruction text, returns a description of that
        difference for the caller to record.
        """
        source = validate_task_source(source, task=self.class_name)
        if source is None:
            return None
        actual = self.metadata()
        for key in ("task_file", "class_name"):
            if source[key] != actual[key]:
                raise ValueError(f"Recorded task source {key} does not match the selected definition; "
                                 "restore the recorded task file before rendering")
        if source["sha256"] == actual["sha256"]:
            return None
        contents = self.task_file.read_bytes()
        if hashlib.sha256(contents).hexdigest() != self.sha256:
            raise ValueError(f"Task definition changed after lookup: {self.task_file}")
        lines = _SPEED_SOURCE_LINE.findall(contents)
        if not lines or hashlib.sha256(_SPEED_SOURCE_LINE.sub(b"", contents)).hexdigest() != source["sha256"]:
            difference = self._instruction_only_difference(source, contents, actual)
            if difference:
                return difference
            raise ValueError("Recorded task source sha256 does not match the selected definition; "
                             "restore the recorded task file before rendering")
        difference = {"kind": "added_speed_source", "recorded_sha256": source["sha256"],
                      "current_sha256": actual["sha256"],
                      "added_lines": [line.decode().strip() for line in lines]}
        print(f"Task source {actual['task_file']}: recorded definition differs only by added "
              f"speed_source lines {difference['added_lines']}", flush=True)
        return difference


def _class_names(contents: bytes, path: Path) -> list[str]:
    try:
        tree = ast.parse(contents, filename=str(path))
    except (SyntaxError, UnicodeError) as exc:
        raise ValueError(f"Cannot statically inspect task file {path}: {exc}") from exc
    # An ordinary declaration, including Task imported under an alias, is
    # discoverable without executing decorators or class-level scene imports.
    return [node.name for node in tree.body if isinstance(node, ast.ClassDef)]


def _task_declarations(contents: bytes, path: Path) -> list[str]:
    tree = ast.parse(contents, filename=str(path))
    bases = {"Task"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "robolab.core.task.task":
            bases.update(alias.asname or alias.name for alias in node.names if alias.name == "Task")
    result = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if any((isinstance(base, ast.Name) and base.id in bases)
               or (isinstance(base, ast.Attribute) and base.attr == "Task") for base in node.bases):
            result.append(node.name)
            bases.add(node.name)
    return result


def _python_files(folder: Path):
    for path in sorted(folder.rglob("*.py")):
        parts = path.relative_to(folder).parts
        if (path.name == "__init__.py" or any(part.startswith("_") or part in ("generated", "tmp", "not_used")
                                                for part in parts[:-1])):
            continue
        yield path


def resolve_selected_task(task: str, task_dirs=None, *, task_root=None,
                          expected_source=None) -> ResolvedTask:
    """Resolve exactly one task using manifests or static declarations.

    A manifest-backed pack is authoritative: an unlisted class is an error,
    not permission to execute every Python file. Only the selected file is
    validated/read beyond manifest metadata. Explicit files remain scoped.
    No persistent index is used, so regenerated manifests are read on launch.
    """
    started = time.perf_counter()
    if not isinstance(task, str) or not task.strip():
        raise ValueError("A nonempty task name or Python file is required")
    if task_root is None:
        from robolab.constants import TASK_DIR

        task_root = TASK_DIR
    root = Path(task_root).resolve()
    directories = normalize_task_dirs(task_dirs)
    folders = []
    for name in directories:
        folder = (root / name).resolve()
        if not folder.is_relative_to(root) or not folder.is_dir():
            raise ValueError(f"Task directory does not exist or escapes robolab/tasks: {name!r}")
        folders.append(folder)

    matches = {}
    is_path = "/" in task or "\\" in task
    is_filename = not is_path and task.endswith(".py")
    if is_path:
        requested = Path(task)
        if not requested.is_absolute() and not requested.is_file():
            requested = root / requested
        path = requested.resolve()
        if (not path.is_file() or path.suffix != ".py"
                or not any(path.is_relative_to(folder) for folder in folders)):
            raise ValueError(f"Task file must exist within --task-dirs {list(directories)}: {task}")
        matches[path] = (None, "explicit-file")
    else:
        for folder in folders:
            manifest_path = folder / "manifest.json"
            if manifest_path.exists():
                if not manifest_path.resolve().is_relative_to(folder):
                    raise ValueError(f"Task manifest escapes its directory: {manifest_path}")
                try:
                    manifest = json.loads(manifest_path.read_bytes())
                except (ValueError, UnicodeError) as exc:
                    raise ValueError(f"Invalid task manifest {manifest_path}: {exc}") from exc
                rows = manifest.get("tasks") if isinstance(manifest, dict) else None
                if not isinstance(rows, list):
                    raise ValueError(f"Task manifest must contain a tasks list: {manifest_path}")
                selected = []
                for row in rows:
                    if (not isinstance(row, dict) or not isinstance(row.get("class_name"), str)
                            or not row["class_name"] or not isinstance(row.get("task"), str) or not row["task"]):
                        raise ValueError(f"Invalid task entry in {manifest_path}")
                    if row["class_name"] == task or (is_filename and Path(row["task"]).name == task):
                        selected.append(row)
                if len(selected) > 1:
                    raise ValueError(f"Ambiguous task {task!r} in manifest {manifest_path}")
                for row in selected:
                    relative = Path(row["task"])
                    path = (folder / relative).resolve()
                    if (relative.is_absolute() or ".." in relative.parts or "\\" in row["task"]
                            or relative.suffix != ".py" or not path.is_relative_to(folder)):
                        raise ValueError(f"Task manifest entry escapes its directory: {row['task']!r}")
                    if not path.is_file():
                        raise ValueError(f"Task manifest references a missing file: {path}")
                    value = (row["class_name"], "manifest")
                    if path in matches and matches[path][0] != value[0]:
                        raise ValueError(f"Conflicting class names for task file {path}")
                    matches[path] = value
            else:
                for path in _python_files(folder):
                    if is_filename:
                        if path.name == task:
                            matches[path.resolve()] = (None, "static-file")
                    else:
                        try:
                            names = _class_names(path.read_bytes(), path)
                        except ValueError:
                            # An unrelated malformed module must not prevent a
                            # valid task from being selected, nor be executed.
                            continue
                        if task in names:
                            matches[path.resolve()] = (task, "static-class")

    if not matches:
        raise ValueError(f"Task {task!r} not found in --task-dirs {list(directories)}; "
                         "check the selected folder and regenerate its manifest if needed")
    if len(matches) != 1:
        raise ValueError(f"Ambiguous task {task!r}; matches: {', '.join(str(p) for p in matches)}")
    path, (expected_class, method) = next(iter(matches.items()))
    if not path.is_relative_to(root) or not any(path.is_relative_to(folder) for folder in folders):
        raise ValueError(f"Task file escapes the selected directories: {path}")
    contents = path.read_bytes()
    names = _class_names(contents, path)
    declarations = _task_declarations(contents, path)
    if len(declarations) > 1:
        raise ValueError(f"Multiple Task subclasses in {path}; single-task files are required")
    if expected_class is None:
        if len(declarations) != 1:
            raise ValueError(f"Cannot identify one Task subclass statically in {path}; select its class name")
        expected_class = declarations[0]
    if expected_class not in names or (declarations and declarations != [expected_class]):
        raise ValueError(f"Task manifest/class mismatch: {expected_class!r} is not the selected task in {path}")
    result = ResolvedTask(expected_class, path, root, directories, hashlib.sha256(contents).hexdigest(),
                          method, time.perf_counter() - started)
    result.verify_expected_source(expected_source)
    return result

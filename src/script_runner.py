import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve()

# Only allow safe ML and maths libraries inside executed scripts
ALLOWED_IMPORTS = {
    "sklearn",
    "pandas",
    "numpy",
    "imblearn",
    "scipy",
    "math",
    "statistics",
    "warnings",
    "collections",
    "random",
}

# Block dynamic code execution, reflection, and raw file I/O (including indirect references)
BLOCKED_BUILTINS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "__builtins__",
    "open",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
}

# Block file-writing, unsafe deserialisation, and OS command methods
BLOCKED_METHODS = {
    # Pandas / DataFrame writers
    "to_csv",
    "to_excel",
    "to_json",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "to_html",
    "to_feather",
    "to_hdf",
    "to_stata",
    "to_xml",
    "to_orc",
    "to_gbq",
    "to_clipboard",
    "to_latex",
    # Unsafe or arbitrary file readers
    "read_pickle",
    "read_sql",
    "read_sql_query",
    "read_sql_table",
    "read_html",
    "read_json",
    "read_excel",
    "read_parquet",
    "read_feather",
    "read_hdf",
    "read_table",
    "read_fwf",
    "read_clipboard",
    "read_xml",
    # NumPy / SciPy file I/O
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "tofile",
    "dump",
    "load",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "memmap",
    # OS / process methods
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "mkdir",
    "makedirs",
    "rename",
    "chmod",
    "chown",
    "kill",
    "fork",
    "spawn",
}

METRIC_PATTERN = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _\-/]{1,35}?)\s*[:=]\s*([-+]?\d*\.?\d+)\s*$"
)

RUNTIME_SENTINEL = "__LEAKCHECK_RUNTIME__:"

_RUNNER_HARNESS = r'''
import atexit
import json
import os
import runpy
import socket
import sys
import urllib.request
from pathlib import Path

_SCRIPT_PATH = sys.argv[1]
_INSPECT_SPLITS = sys.argv[2] == "1"
_TIMEOUT_SECS = int(sys.argv[3])
_ISOLATED_ROOT = Path.cwd().resolve()

# Apply a POSIX CPU cap as a secondary guard alongside wall-clock timeout
try:
    import resource as _resource

    _cpu_soft = max(2, _TIMEOUT_SECS + 2)
    _cpu_hard = _cpu_soft + 3
    _resource.setrlimit(_resource.RLIMIT_CPU, (_cpu_soft, _cpu_hard))
except Exception:
    pass


# 1. Block outbound network connections inside executed scripts
def _blocked_network(*_args, **_kwargs):
    raise PermissionError("Blocked by LeakCheck runner: outbound network access is disabled.")


socket.create_connection = _blocked_network
socket.socket.connect = _blocked_network
socket.socket.connect_ex = _blocked_network
urllib.request.urlopen = _blocked_network


# 2. Restrict pandas.read_csv to staged .csv files inside the isolated working directory
try:
    import pandas as _pd

    _orig_read_csv = _pd.read_csv

    def _validate_csv_arg(path_arg):
        if not isinstance(path_arg, (str, os.PathLike)):
            return
        raw = os.fspath(path_arg)
        if "://" in raw:
            raise PermissionError(
                f"Blocked by LeakCheck runner: URL read_csv('{raw}') is not permitted."
            )
        p = Path(raw)
        if p.is_absolute():
            raise PermissionError(
                f"Blocked by LeakCheck runner: absolute path '{raw}' is not permitted."
            )
        resolved = (_ISOLATED_ROOT / p).resolve()
        if not resolved.is_relative_to(_ISOLATED_ROOT):
            raise PermissionError(
                f"Blocked by LeakCheck runner: path '{raw}' escapes isolated directory."
            )
        if resolved.suffix.lower() != ".csv":
            raise PermissionError(
                f"Blocked by LeakCheck runner: only .csv files may be read ('{raw}')."
            )

    def _safe_read_csv(*args, **kwargs):
        if args:
            _validate_csv_arg(args[0])
        elif "filepath_or_buffer" in kwargs:
            _validate_csv_arg(kwargs["filepath_or_buffer"])
        return _orig_read_csv(*args, **kwargs)

    _pd.read_csv = _safe_read_csv
except Exception:
    pass


# 3. Optional runtime split inspection for fix verification
if _INSPECT_SPLITS:
    _LEAKCHECK_STATS = {
        "split_calls": 0,
        "max_train_test_overlap": 0,
        "feature_columns": [],
        "unknown_feature_columns": False,
    }

    def _to_frame(arr):
        import pandas as pd

        if isinstance(arr, pd.DataFrame):
            return arr.reset_index(drop=True).copy()
        if isinstance(arr, pd.Series):
            return arr.reset_index(drop=True).to_frame()
        if hasattr(arr, "toarray"):
            arr = arr.toarray()
        return pd.DataFrame(arr).reset_index(drop=True)

    def _count_overlap(res):
        import pandas as pd

        if not isinstance(res, (list, tuple)) or len(res) < 2:
            return 0
        tr_df = _to_frame(res[0])
        te_df = _to_frame(res[1])
        tr_df.columns = [f"c{i}" for i in range(tr_df.shape[1])]
        te_df.columns = [f"c{i}" for i in range(te_df.shape[1])]
        if len(res) >= 4:
            tr_df["__y__"] = pd.Series(res[2]).reset_index(drop=True)
            te_df["__y__"] = pd.Series(res[3]).reset_index(drop=True)
        tr_hashes = set(pd.util.hash_pandas_object(tr_df, index=False).tolist())
        te_hashes = pd.util.hash_pandas_object(te_df, index=False).tolist()
        return sum(1 for h in te_hashes if h in tr_hashes)

    try:
        import pandas as _pd
        import sklearn.model_selection as _ms

        _orig_tts = _ms.train_test_split

        def _wrapped_tts(*arrays, **kwargs):
            res = _orig_tts(*arrays, **kwargs)
            _LEAKCHECK_STATS["split_calls"] += 1
            try:
                if isinstance(res, (list, tuple)) and len(res) >= 2:
                    if isinstance(res[0], _pd.DataFrame):
                        for col in res[0].columns:
                            col_str = str(col)
                            if col_str not in _LEAKCHECK_STATS["feature_columns"]:
                                _LEAKCHECK_STATS["feature_columns"].append(col_str)
                    else:
                        _LEAKCHECK_STATS["unknown_feature_columns"] = True
                    overlap = _count_overlap(res)
                    if overlap > _LEAKCHECK_STATS["max_train_test_overlap"]:
                        _LEAKCHECK_STATS["max_train_test_overlap"] = overlap
            except Exception:
                pass
            return res

        _ms.train_test_split = _wrapped_tts
    except Exception:
        pass

    def _emit_stats():
        sys.stderr.write("\n__LEAKCHECK_RUNTIME__:" + json.dumps(_LEAKCHECK_STATS) + "\n")

    atexit.register(_emit_stats)


sys.argv = [_SCRIPT_PATH]
runpy.run_path(_SCRIPT_PATH, run_name="__main__")
'''


def _extract_read_csv_literals(tree: ast.AST) -> list[tuple[int, str]]:
    """Extract string literal paths passed to read_csv() calls."""
    paths: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        call_name = ""
        if isinstance(node.func, ast.Name):
            call_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            call_name = node.func.attr
        if call_name != "read_csv":
            continue

        if (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            paths.append((node.lineno, node.args[0].value))
        else:
            for kw in node.keywords:
                if (
                    kw.arg == "filepath_or_buffer"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    paths.append((node.lineno, kw.value.value))
    return paths


def check_code_safety(source: str) -> list[str]:
    """Inspect Python source with AST and return any safety violations."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"SyntaxError on line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    violations.append(
                        f"Line {node.lineno}: blocked import '{alias.name}'."
                    )

        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if node.level > 0 or root_pkg not in ALLOWED_IMPORTS:
                violations.append(
                    f"Line {node.lineno}: blocked import from '{node.module}'."
                )

        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_BUILTINS:
                violations.append(
                    f"Line {node.lineno}: blocked built-in reference '{node.id}'."
                )
            elif (
                node.id.startswith("__")
                and node.id.endswith("__")
                and node.id != "__name__"
            ):
                violations.append(
                    f"Line {node.lineno}: blocked dunder name '{node.id}'."
                )

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                violations.append(
                    f"Line {node.lineno}: blocked private/dunder attribute '.{node.attr}'."
                )
            elif node.attr in BLOCKED_METHODS:
                violations.append(
                    f"Line {node.lineno}: blocked method/attribute '.{node.attr}'."
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_BUILTINS:
                violations.append(
                    f"Line {node.lineno}: blocked built-in call '{node.func.id}()'."
                )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in BLOCKED_METHODS
            ):
                violations.append(
                    f"Line {node.lineno}: blocked method call '.{node.func.attr}()'."
                )

    # Validate any literal paths passed to read_csv()
    for lineno, csv_literal in _extract_read_csv_literals(tree):
        p = Path(csv_literal)
        if "://" in csv_literal:
            violations.append(
                f"Line {lineno}: blocked URL in read_csv('{csv_literal}')."
            )
        elif p.is_absolute():
            violations.append(
                f"Line {lineno}: blocked absolute path in read_csv('{csv_literal}')."
            )
        elif ".." in p.parts:
            violations.append(
                f"Line {lineno}: blocked parent traversal in read_csv('{csv_literal}')."
            )
        elif p.suffix.lower() != ".csv":
            violations.append(
                f"Line {lineno}: blocked non-CSV file in read_csv('{csv_literal}')."
            )

    return violations


def _stage_csv_files(source: str, workdir: Path, base_dir: Path | None = None) -> None:
    """Copy only validated project .csv files referenced by read_csv() into workdir."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return

    workdir_resolved = workdir.resolve()
    project_root = PROJECT_ROOT.resolve()

    for _lineno, csv_literal in _extract_read_csv_literals(tree):
        rel = Path(csv_literal)
        if "://" in csv_literal or rel.is_absolute() or ".." in rel.parts:
            continue
        if rel.suffix.lower() != ".csv":
            continue

        candidates: list[Path] = []
        if base_dir is not None:
            candidates.append((base_dir / rel).resolve())
        candidates.append((project_root / rel).resolve())

        src_csv: Path | None = None
        for cand in candidates:
            if (
                cand.is_relative_to(project_root)
                and cand.suffix.lower() == ".csv"
                and cand.is_file()
            ):
                src_csv = cand
                break

        if src_csv is None:
            continue

        dst_csv = (workdir_resolved / rel).resolve()
        if not dst_csv.is_relative_to(workdir_resolved):
            continue
        dst_csv.parent.mkdir(parents=True, exist_ok=True)
        if not dst_csv.exists():
            shutil.copy2(src_csv, dst_csv)


def parse_metrics(stdout: str) -> dict[str, float]:
    """Extract printed metric lines like 'Test Accuracy: 0.8500' into a dict."""
    metrics: dict[str, float] = {}
    for line in stdout.splitlines():
        match = METRIC_PATTERN.match(line)
        if match:
            label, value = match.group(1).strip(), match.group(2)
            try:
                metrics[label] = float(value)
            except ValueError:
                continue
    return metrics


def build_safe_env() -> dict[str, str]:
    """Pass only minimal system vars to the child process (strips API keys, caps BLAS threads)."""
    safe_keys = ("PATH", "HOME", "LANG", "LC_ALL", "VIRTUAL_ENV", "TMPDIR")
    env = {key: os.environ[key] for key in safe_keys if key in os.environ}
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    return env


def _extract_runtime_inspection(raw_stderr: str) -> tuple[str, dict | None]:
    """Parse and strip the internal runtime inspection payload from stderr."""
    inspection: dict | None = None
    kept_lines: list[str] = []
    for line in raw_stderr.splitlines():
        if line.startswith(RUNTIME_SENTINEL):
            payload = line[len(RUNTIME_SENTINEL) :].strip()
            try:
                inspection = json.loads(payload)
            except json.JSONDecodeError:
                inspection = None
        else:
            kept_lines.append(line)
    return "\n".join(kept_lines), inspection


def _execute_in_isolated_dir(
    source: str,
    script_filename: str,
    timeout: int,
    inspect_splits: bool = False,
    base_dir: Path | None = None,
) -> dict:
    """Run verified Python source inside a disposable temp working directory."""
    with tempfile.TemporaryDirectory(prefix="leakcheck_") as tmpdir:
        workdir = Path(tmpdir)
        _stage_csv_files(source, workdir, base_dir=base_dir)

        temp_script = workdir / script_filename
        temp_script.write_text(source, encoding="utf-8")

        harness_path = workdir / "_leakcheck_runner.py"
        harness_path.write_text(_RUNNER_HARNESS, encoding="utf-8")

        cmd = [
            sys.executable,
            str(harness_path),
            str(temp_script),
            "1" if inspect_splits else "0",
            str(timeout),
        ]

        start = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=build_safe_env(),
            start_new_session=True,
        )
        try:
            raw_stdout, raw_stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            return {
                "ok": False,
                "blocked_by_safety": False,
                "timed_out": True,
                "isolated_cwd": True,
                "runtime_seconds": round(time.perf_counter() - start, 2),
                "error": f"Execution stopped: script exceeded {timeout}s timeout.",
            }

    runtime = round(time.perf_counter() - start, 2)
    clean_stderr, runtime_inspection = _extract_runtime_inspection(raw_stderr)
    stdout = raw_stdout[:2000].strip()
    stderr = clean_stderr[:2000].strip()

    result = {
        "ok": proc.returncode == 0,
        "blocked_by_safety": False,
        "timed_out": False,
        "isolated_cwd": True,
        "return_code": proc.returncode,
        "runtime_seconds": runtime,
        "parsed_metrics": parse_metrics(stdout),
        "stdout": stdout,
        "stderr": stderr,
    }
    if runtime_inspection is not None:
        result["runtime_inspection"] = runtime_inspection
    return result


def run_existing_script(file_path: str, timeout: int = 15) -> dict:
    """Safely execute an existing .py script inside an isolated temporary directory."""
    raw = Path(file_path)
    resolved = raw.resolve() if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        return {"ok": False, "error": "Access blocked: file is outside project folder."}
    if resolved.suffix != ".py":
        return {"ok": False, "error": "Access blocked: only .py files can be executed."}
    if not resolved.is_file():
        return {"ok": False, "error": f"File not found: {file_path}"}

    source = resolved.read_text(encoding="utf-8")
    violations = check_code_safety(source)
    if violations:
        return {
            "ok": False,
            "blocked_by_safety": True,
            "violations": violations,
        }

    return _execute_in_isolated_dir(
        source=source,
        script_filename=resolved.name,
        timeout=timeout,
        inspect_splits=False,
        base_dir=resolved.parent,
    )


def run_candidate_code(
    code: str,
    timeout: int = 15,
    inspect_splits: bool = False,
    base_dir: Path | None = None,
) -> dict:
    """Safely run proposed fixed Python code in a disposable isolated temp folder."""
    violations = check_code_safety(code)
    if violations:
        return {
            "ok": False,
            "blocked_by_safety": True,
            "violations": violations,
        }

    return _execute_in_isolated_dir(
        source=code,
        script_filename="candidate_fix.py",
        timeout=timeout,
        inspect_splits=inspect_splits,
        base_dir=base_dir,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/script_runner.py <script.py | --self-test>")
        sys.exit(1)

    if sys.argv[1] == "--self-test":
        tests = {
            "1_safe_ml_script": run_existing_script("examples/leaky_fraud_model.py"),
            "2_blocked_os_import": run_candidate_code("import os\nos.system('echo hi')"),
            "3_blocked_file_write": run_existing_script("examples/create_fraud_data.py"),
            "4_timeout_guard": run_candidate_code("while True:\n    pass", timeout=2),
        }
        print(json.dumps(tests, indent=2))
    else:
        print(json.dumps(run_existing_script(sys.argv[1]), indent=2))
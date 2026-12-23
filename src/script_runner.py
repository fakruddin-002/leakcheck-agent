import ast
import json
import os
import re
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

# Block dynamic code execution and raw file I/O
BLOCKED_BUILTINS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
}

# Block file-writing and OS command methods
BLOCKED_METHODS = {
    "to_csv",
    "to_excel",
    "to_json",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
}

METRIC_PATTERN = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _\-/]{1,35}?)\s*[:=]\s*([-+]?\d*\.?\d+)\s*$"
)

RUNTIME_SENTINEL = "__LEAKCHECK_RUNTIME__:"

_SPLIT_INSPECTOR_HARNESS = r'''
import atexit
import json
import runpy
import sys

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

runpy.run_path(sys.argv[1], run_name="__main__")
'''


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

    return violations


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
    """Pass only minimal system vars to the child process (strips API keys)."""
    safe_keys = ("PATH", "HOME", "LANG", "LC_ALL", "VIRTUAL_ENV", "TMPDIR")
    return {key: os.environ[key] for key in safe_keys if key in os.environ}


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


def _execute_file(
    script_path: Path,
    timeout: int,
    harness_path: Path | None = None,
) -> dict:
    """Run a verified Python file using the active .venv interpreter."""
    cmd = (
        [sys.executable, str(harness_path), str(script_path)]
        if harness_path is not None
        else [sys.executable, str(script_path)]
    )
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=build_safe_env(),
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "blocked_by_safety": False,
            "timed_out": True,
            "runtime_seconds": round(time.perf_counter() - start, 2),
            "error": f"Execution stopped: script exceeded {timeout}s timeout.",
        }

    runtime = round(time.perf_counter() - start, 2)
    clean_stderr, runtime_inspection = _extract_runtime_inspection(proc.stderr)
    stdout = proc.stdout[:2000].strip()
    stderr = clean_stderr[:2000].strip()

    result = {
        "ok": proc.returncode == 0,
        "blocked_by_safety": False,
        "timed_out": False,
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
    """Safely execute an existing .py script inside the project folder."""
    resolved = Path(file_path).resolve()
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

    return _execute_file(resolved, timeout=timeout)


def run_candidate_code(
    code: str, timeout: int = 15, inspect_splits: bool = False
) -> dict:
    """Safely run proposed fixed Python code in a disposable temp folder."""
    violations = check_code_safety(code)
    if violations:
        return {
            "ok": False,
            "blocked_by_safety": True,
            "violations": violations,
        }

    with tempfile.TemporaryDirectory(prefix="leakcheck_") as tmpdir:
        temp_script = Path(tmpdir) / "candidate_fix.py"
        temp_script.write_text(code, encoding="utf-8")
        harness_path = None
        if inspect_splits:
            harness_path = Path(tmpdir) / "_leakcheck_harness.py"
            harness_path.write_text(_SPLIT_INSPECTOR_HARNESS, encoding="utf-8")
        return _execute_file(temp_script, timeout=timeout, harness_path=harness_path)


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
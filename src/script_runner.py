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


def _execute_file(script_path: Path, timeout: int) -> dict:
    """Run a verified Python file using the active .venv interpreter."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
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
    stdout = proc.stdout[:2000].strip()
    stderr = proc.stderr[:2000].strip()

    return {
        "ok": proc.returncode == 0,
        "blocked_by_safety": False,
        "timed_out": False,
        "return_code": proc.returncode,
        "runtime_seconds": runtime,
        "parsed_metrics": parse_metrics(stdout),
        "stdout": stdout,
        "stderr": stderr,
    }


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


def run_candidate_code(code: str, timeout: int = 15) -> dict:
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
        return _execute_file(temp_script, timeout=timeout)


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
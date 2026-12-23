import ast
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from ast_scanner import scan_script
from data_scanner import scan_csv
from script_runner import run_candidate_code, run_existing_script

load_dotenv()

PROJECT_ROOT = Path.cwd().resolve()
MAX_TOOL_ROUNDS = 8
API_TIMEOUT_SECONDS = 45.0

CanonicalIssueType = Literal[
    "preprocessing_before_split",
    "smote_before_split",
    "fit_on_test_data",
    "duplicate_rows_in_dataset",
    "imbalanced_target",
    "suspected_target_leakage_column",
]

VerdictType = Literal[
    "Confirmed Leakage",
    "Evaluation Warning",
    "Suspected",
    "Clean",
    "Cannot Verify",
]


# --- 1. Strict output blueprints (Pydantic) ---
class MetricItem(BaseModel):
    name: str = Field(description="Metric name exactly as printed, e.g. Test Accuracy")
    value: float = Field(description="Numeric metric value")


class Finding(BaseModel):
    issue_type: CanonicalIssueType = Field(
        description="Exact canonical issue_type from tool output"
    )
    confidence: Literal["Confirmed", "Suspected"] = Field(
        description="Confirmed for code/duplicate/imbalance issues; Suspected for correlated columns"
    )
    location: str = Field(description="Line number (e.g. 'Line 13') or CSV column name")
    evidence: str = Field(description="Exact evidence from tool output")
    fix_suggestion: str = Field(description="Concrete fix using scikit-learn or pandas")


class AgentSummary(BaseModel):
    """Compact schema returned by Gemini (avoids re-escaping large code blocks in JSON)."""

    verdict: VerdictType
    summary: str = Field(description="3-4 plain-English sentences summarizing findings and score change")
    findings: list[Finding]


class AuditReport(BaseModel):
    """Full final report combining Gemini's analysis with deterministic verdicts and tool metrics."""

    file: str
    verdict: VerdictType
    summary: str
    findings: list[Finding]
    before_metrics: list[MetricItem]
    after_metrics: list[MetricItem]
    fix_verified: bool
    fixed_code: str
    tools_used: list[str]


# --- 2. Safe path validation helpers ---
def resolve_safe_path(file_path: str, allowed_suffix: str) -> Path:
    """Allow reading only specific file types inside the current project folder."""
    resolved = Path(file_path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("Access blocked: file is outside the project folder.")
    if resolved.suffix != allowed_suffix:
        raise ValueError(f"Access blocked: only {allowed_suffix} files are allowed.")
    if not resolved.is_file():
        raise ValueError(f"File not found: {file_path}")
    return resolved


# --- 3. Local Python tools exposed to Gemini ---
def tool_scan_script_ast(file_path: str) -> dict:
    try:
        safe_path = resolve_safe_path(file_path, ".py")
        return scan_script(str(safe_path))
    except SyntaxError as exc:
        return {"error": f"Python syntax error on line {exc.lineno}: {exc.msg}"}
    except Exception as exc:
        return {"error": str(exc)}


def tool_read_script(file_path: str) -> dict:
    try:
        safe_path = resolve_safe_path(file_path, ".py")
        lines = safe_path.read_text(encoding="utf-8").splitlines()
        numbered = [f"{idx}: {line}" for idx, line in enumerate(lines[:250], start=1)]
        return {
            "file": file_path,
            "total_lines": len(lines),
            "truncated": len(lines) > 250,
            "numbered_code": "\n".join(numbered),
        }
    except Exception as exc:
        return {"error": str(exc)}


def tool_scan_csv_data(csv_path: str, target_col: str = "") -> dict:
    try:
        safe_path = resolve_safe_path(csv_path, ".csv")
        return scan_csv(str(safe_path), target_col or None)
    except Exception as exc:
        return {"error": str(exc)}


def tool_run_original_script(file_path: str) -> dict:
    return run_existing_script(file_path, timeout=15)


IMBALANCE_APPROPRIATE_METRICS = {
    "f1_score",
    "roc_auc_score",
    "average_precision_score",
    "balanced_accuracy_score",
    "precision_score",
    "recall_score",
    "classification_report",
}

IMBALANCE_METRIC_KEYWORDS = (
    "f1",
    "roc",
    "auc",
    "precision",
    "recall",
    "balanced",
    "pr_",
    "pr-",
)


def _normalize_code_ast(source: str) -> str:
    """Normalize Python code via AST dump so comment-only edits do not count as fixes."""
    try:
        return ast.dump(ast.parse(source), include_attributes=False)
    except SyntaxError:
        return source.strip()


def _column_explicitly_dropped(source: str, col_name: str) -> bool:
    """Fallback AST check when split features are converted to a NumPy array."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "drop"
        ):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and sub.value == col_name:
                    return True
    return False


def tool_verify_fixed_code(
    fixed_code: str,
    original_code: str | None = None,
    original_ast_result: dict | None = None,
    original_csv_results: list[dict] | None = None,
) -> dict:
    """Run proposed fixed code and verify execution, metrics, and resolution of findings."""
    if not isinstance(fixed_code, str) or not fixed_code.strip():
        return {
            "execution": None,
            "ast_recheck": None,
            "verification_failures": ["Fixed code is empty or not a string."],
            "fix_verified": False,
        }

    exec_result = run_candidate_code(fixed_code, timeout=15, inspect_splits=True)
    if not exec_result.get("ok"):
        return {
            "execution": exec_result,
            "ast_recheck": None,
            "verification_failures": [
                "Fixed script failed to execute cleanly (non-zero exit, timeout, or safety block)."
            ],
            "fix_verified": False,
        }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", encoding="utf-8", delete=True
    ) as tmp:
        tmp.write(fixed_code)
        tmp.flush()
        ast_recheck = scan_script(tmp.name)

    failures: list[str] = []
    parsed_metrics = exec_result.get("parsed_metrics") or {}
    runtime_info = exec_result.get("runtime_inspection") or {}

    if not parsed_metrics:
        failures.append("Fixed script did not print any parseable numeric evaluation metrics.")

    if ast_recheck.get("train_test_split_line") is None or runtime_info.get("split_calls", 0) < 1:
        failures.append("Fixed script did not execute a train_test_split() evaluation pipeline.")

    if ast_recheck.get("leakage_found"):
        failures.append("Fixed script still has AST-detected code leakage.")

    # Collect original findings from both AST and CSV scanners
    orig_findings: list[dict] = []
    if original_ast_result and not original_ast_result.get("error"):
        orig_findings.extend(original_ast_result.get("findings", []))
        orig_csvs = set(original_ast_result.get("csv_files_referenced", []))
        fixed_csvs = set(ast_recheck.get("csv_files_referenced", []))
        missing_csvs = orig_csvs - fixed_csvs
        if missing_csvs:
            failures.append(
                f"Fixed script dropped original dataset reference(s): {sorted(missing_csvs)}."
            )

    for csv_res in original_csv_results or []:
        if not csv_res.get("error"):
            orig_findings.extend(csv_res.get("findings", []))

    if original_code is not None and orig_findings:
        if _normalize_code_ast(fixed_code) == _normalize_code_ast(original_code):
            failures.append("Fixed script is functionally identical to the original buggy script.")

    # Verify each original CSV/domain finding is actually resolved
    issue_types = {f.get("issue_type") for f in orig_findings}

    if "duplicate_rows_in_dataset" in issue_types:
        overlap = runtime_info.get("max_train_test_overlap", 0)
        if overlap > 0:
            failures.append(
                f"Duplicate rows still leak across train and test splits ({overlap} overlapping test rows). "
                "Assign df = df.drop_duplicates() before train_test_split()."
            )

    for finding in orig_findings:
        if finding.get("issue_type") == "suspected_target_leakage_column":
            col = finding.get("column") or finding.get("location")
            if not col:
                continue
            feature_cols = runtime_info.get("feature_columns") or []
            if (
                not runtime_info.get("unknown_feature_columns")
                and runtime_info.get("split_calls", 0) > 0
            ):
                if col in feature_cols:
                    failures.append(
                        f"Suspected leakage column '{col}' is still present in the feature matrix passed to train_test_split()."
                    )
            elif not _column_explicitly_dropped(fixed_code, col):
                failures.append(
                    f"Could not verify removal of suspected leakage column '{col}' from features."
                )

    if "imbalanced_target" in issue_types:
        used_metrics = set(ast_recheck.get("metrics_used", []))
        has_imbalance_fn = bool(used_metrics & IMBALANCE_APPROPRIATE_METRICS)
        printed_names = [name.lower() for name in parsed_metrics]
        has_imbalance_print = "classification_report" in used_metrics or any(
            any(kw in name for kw in IMBALANCE_METRIC_KEYWORDS)
            for name in printed_names
        )
        if not (has_imbalance_fn and has_imbalance_print):
            failures.append(
                "Imbalanced target requires computing and printing an imbalance-appropriate metric "
                "(e.g., F1 Score, ROC AUC, Precision, Recall, or Balanced Accuracy)."
            )

    return {
        "execution": exec_result,
        "ast_recheck": ast_recheck,
        "verification_failures": failures,
        "fix_verified": len(failures) == 0,
    }


TOOL_REGISTRY = {
    "scan_script_ast": tool_scan_script_ast,
    "read_script": tool_read_script,
    "scan_csv_data": tool_scan_csv_data,
    "run_original_script": tool_run_original_script,
    "verify_fixed_code": tool_verify_fixed_code,
}

TOOL_DECLARATIONS = [
    {
        "type": "function",
        "name": "scan_script_ast",
        "description": (
            "Scan a Python scikit-learn script using AST to detect pre-split leakage, "
            "SMOTE before split, fitting on test data, metrics used, and referenced CSV files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the .py script inside the project.",
                }
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "read_script",
        "description": "Read a Python script with line numbers to inspect logic and write accurate fixes.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the .py script inside the project.",
                }
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "scan_csv_data",
        "description": (
            "Scan a referenced CSV dataset for duplicate rows, class imbalance, and "
            "suspected target-leaking columns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Relative path to the .csv file inside the project.",
                },
                "target_col": {
                    "type": "string",
                    "description": "Optional target column name if known from the script.",
                },
            },
            "required": ["csv_path"],
        },
    },
    {
        "type": "function",
        "name": "run_original_script",
        "description": "Safely run the original ML script in a sandboxed process to capture before metrics.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the .py script inside the project.",
                }
            },
            "required": ["file_path"],
        },
    },
    {
        "type": "function",
        "name": "verify_fixed_code",
        "description": (
            "Safely run a complete fixed Python script in a temp folder and re-check it "
            "with the AST scanner to capture honest after metrics."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fixed_code": {
                    "type": "string",
                    "description": "Complete, runnable Python ML script with all leakage fixes applied.",
                }
            },
            "required": ["fixed_code"],
        },
    },
]

SYSTEM_INSTRUCTION = """You are LeakCheck, an evidence-first ML Data Leakage Auditor.
Follow this workflow (call independent tools together in the same turn whenever possible):
1. Call scan_script_ast and read_script together on the target file.
2. If either returns an error OR scan_script_ast shows train_test_split_line=null and csv_files_referenced=[], stop immediately and set verdict='Cannot Verify' with findings=[].
3. Next, call run_original_script (and scan_csv_data in the same turn if csv_files_referenced is non-empty).
4. If ANY confirmed or suspected issue is returned by scan_script_ast or scan_csv_data:
  - Write a complete fixed version of the script that:
     a) Removes exact duplicate rows (df = df.drop_duplicates()) before splitting if duplicates were found.
     b) Drops suspected target-leaking columns ONLY as an experimental check (and clearly note in summary that human review is required).
     c) Splits with train_test_split(..., stratify=y) BEFORE any preprocessing or resampling.
     d) Wraps scalers/imputers inside sklearn.pipeline.Pipeline. For SMOTE/resamplers, either call fit_resample(X_train, y_train) AFTER train_test_split or use imblearn.pipeline.Pipeline (never put SMOTE inside sklearn.pipeline.Pipeline).
     e) Prints clear 'Metric Name: 0.1234' lines — including F1 Score and ROC AUC if the target is imbalanced.
  - Call verify_fixed_code with your fixed script. If it returns an error, AST leakage, or verification_failures, revise and retry once.
5. Strict schema & truth rules:
  - Report ONLY issues explicitly returned by scan_script_ast and scan_csv_data, using their exact issue_type names. Never invent extra issue types.
  - Treat imbalanced_target as an evaluation warning (not data leakage), and only flag it when accuracy_score is the sole metric used.
  - Do not report duplicate_rows_in_dataset if scan_script_ast shows deduplicated_before_split=true.
  - Set confidence='Suspected' for suspected_target_leakage_column and 'Confirmed' for all other issue types.
  - Never invent metric numbers or line numbers; copy them strictly from tool outputs."""


def build_client() -> genai.Client:
    """Create a Gemini client with strict timeouts so requests never hang silently."""
    return genai.Client(
        http_options=types.HttpOptions(
            timeout=int(API_TIMEOUT_SECONDS * 1000),
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=2.0,
                max_delay=10.0,
            ),
        )
    )


def derive_verdict(ast_result: dict | None, csv_results: list[dict]) -> VerdictType:
    """Deterministically derive the final verdict from tool outputs (no LLM guesswork)."""
    if not ast_result or "error" in ast_result:
        return "Cannot Verify"
    if ast_result.get("train_test_split_line") is None and not ast_result.get("csv_files_referenced"):
        return "Cannot Verify"
    if any("error" in res for res in csv_results):
        return "Cannot Verify"

    dedup_done = bool(ast_result.get("deduplicated_before_split", False))
    metrics_used = set(ast_result.get("metrics_used") or [])
    accuracy_is_sole_metric = metrics_used == {"accuracy_score"}

    has_confirmed_leakage = bool(ast_result.get("findings"))
    has_suspected_leakage = False
    has_eval_warning = False

    for res in csv_results:
        for finding in res.get("findings", []):
            issue_type = finding.get("issue_type")
            confidence = finding.get("confidence")

            if issue_type == "duplicate_rows_in_dataset":
                if not dedup_done:
                    has_confirmed_leakage = True
            elif issue_type == "imbalanced_target":
                if accuracy_is_sole_metric:
                    has_eval_warning = True
            elif confidence == "Confirmed":
                has_confirmed_leakage = True
            elif confidence == "Suspected":
                has_suspected_leakage = True

    if has_confirmed_leakage:
        return "Confirmed Leakage"
    if has_suspected_leakage:
        return "Suspected"
    if has_eval_warning:
        return "Evaluation Warning"
    return "Clean"


def summarize_tool_output(name: str, output: dict) -> str:
    """Return a concise one-line status summary for terminal logging."""
    if "error" in output:
        return f"error={output['error']}"
    if name == "scan_script_ast":
        return f"leakage_found={output.get('leakage_found')}, findings={len(output.get('findings', []))}"
    if name == "read_script":
        return f"lines={output.get('total_lines')}"
    if name == "scan_csv_data":
        return f"rows={output.get('rows')}, findings={len(output.get('findings', []))}"
    if name == "run_original_script":
        return f"ok={output.get('ok')}, metrics={output.get('parsed_metrics')}"
    if name == "verify_fixed_code":
        metrics = (output.get("execution") or {}).get("parsed_metrics")
        failures = output.get("verification_failures") or []
        return f"fix_verified={output.get('fix_verified')}, metrics={metrics}, failures={len(failures)}"
    return "done"


# --- 4. Agent loop (Think -> Act -> Observe -> Verify) ---
def audit_file(file_path: str) -> AuditReport:
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY is missing! Check your .env file.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    client = build_client()

    used_tools: list[str] = []
    ast_result: dict | None = None
    csv_results: list[dict] = []
    scanned_csvs: set[str] = set()
    before_metrics: dict[str, float] = {}
    after_metrics: dict[str, float] = {}
    fix_verified = False
    fixed_code = ""
    try:
        original_code: str | None = resolve_safe_path(file_path, ".py").read_text(encoding="utf-8")
    except Exception:
        original_code = None

    print(f"[Start] Auditing '{file_path}' with {model_name}...", flush=True)
    t0 = time.perf_counter()

    interaction = client.interactions.create(
        model=model_name,
        system_instruction=SYSTEM_INSTRUCTION,
        input=f"Perform a full leakage audit (and verify a fix if bugs exist) on: {file_path}",
        tools=TOOL_DECLARATIONS,
        timeout=API_TIMEOUT_SECONDS,
    )

    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        tool_calls = [s for s in interaction.steps if s.type == "function_call"]
        if not tool_calls:
            break

        function_results = []
        for step in tool_calls:
            args = step.arguments or {}
            log_args = {
                k: (f"<{len(v)} chars of code>" if k == "fixed_code" else v)
                for k, v in args.items()
            }
            print(f"[Round {round_num}] Tool -> {step.name}({log_args})", flush=True)

            tool_fn = TOOL_REGISTRY.get(step.name)
            if tool_fn is None:
                output = {"error": f"Unknown tool: {step.name}"}
            elif step.name == "verify_fixed_code":
                # Ensure any referenced CSVs are scanned before verifying a fix
                if ast_result and not ast_result.get("error"):
                    for csv_ref in ast_result.get("csv_files_referenced", []):
                        if csv_ref not in scanned_csvs:
                            csv_results.append(tool_scan_csv_data(csv_ref))
                            scanned_csvs.add(csv_ref)
                            if "scan_csv_data" not in used_tools:
                                used_tools.append("scan_csv_data")
                output = tool_verify_fixed_code(
                    fixed_code=args.get("fixed_code", ""),
                    original_code=original_code,
                    original_ast_result=ast_result,
                    original_csv_results=csv_results,
                )
                if step.name not in used_tools:
                    used_tools.append(step.name)
            else:
                output = tool_fn(**args)
                if step.name not in used_tools:
                    used_tools.append(step.name)

            print(f"          Result -> {summarize_tool_output(step.name, output)}", flush=True)

            # Capture exact tool-verified facts directly in Python
            if step.name == "scan_script_ast":
                ast_result = output
            elif step.name == "scan_csv_data":
                csv_results.append(output)
                if "csv_path" in args:
                    scanned_csvs.add(args["csv_path"])
            elif step.name == "run_original_script" and output.get("ok"):
                before_metrics = output.get("parsed_metrics", {})
            elif step.name == "verify_fixed_code" and output.get("fix_verified"):
                fix_verified = True
                fixed_code = args.get("fixed_code", "")
                after_metrics = (output.get("execution") or {}).get("parsed_metrics", {})

            function_results.append(
                {
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": json.dumps(output),
                }
            )

        time.sleep(1.5)
        print(f"[Round {round_num}] Waiting for Gemini...", flush=True)
        interaction = client.interactions.create(
            model=model_name,
            system_instruction=SYSTEM_INSTRUCTION,
            previous_interaction_id=interaction.id,
            tools=TOOL_DECLARATIONS,
            input=function_results,
            timeout=API_TIMEOUT_SECONDS,
        )

    # Safety net: if AST found referenced CSVs that weren't scanned yet, scan them now
    if ast_result and not ast_result.get("error"):
        for csv_ref in ast_result.get("csv_files_referenced", []):
            if csv_ref not in scanned_csvs:
                csv_results.append(tool_scan_csv_data(csv_ref))
                if "scan_csv_data" not in used_tools:
                    used_tools.append("scan_csv_data")

    locked_verdict = derive_verdict(ast_result, csv_results)

    time.sleep(1.5)
    print("[Final] Formatting compact AgentSummary JSON...", flush=True)
    final_interaction = client.interactions.create(
        model=model_name,
        system_instruction=SYSTEM_INSTRUCTION,
        previous_interaction_id=interaction.id,
        input=(
            "Return the final AgentSummary JSON grounded strictly in the tool outputs above. "
            f"Use verdict='{locked_verdict}' and include only tool-reported issue types."
        ),
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": AgentSummary.model_json_schema(),
        },
        timeout=API_TIMEOUT_SECONDS,
    )

    agent_summary = AgentSummary.model_validate_json(final_interaction.output_text)

    findings = agent_summary.findings
    if locked_verdict in ("Clean", "Cannot Verify"):
        findings = []
        fix_verified = False
        fixed_code = ""
        after_metrics = {}

    report = AuditReport(
        file=file_path,
        verdict=locked_verdict,
        summary=agent_summary.summary,
        findings=findings,
        before_metrics=[MetricItem(name=k, value=v) for k, v in before_metrics.items()],
        after_metrics=[MetricItem(name=k, value=v) for k, v in after_metrics.items()],
        fix_verified=fix_verified,
        fixed_code=fixed_code,
        tools_used=used_tools,
    )

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[Done] Audit completed in {elapsed}s.", flush=True)
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/agent.py <path_to_script.py>")
        sys.exit(1)

    report = audit_file(sys.argv[1])
    print("\n--- Final Audit Report ---")
    print(report.model_dump_json(indent=2))
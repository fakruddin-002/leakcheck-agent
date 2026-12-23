import json
import os
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

from ast_scanner import scan_script

load_dotenv()

PROJECT_ROOT = Path.cwd().resolve()
MAX_TOOL_ROUNDS = 4


# --- 1. Strict output blueprint (Pydantic) ---
class Finding(BaseModel):
    issue_type: str = Field(description="Short snake_case name of the leakage bug")
    line: int = Field(description="Line number where the bug occurs")
    evidence: str = Field(description="Exact evidence from tool output")
    fix_suggestion: str = Field(description="Concrete fix using scikit-learn")


class AuditReport(BaseModel):
    file: str
    verdict: Literal["Confirmed Leakage", "Clean", "Suspected", "Cannot Verify"]
    summary: str = Field(description="2-3 plain-English sentences explaining the audit")
    findings: list[Finding]
    tools_used: list[str]


# --- 2. Safe local Python tools ---
def resolve_safe_py_path(file_path: str) -> Path:
    """Allow reading only .py files inside the current project folder."""
    resolved = Path(file_path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("Access blocked: file is outside the project folder.")
    if resolved.suffix != ".py":
        raise ValueError("Access blocked: only .py files can be audited.")
    if not resolved.is_file():
        raise ValueError(f"File not found: {file_path}")
    return resolved


def tool_scan_script_ast(file_path: str) -> dict:
    """Run the AST leakage scanner on a Python ML script."""
    try:
        safe_path = resolve_safe_py_path(file_path)
        return scan_script(str(safe_path))
    except SyntaxError as exc:
        return {"error": f"Python syntax error on line {exc.lineno}: {exc.msg}"}
    except Exception as exc:
        return {"error": str(exc)}


def tool_read_script(file_path: str) -> dict:
    """Read a Python script with line numbers (capped at 200 lines)."""
    try:
        safe_path = resolve_safe_py_path(file_path)
        lines = safe_path.read_text(encoding="utf-8").splitlines()
        numbered = [f"{idx}: {line}" for idx, line in enumerate(lines[:200], start=1)]
        return {
            "file": file_path,
            "total_lines": len(lines),
            "truncated": len(lines) > 200,
            "numbered_code": "\n".join(numbered),
        }
    except Exception as exc:
        return {"error": str(exc)}


TOOL_REGISTRY = {
    "scan_script_ast": tool_scan_script_ast,
    "read_script": tool_read_script,
}

# Tool menu shown to Gemini
TOOL_DECLARATIONS = [
    {
        "type": "function",
        "name": "scan_script_ast",
        "description": (
            "Scan a Python scikit-learn script with AST analysis to detect "
            "preprocessing fitted before train_test_split and return exact line numbers."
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
        "description": (
            "Read the source code of a Python script with line numbers to inspect "
            "context and suggest accurate fixes."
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
]

SYSTEM_INSTRUCTION = """You are LeakCheck, a strict ML Data Leakage Auditor.
Rules:
1. Always call scan_script_ast first, and call read_script to inspect the code context.
2. Never guess line numbers or claim 'Confirmed Leakage' unless scan_script_ast returned matching findings.
3. If a tool returns an error (missing file, blocked path, syntax error) or the script has no scikit-learn workflow, set verdict to 'Cannot Verify'.
4. If scan_script_ast finds no leakage and the code properly splits before preprocessing, set verdict to 'Clean'.
5. Keep explanations clear, specific, and grounded strictly in tool outputs."""


# --- 3. Agent loop (Think -> Act -> Observe) ---
def audit_file(file_path: str) -> AuditReport:
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY is missing! Check your .env file.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    client = genai.Client()
    used_tools: list[str] = []

    interaction = client.interactions.create(
        model=model_name,
        system_instruction=SYSTEM_INSTRUCTION,
        input=f"Audit this ML training script for data leakage: {file_path}",
        tools=TOOL_DECLARATIONS,
    )

    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        tool_calls = [s for s in interaction.steps if s.type == "function_call"]
        if not tool_calls:
            break

        function_results = []
        for step in tool_calls:
            args = step.arguments or {}
            print(f"[Round {round_num}] Agent called {step.name}({args})")
            tool_fn = TOOL_REGISTRY.get(step.name)

            if tool_fn is None:
                output = {"error": f"Unknown tool: {step.name}"}
            else:
                output = tool_fn(**args)
                if step.name not in used_tools:
                    used_tools.append(step.name)

            function_results.append(
                {
                    "type": "function_result",
                    "name": step.name,
                    "call_id": step.id,
                    "result": json.dumps(output),
                }
            )

        interaction = client.interactions.create(
            model=model_name,
            system_instruction=SYSTEM_INSTRUCTION,
            previous_interaction_id=interaction.id,
            tools=TOOL_DECLARATIONS,
            input=function_results,
        )

    # Final turn: lock the answer into our strict Pydantic JSON schema
    final_interaction = client.interactions.create(
        model=model_name,
        system_instruction=SYSTEM_INSTRUCTION,
        previous_interaction_id=interaction.id,
        input=(
            "Return the final AuditReport JSON based strictly on the tool results above. "
            f"Set tools_used to {json.dumps(used_tools)}."
        ),
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": AuditReport.model_json_schema(),
        },
    )

    return AuditReport.model_validate_json(final_interaction.output_text)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/agent.py <path_to_script.py>")
        sys.exit(1)

    report = audit_file(sys.argv[1])
    print("\n--- Final Audit Report ---")
    print(report.model_dump_json(indent=2))
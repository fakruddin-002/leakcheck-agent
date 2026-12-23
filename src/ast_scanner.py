import ast
import json
import re
import sys
from pathlib import Path

PREPROCESSOR_CLASSES = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "Normalizer",
    "Binarizer",
    "PowerTransformer",
    "QuantileTransformer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "TargetEncoder",
    "KBinsDiscretizer",
    "PolynomialFeatures",
    "TfidfVectorizer",
    "CountVectorizer",
    "FeatureHasher",
    "PCA",
    "TruncatedSVD",
    "SelectKBest",
    "SelectPercentile",
    "SelectFromModel",
    "RFE",
    "RFECV",
    "VarianceThreshold",
    "ColumnTransformer",
    "FunctionTransformer",
}

PIPELINE_CONSTRUCTORS = {
    "Pipeline",
    "make_pipeline",
    "make_column_transformer",
}

RESAMPLER_CLASSES = {
    "SMOTE",
    "BorderlineSMOTE",
    "ADASYN",
    "RandomOverSampler",
    "RandomUnderSampler",
    "SMOTETomek",
    "SMOTEENN",
}

METRIC_FUNCTIONS = {
    "accuracy_score",
    "balanced_accuracy_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "average_precision_score",
    "classification_report",
}

SPLIT_FUNCTIONS = {"train_test_split"}
CV_FUNCTIONS = {"cross_val_score", "cross_validate", "cross_val_predict"}
FIT_METHODS = {"fit", "fit_transform", "fit_resample"}
PANDAS_GLOBAL_STAT_METHODS = {"mean", "median", "mode", "nanmean", "nanmedian"}
TEST_NAME_TOKENS = {"test", "te", "val", "valid", "validation", "holdout", "eval"}


def build_alias_map(tree: ast.AST) -> dict[str, str]:
    """Map imported local aliases to their original symbol names."""
    alias_map: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                alias_map[local] = alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    alias_map[alias.asname] = alias.name
    return alias_map


def get_call_name(call_node: ast.Call, alias_map: dict[str, str] | None = None) -> str:
    """Return the canonical simple name of a function or method call."""
    aliases = alias_map or {}
    if isinstance(call_node.func, ast.Name):
        return aliases.get(call_node.func.id, call_node.func.id)
    if isinstance(call_node.func, ast.Attribute):
        return call_node.func.attr
    return ""


def _split_identifier_tokens(name: str) -> list[str]:
    """Split snake_case and camelCase identifiers into lowercase tokens."""
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [tok.lower() for tok in camel_split.split("_") if tok]


def _extract_root_var_name(expr: ast.AST) -> str | None:
    """Extract the base variable name from a Name or Subscript expression."""
    curr = expr
    while isinstance(curr, ast.Subscript):
        curr = curr.value
    if isinstance(curr, ast.Name):
        return curr.id
    return None


def _is_test_variable(
    var_name: str,
    split_train_vars: set[str],
    split_test_vars: set[str],
) -> bool:
    """Identify test-split variables via split unpacking or token-based naming."""
    if var_name in split_train_vars:
        return False
    if var_name in split_test_vars:
        return True
    tokens = set(_split_identifier_tokens(var_name))
    return bool(tokens & TEST_NAME_TOKENS)


def _is_inplace_true(call_node: ast.Call) -> bool:
    """Return True if a call passes inplace=True explicitly."""
    return any(
        kw.arg == "inplace"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in call_node.keywords
    )


def _iter_scope_nodes(stmts: list[ast.stmt]):
    """Yield AST nodes in a lexical scope without descending into nested defs/classes."""
    stack: list[ast.AST] = [
        stmt
        for stmt in reversed(stmts)
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    while stack:
        node = stack.pop()
        yield node
        children = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            children.append(child)
        stack.extend(reversed(children))


def _has_pre_split_dedup_in_scope(
    scope_nodes: list[ast.AST], effective_split_line: int | None
) -> bool:
    """Detect effective drop_duplicates() (assigned/chained or inplace=True) before split."""
    if effective_split_line is None:
        return False

    for node in scope_nodes:
        lineno = getattr(node, "lineno", None)
        if lineno is None or lineno >= effective_split_line:
            continue

        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for sub in ast.walk(node.value):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "drop_duplicates"
                    and not _is_inplace_true(sub)
                ):
                    return True
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "drop_duplicates"
            and _is_inplace_true(node.value)
        ):
            return True

    return False


def _call_uses_global_stat(call_node: ast.Call) -> bool:
    """Return True if a fillna() call passes a dataset-level statistic like .mean()."""
    arg_nodes: list[ast.AST] = list(call_node.args)
    for kw in call_node.keywords:
        if kw.arg in (None, "value"):
            arg_nodes.append(kw.value)

    for arg in arg_nodes:
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Call):
                stat_name = get_call_name(sub)
                if stat_name in PANDAS_GLOBAL_STAT_METHODS:
                    return True
    return False


def _pipeline_contains_resampler(
    call_node: ast.Call, alias_map: dict[str, str]
) -> bool:
    """Check whether a Pipeline/make_pipeline constructor wraps a resampler."""
    for sub in ast.walk(call_node):
        if isinstance(sub, ast.Call):
            if get_call_name(sub, alias_map) in RESAMPLER_CLASSES:
                return True
    return False


def _extract_split_vars(
    assign_node: ast.Assign,
    alias_map: dict[str, str],
) -> tuple[set[str], set[str]]:
    """Extract train (even positions) and test (odd positions) names from train_test_split."""
    train_vars: set[str] = set()
    test_vars: set[str] = set()
    if not isinstance(assign_node.value, ast.Call):
        return train_vars, test_vars
    if get_call_name(assign_node.value, alias_map) not in SPLIT_FUNCTIONS:
        return train_vars, test_vars

    for target in assign_node.targets:
        if isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) >= 2:
            for idx, elt in enumerate(target.elts):
                if isinstance(elt, ast.Name):
                    if idx % 2 == 0:
                        train_vars.add(elt.id)
                    else:
                        test_vars.add(elt.id)
    return train_vars, test_vars


def _analyze_scope(
    stmts: list[ast.stmt],
    alias_map: dict[str, str],
    helper_fits: dict[str, list[tuple[str, str, str]]],
    is_helper: bool = False,
) -> dict:
    """Analyze a single lexical scope (module body or function body)."""
    all_fit_classes = PREPROCESSOR_CLASSES | PIPELINE_CONSTRUCTORS | RESAMPLER_CLASSES
    nodes = list(_iter_scope_nodes(stmts))

    split_lines: list[int] = []
    cv_lines: list[int] = []
    calls_inside_split_args: set[int] = set()
    tracked_vars: dict[str, tuple[str, str]] = {}  # var -> (class_name, issue_type)
    split_train_vars: set[str] = set()
    split_test_vars: set[str] = set()
    metrics_used: set[str] = set()
    csv_files: list[str] = []

    # Pass 1: Collect splits, CV calls, transformer/pipeline vars, metrics, and CSVs
    for node in nodes:
        if isinstance(node, ast.Call):
            call_name = get_call_name(node, alias_map)

            if call_name in SPLIT_FUNCTIONS:
                split_lines.append(node.lineno)
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    for sub in ast.walk(arg):
                        if isinstance(sub, ast.Call):
                            calls_inside_split_args.add(id(sub))

            if call_name in CV_FUNCTIONS:
                cv_lines.append(node.lineno)
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    for sub in ast.walk(arg):
                        if isinstance(sub, ast.Call):
                            calls_inside_split_args.add(id(sub))

            if call_name in METRIC_FUNCTIONS:
                metrics_used.add(call_name)

            if call_name == "read_csv":
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    csv_files.append(node.args[0].value)
                else:
                    for kw in node.keywords:
                        if (
                            kw.arg == "filepath_or_buffer"
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                        ):
                            csv_files.append(kw.value.value)

        if isinstance(node, ast.Assign):
            tr_v, te_v = _extract_split_vars(node, alias_map)
            split_train_vars.update(tr_v)
            split_test_vars.update(te_v)

            if isinstance(node.value, ast.Call):
                called_class = get_call_name(node.value, alias_map)
                if called_class in all_fit_classes:
                    issue_type = (
                        "smote_before_split"
                        if (
                            called_class in RESAMPLER_CLASSES
                            or (
                                called_class in PIPELINE_CONSTRUCTORS
                                and _pipeline_contains_resampler(node.value, alias_map)
                            )
                        )
                        else "preprocessing_before_split"
                    )
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            tracked_vars[target.id] = (called_class, issue_type)

    first_split_line = min(split_lines) if split_lines else None
    first_cv_line = min(cv_lines) if cv_lines else None
    all_eval_lines = split_lines + cv_lines
    effective_split_line = min(all_eval_lines) if all_eval_lines else None
    split_label = (
        "train_test_split()"
        if first_split_line is not None
        and (first_cv_line is None or first_split_line <= first_cv_line)
        else "cross-validation"
    )
    dedup_before_split = _has_pre_split_dedup_in_scope(nodes, effective_split_line)

    findings: list[dict] = []
    fit_summaries: list[tuple[str, str, str]] = []

    # Pass 2: Detect pre-split fitting, global-stat fillna, helper calls, and test-set fits
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue

        # 2a. Pandas global-stat fillna() before split (e.g., X.fillna(X.mean()))
        if isinstance(node.func, ast.Attribute) and node.func.attr == "fillna":
            if _call_uses_global_stat(node):
                fit_summaries.append(("pandas.fillna", "fillna", "preprocessing_before_split"))
                is_before_split = (
                    effective_split_line is not None
                    and (
                        node.lineno < effective_split_line
                        or id(node) in calls_inside_split_args
                    )
                )
                if not is_helper and is_before_split:
                    findings.append(
                        {
                            "issue_type": "preprocessing_before_split",
                            "tool": "pandas.fillna",
                            "method": "fillna",
                            "line": node.lineno,
                            "split_line": effective_split_line,
                            "evidence": (
                                f"pandas .fillna() with a dataset-level statistic is called on line "
                                f"{node.lineno}, before {split_label} on line {effective_split_line}."
                            ),
                        }
                    )
            continue

        # 2b. Calls to helper functions defined in the same file that perform fitting
        direct_call_name = node.func.id if isinstance(node.func, ast.Name) else ""
        if not is_helper and direct_call_name in helper_fits:
            is_before_split = (
                effective_split_line is not None
                and (
                    node.lineno < effective_split_line
                    or id(node) in calls_inside_split_args
                )
            )
            if is_before_split:
                tool_name, method_name, issue_type = helper_fits[direct_call_name][0]
                findings.append(
                    {
                        "issue_type": issue_type,
                        "tool": tool_name,
                        "method": method_name,
                        "line": node.lineno,
                        "split_line": effective_split_line,
                        "evidence": (
                            f"Helper '{direct_call_name}()' (which runs {tool_name}.{method_name}()) "
                            f"is called on line {node.lineno}, before {split_label} on line {effective_split_line}."
                        ),
                    }
                )
            elif node.args:
                arg_var = _extract_root_var_name(node.args[0])
                if arg_var and _is_test_variable(arg_var, split_train_vars, split_test_vars):
                    tool_name, method_name, _ = helper_fits[direct_call_name][0]
                    findings.append(
                        {
                            "issue_type": "fit_on_test_data",
                            "tool": tool_name,
                            "method": method_name,
                            "line": node.lineno,
                            "split_line": effective_split_line,
                            "evidence": (
                                f"Helper '{direct_call_name}({arg_var})' (which runs {tool_name}.{method_name}()) "
                                f"is called on test data on line {node.lineno}."
                            ),
                        }
                    )
            continue

        # 2c. Direct transformer / pipeline / resampler .fit / .fit_transform / .fit_resample calls
        if not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in FIT_METHODS:
            continue

        owner = node.func.value
        class_name = None
        pre_split_issue = "preprocessing_before_split"

        if isinstance(owner, ast.Name) and owner.id in tracked_vars:
            class_name, pre_split_issue = tracked_vars[owner.id]
        elif isinstance(owner, ast.Call):
            owner_cls = get_call_name(owner, alias_map)
            if owner_cls in all_fit_classes:
                class_name = owner_cls
                if owner_cls in RESAMPLER_CLASSES or (
                    owner_cls in PIPELINE_CONSTRUCTORS
                    and _pipeline_contains_resampler(owner, alias_map)
                ):
                    pre_split_issue = "smote_before_split"

        if not class_name:
            continue

        fit_summaries.append((class_name, node.func.attr, pre_split_issue))

        # Check A: Pre-split fitting (including nested inside train_test_split / CV args)
        is_before_split = (
            effective_split_line is not None
            and (
                node.lineno < effective_split_line
                or id(node) in calls_inside_split_args
            )
        )
        if not is_helper and is_before_split:
            findings.append(
                {
                    "issue_type": pre_split_issue,
                    "tool": class_name,
                    "method": node.func.attr,
                    "line": node.lineno,
                    "split_line": effective_split_line,
                    "evidence": (
                        f"{class_name}.{node.func.attr}() is called on line {node.lineno}, "
                        f"before {split_label} on line {effective_split_line}."
                    ),
                }
            )

        # Check B: Fitting directly on a test-split variable
        if node.args:
            arg_name = _extract_root_var_name(node.args[0])
            if arg_name and _is_test_variable(arg_name, split_train_vars, split_test_vars):
                findings.append(
                    {
                        "issue_type": "fit_on_test_data",
                        "tool": class_name,
                        "method": node.func.attr,
                        "line": node.lineno,
                        "split_line": effective_split_line,
                        "evidence": (
                            f"{class_name}.{node.func.attr}({arg_name}) is called on line "
                            f"{node.lineno}; preprocessors must only call .transform() on test data."
                        ),
                    }
                )

    return {
        "split_lines": split_lines,
        "cv_lines": cv_lines,
        "dedup_before_split": dedup_before_split,
        "metrics_used": metrics_used,
        "csv_files": csv_files,
        "findings": findings,
        "fit_summaries": fit_summaries,
    }


def scan_script(file_path: str) -> dict:
    """Scan a Python ML script for code-level leakage and evaluation issues."""
    path = Path(file_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    alias_map = build_alias_map(tree)

    # Collect all top-level and nested function definitions
    func_defs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    # First pass over helper functions (functions with no split/CV call of their own)
    helper_fits: dict[str, list[tuple[str, str, str]]] = {}
    func_results: list[dict] = []
    for fn in func_defs:
        probe = _analyze_scope(fn.body, alias_map, helper_fits={}, is_helper=True)
        has_own_split = bool(probe["split_lines"] or probe["cv_lines"])
        if has_own_split:
            # Pipeline function (e.g., def main():) — re-analyze with its own split boundary
            func_results.append((fn, True))
        else:
            if probe["fit_summaries"]:
                helper_fits[fn.name] = probe["fit_summaries"]
            func_results.append((fn, False))

    all_split_lines: list[int] = []
    all_cv_lines: list[int] = []
    all_metrics: set[str] = set()
    all_csvs: list[str] = []
    all_findings: list[dict] = []
    dedup_before_split = False

    # Analyze module top-level scope with knowledge of helper functions
    module_res = _analyze_scope(tree.body, alias_map, helper_fits, is_helper=False)
    all_split_lines.extend(module_res["split_lines"])
    all_cv_lines.extend(module_res["cv_lines"])
    all_metrics.update(module_res["metrics_used"])
    all_csvs.extend(module_res["csv_files"])
    all_findings.extend(module_res["findings"])
    dedup_before_split = dedup_before_split or module_res["dedup_before_split"]

    # Analyze each function scope
    for fn, has_own_split in func_results:
        res = _analyze_scope(fn.body, alias_map, helper_fits, is_helper=not has_own_split)
        all_split_lines.extend(res["split_lines"])
        all_cv_lines.extend(res["cv_lines"])
        all_metrics.update(res["metrics_used"])
        all_csvs.extend(res["csv_files"])
        all_findings.extend(res["findings"])
        dedup_before_split = dedup_before_split or res["dedup_before_split"]

    # Deduplicate CSV references while preserving order
    unique_csvs = list(dict.fromkeys(all_csvs))
    all_findings.sort(key=lambda item: (item["line"], item["issue_type"]))

    first_split_line = min(all_split_lines) if all_split_lines else None
    first_cv_line = min(all_cv_lines) if all_cv_lines else None

    return {
        "file": str(path),
        "train_test_split_line": first_split_line,
        "cv_eval_line": first_cv_line,
        "deduplicated_before_split": dedup_before_split,
        "metrics_used": sorted(all_metrics),
        "csv_files_referenced": unique_csvs,
        "leakage_found": len(all_findings) > 0,
        "findings": all_findings,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/ast_scanner.py <path_to_script.py>")
        sys.exit(1)

    report = scan_script(sys.argv[1])
    print(json.dumps(report, indent=2))
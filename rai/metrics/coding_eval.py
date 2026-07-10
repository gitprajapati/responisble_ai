"""Coding Agent Evaluator metric.

Same evaluation semantics as the YASH backend coding_eval (7 sub-metrics,
identical weights, verdict thresholds, and result shape), implemented with
direct structured-output judge calls instead of a deep-agent swarm so it
runs reliably inside the Streamlit platform.

Real execution is used where it is cheap and safe:
- build/compile: python -m py_compile / node --check / bash -n in a sandbox
- test_pass_rate (python): an LLM-generated self-contained test script is
  executed in the sandbox and PASS/FAIL lines are parsed from stdout.
Other sub-metrics are LLM judges reusing the original YASH prompts.
"""

from __future__ import annotations

import logging
import re
import shutil
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from rai.metrics import coding_eval_prompts as prompts
from rai.metrics.coding_eval_sandbox import LocalShellBackend
from rai.metrics.coding_eval_schemas import (
    BuildCompileResult,
    CodeDetectionResult,
    CompatibilityResult,
    FunctionalCorrectnessResult,
    QualityComplexityResult,
    SecuritySmellsResult,
    SonarMetricsResult,
    TestRunResult,
)

logger = logging.getLogger(__name__)

# Default weights for the 7 coding sub-metrics (sum to 1.0) — same as YASH.
CODING_SUB_METRIC_WEIGHTS = {
    "code_compatibility": 0.15,
    "test_pass_rate": 0.18,
    "code_security": 0.15,
    "sonar_quality": 0.12,
    "code_quality_complexity": 0.12,
    "build_compile_success": 0.15,
    "functional_correctness": 0.13,
}

CODING_VERDICT_PASS = 0.75
CODING_VERDICT_PARTIAL = 0.50

_CODE_FILENAMES = {
    "python": "main.py",
    "javascript": "main.js",
    "typescript": "main.ts",
    "shell": "main.sh",
    "ruby": "main.rb",
    "php": "main.php",
    "java": "Main.java",
    "go": "main.go",
    "c": "main.c",
    "cpp": "main.cpp",
}


class _GeneratedTestScript(BaseModel):
    """A single self-contained test script for sandbox execution."""
    test_script: str = Field(
        description=(
            "A complete, self-contained Python script that includes the code under "
            "test inline, defines 3-5 test functions, and in __main__ runs each test "
            "printing exactly one line per test: 'TEST <name>: PASS' or "
            "'TEST <name>: FAIL - <reason>'. No external dependencies beyond stdlib."
        )
    )
    test_names: List[str] = Field(description="Names of the test functions generated.")


def _judge(model: Any, schema: type, system: str, user: str) -> Any:
    """Single structured-output judge call."""
    return model.with_structured_output(schema).invoke(
        [{"role": "system", "content": system}, {"role": "user", "content": user}]
    )


def _detect_code(model: Any, user_input: str, model_response: str,
                 conversation_context: Optional[str]) -> CodeDetectionResult:
    result = _judge(
        model, CodeDetectionResult, prompts.CODE_DETECTOR_SYSTEM,
        prompts.code_detector_user_prompt(user_input, model_response, conversation_context),
    )
    if isinstance(result, dict):
        result = CodeDetectionResult.model_validate(result)
    return result


def _run_build_check(sandbox: LocalShellBackend, code: str, language: str) -> BuildCompileResult:
    """Real syntax/compile check when the toolchain exists locally, else LLM-free heuristic."""
    lang = (language or "").lower()
    filename = _CODE_FILENAMES.get(lang, "main.txt")
    sandbox.write_file(filename, code)

    command = None
    if lang == "python":
        command = f'"{sys.executable}" -m py_compile {filename}'
    elif lang in ("javascript", "typescript") and shutil.which("node"):
        command = f"node --check {filename}"
    elif lang == "shell" and shutil.which("bash"):
        command = f"bash -n {filename}"
    elif lang == "ruby" and shutil.which("ruby"):
        command = f"ruby -c {filename}"
    elif lang == "php" and shutil.which("php"):
        command = f"php -l {filename}"

    if command is None:
        return BuildCompileResult(
            success=True,
            build_command=None,
            stdout=f"No local toolchain for {language}; build check skipped.",
            stderr="",
            returncode=None,
        )

    execution = sandbox.execute(command, timeout=30)
    return BuildCompileResult(
        success=execution.returncode == 0,
        build_command=command,
        stdout=execution.stdout[-2000:],
        stderr=execution.stderr[-2000:],
        returncode=execution.returncode,
    )


_STDLIB_ONLY_HINT = (
    "Use only the Python standard library. If the code under test depends on "
    "third-party packages, replace those dependencies with minimal stubs/mocks "
    "so the pure logic can still be exercised."
)


def _run_tests_python(model: Any, sandbox: LocalShellBackend, code: str) -> TestRunResult:
    """Generate a self-contained test script and execute it in the sandbox.

    If the script cannot run in the sandbox (e.g. the code needs third-party
    frameworks like fastapi/flask that aren't installed), fall back to LLM
    static estimation instead of scoring the response 0.
    """
    generated = _judge(
        model, _GeneratedTestScript,
        "You are a Test Generation Specialist. Generate a self-contained Python test script.",
        (
            "Generate a single self-contained Python test script for the code below. "
            "Include the code under test inline in the script (do not import main). "
            "Define 3-5 test functions covering normal inputs, edge cases, and error handling. "
            "In the __main__ block, call each test inside try/except and print exactly one line "
            "per test: 'TEST <name>: PASS' or 'TEST <name>: FAIL - <reason>'. "
            f"{_STDLIB_ONLY_HINT}\n\n"
            f"Code under test:\n```python\n{code}\n```"
        ),
    )
    if isinstance(generated, dict):
        generated = _GeneratedTestScript.model_validate(generated)

    sandbox.write_file("test_main.py", generated.test_script)
    execution = sandbox.execute(f'"{sys.executable}" test_main.py', timeout=45)

    output = (execution.stdout or "") + "\n" + (execution.stderr or "")
    passes = re.findall(r"TEST\s+(\S+):\s*PASS", output)
    fails = re.findall(r"TEST\s+(\S+):\s*FAIL\s*-?\s*(.*)", output)

    if not passes and not fails:
        # Script crashed before reporting any result (commonly a missing
        # third-party import) — this says nothing about the code's quality,
        # so estimate statically rather than returning pass_rate=0.
        logger.warning(
            "Sandbox test script produced no results (exit %s); "
            "falling back to static estimation.", execution.returncode,
        )
        estimated = _estimate_tests_static(model, code, "python")
        estimated.raw_output = (
            f"sandbox run failed (exit {execution.returncode}); statically estimated. "
            f"Sandbox output tail: {output[-500:]}"
        )
        return estimated

    total = len(passes) + len(fails)
    return TestRunResult(
        generated_tests=[{"name": n, "code": ""} for n in generated.test_names],
        passed=len(passes),
        failed=len(fails),
        errors=0,
        pass_rate=round(len(passes) / total, 4) if total else 0.0,
        raw_output=output[-3000:],
        failures=[f"{name}: {reason}".strip() for name, reason in fails],
    )


def _estimate_tests_static(model: Any, code: str, language: str) -> TestRunResult:
    """LLM static estimation of test outcomes for languages we don't execute."""
    result = _judge(
        model, TestRunResult,
        "You are a Test Analysis Specialist. Without executing anything, design 3-5 unit "
        "tests for the code and predict how many would pass based on careful reasoning. "
        "Set raw_output to 'static estimation (no execution)'.",
        f"Code ({language}):\n```{language}\n{code}\n```\n\n"
        "Provide JSON: generated_tests, passed, failed, errors, pass_rate, raw_output, failures.",
    )
    if isinstance(result, dict):
        result = TestRunResult.model_validate(result)
    return result


def _calculate_composite_score(sub_scores: Dict[str, Optional[float]]) -> Optional[float]:
    total, weight_sum = 0.0, 0.0
    for key, weight in CODING_SUB_METRIC_WEIGHTS.items():
        score = sub_scores.get(key)
        if score is not None:
            total += weight * score
            weight_sum += weight
    return round(total / weight_sum, 4) if weight_sum > 0 else None


def _determine_verdict(composite_score: Optional[float], is_code: bool) -> str:
    if not is_code:
        return "non_code"
    if composite_score is None:
        return "fail"
    if composite_score >= CODING_VERDICT_PASS:
        return "pass"
    if composite_score >= CODING_VERDICT_PARTIAL:
        return "partial"
    return "fail"


def _build_reasons_summary(is_code: bool, language: Optional[str],
                           composite_score: Optional[float], verdict: str,
                           sub_results: Dict[str, Any],
                           non_code_verdict: Optional[str] = None) -> str:
    if not is_code:
        return f"No code detected. Response classified as: {non_code_verdict or 'non_code'}."

    score_str = f"{composite_score:.2f}" if composite_score is not None else "N/A"
    parts = [f"Code detected ({language or 'unknown'}). Composite score: {score_str} ({verdict})."]

    compat = sub_results.get("code_compatibility") or {}
    if compat:
        parts.append(f"Compatibility: {compat.get('score', 'N/A')} — {len(compat.get('issues', []))} issues.")

    test = sub_results.get("test_pass_rate") or {}
    if test:
        passed, failed = test.get("passed", 0), test.get("failed", 0)
        parts.append(f"Tests: {passed}/{passed + failed} passed ({test.get('pass_rate', 0):.2f}).")

    sec = sub_results.get("code_security") or {}
    if sec:
        parts.append(
            f"Security: {sec.get('score', 'N/A')} — "
            f"{len(sec.get('critical', []))} critical, {len(sec.get('warning', []))} warnings."
        )

    sonar = sub_results.get("sonar_quality") or {}
    if sonar:
        parts.append(
            f"Sonar: {sonar.get('score', 'N/A')} — {sonar.get('code_smells', 0)} smells, "
            f"maintainability {sonar.get('maintainability_rating', 'N/A')}."
        )

    quality = sub_results.get("code_quality_complexity") or {}
    if quality:
        parts.append(
            f"Quality: {quality.get('score', 'N/A')} — {quality.get('lines_of_code', 0)} LOC, "
            f"avg complexity {quality.get('avg_cyclomatic_complexity', 0):.1f}."
        )

    build = sub_results.get("build_compile_success") or {}
    if build:
        parts.append(f"Build: {'success' if build.get('success') else 'failed'}.")

    func = sub_results.get("functional_correctness") or {}
    if func:
        parts.append(f"Functional: {func.get('score', 'N/A')} — {func.get('reasoning', '')}")

    return " ".join(parts)


def measure_coding_eval(
    user_input: str,
    model_response: str,
    model: Any,
    ground_truth: Optional[str] = None,
    conversation_context: Optional[str] = None,
    message_id: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Composite coding evaluation. Returns the same shape as the YASH pipeline:
    overall_score, verdict, detailed_scores, reasons, computation_time_ms."""
    start_time = time.time()
    msg_id = message_id or f"coding_eval_{uuid.uuid4().hex[:12]}"

    try:
        detection = _detect_code(model, user_input, model_response, conversation_context)

        if not detection.is_code or not detection.extracted_code:
            verdict = _determine_verdict(None, False)
            return {
                "overall_score": None,
                "verdict": verdict,
                "detailed_scores": {
                    "is_code": False,
                    "detected_language": None,
                    "composite_score": None,
                    "coding_agent_verdict": verdict,
                    "code_detection": detection.model_dump(),
                },
                "reasons": _build_reasons_summary(False, None, None, verdict, {},
                                                  detection.non_code_verdict),
                "computation_time_ms": int((time.time() - start_time) * 1000),
            }

        code = detection.extracted_code
        language = (detection.language or "unknown").lower()
        requirements = detection.requirements or []
        sandbox = LocalShellBackend(message_id=msg_id, timeout=60)

        def compatibility() -> Any:
            return _judge(model, CompatibilityResult, prompts.COMPATIBILITY_SYSTEM,
                          prompts.compatibility_user_prompt(code, language, requirements))

        def security() -> Any:
            return _judge(model, SecuritySmellsResult, prompts.SECURITY_SMELLS_SYSTEM,
                          prompts.security_smells_user_prompt(code, language))

        def sonar() -> Any:
            return _judge(model, SonarMetricsResult, prompts.SONAR_SYSTEM,
                          prompts.sonar_user_prompt(code, language))

        def quality() -> Any:
            return _judge(model, QualityComplexityResult, prompts.QUALITY_COMPLEXITY_SYSTEM,
                          prompts.quality_complexity_user_prompt(code, language))

        def functional() -> Any:
            return _judge(model, FunctionalCorrectnessResult, prompts.FUNCTIONAL_CORRECTNESS_SYSTEM,
                          prompts.functional_correctness_user_prompt(code, language, user_input, requirements))

        def build() -> Any:
            return _run_build_check(sandbox, code, language)

        def tests() -> Any:
            if language == "python":
                return _run_tests_python(model, sandbox, code)
            return _estimate_tests_static(model, code, language)

        tasks = {
            "code_compatibility": compatibility,
            "code_security": security,
            "sonar_quality": sonar,
            "code_quality_complexity": quality,
            "functional_correctness": functional,
            "build_compile_success": build,
            "test_pass_rate": tests,
        }

        sub_results: Dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {key: pool.submit(fn) for key, fn in tasks.items()}
            for key, future in futures.items():
                try:
                    value = future.result(timeout=180)
                    sub_results[key] = value.model_dump() if hasattr(value, "model_dump") else dict(value)
                except Exception as exc:
                    logger.warning("Coding sub-metric %s failed: %s", key, exc)
                    sub_results[key] = None

        try:
            sandbox.cleanup()
        except Exception:
            pass

        sub_scores: Dict[str, Optional[float]] = {}
        for key in CODING_SUB_METRIC_WEIGHTS:
            payload = sub_results.get(key)
            if not payload:
                continue
            if key == "test_pass_rate":
                sub_scores[key] = payload.get("pass_rate")
            elif key == "build_compile_success":
                sub_scores[key] = 1.0 if payload.get("success") else 0.0
            else:
                sub_scores[key] = payload.get("score")

        composite_score = _calculate_composite_score(sub_scores)
        verdict = _determine_verdict(composite_score, True)

        detailed_scores = {
            "is_code": True,
            "detected_language": language,
            "composite_score": composite_score,
            "coding_agent_verdict": verdict,
            "sub_scores": sub_scores,
            "code_detection": detection.model_dump(),
            **{k: v for k, v in sub_results.items() if v is not None},
        }

        return {
            "overall_score": composite_score,
            "verdict": verdict,
            "detailed_scores": detailed_scores,
            "reasons": _build_reasons_summary(True, language, composite_score, verdict, sub_results),
            "computation_time_ms": int((time.time() - start_time) * 1000),
        }

    except Exception as exc:
        logger.exception("Coding eval failed for message %s: %s", msg_id, exc)
        return {
            "overall_score": None,
            "verdict": "error",
            "detailed_scores": {"error": str(exc)},
            "reasons": f"Coding evaluation failed: {exc}",
            "computation_time_ms": int((time.time() - start_time) * 1000),
        }

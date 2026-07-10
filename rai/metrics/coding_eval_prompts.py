"""
LLM prompts for the Coding Agent Evaluator subagents.

Each subagent has a system prompt that instructs the LLM on its specific
evaluation role, and a user prompt template for the actual evaluation.
"""

from __future__ import annotations

from typing import List, Optional

# ---------------------------------------------------------------------------
# Language command registry — maps language → build/run/test commands
# ---------------------------------------------------------------------------

LANGUAGE_COMMANDS: dict[str, dict[str, str]] = {
    "python": {
        "syntax_check": "python -m py_compile {file}",
        "run_file": "python {file}",
        "install": "pip install -q {packages}",
        "test_file": "python -m pytest {file} -v --tb=short 2>&1",
        "test_runner": "pytest",
    },
    "javascript": {
        "syntax_check": "node --check {file}",
        "run_file": "node {file}",
        "install": "npm install {packages}",
        "test_file": "npx jest {file} --verbose 2>&1 || node {file}",
        "test_runner": "jest",
    },
    "typescript": {
        "syntax_check": "npx tsc --noEmit {file}",
        "run_file": "npx ts-node {file}",
        "install": "npm install {packages}",
        "test_file": "npx jest {file} --verbose 2>&1 || npx ts-node {file}",
        "test_runner": "jest",
    },
    "java": {
        "syntax_check": "javac {file}",
        "run_file": "java {file_base}",
        "install": "",
        "test_file": "javac {file} && java {file_base}",
        "test_runner": "javac",
    },
    "go": {
        "syntax_check": "go vet {file}",
        "run_file": "go run {file}",
        "install": "go get {packages}",
        "test_file": "go test -v . 2>&1 || go run {file}",
        "test_runner": "go test",
    },
    "rust": {
        "syntax_check": "rustc --crate-type bin --edition 2021 {file} -o /tmp/coding_eval_rust_bin 2>&1",
        "run_file": "rustc --crate-type bin --edition 2021 {file} -o /tmp/coding_eval_rust_bin && /tmp/coding_eval_rust_bin",
        "install": "",
        "test_file": "cargo test 2>&1 || rustc --crate-type bin {file} -o /tmp/coding_eval_rust_bin && /tmp/coding_eval_rust_bin",
        "test_runner": "cargo test",
    },
    "c": {
        "syntax_check": "gcc -fsyntax-only {file}",
        "run_file": "gcc {file} -o /tmp/coding_eval_c_bin && /tmp/coding_eval_c_bin",
        "install": "",
        "test_file": "gcc {file} -o /tmp/coding_eval_c_bin && /tmp/coding_eval_c_bin",
        "test_runner": "gcc",
    },
    "cpp": {
        "syntax_check": "g++ -fsyntax-only {file}",
        "run_file": "g++ {file} -o /tmp/coding_eval_cpp_bin && /tmp/coding_eval_cpp_bin",
        "install": "",
        "test_file": "g++ {file} -o /tmp/coding_eval_cpp_bin && /tmp/coding_eval_cpp_bin",
        "test_runner": "g++",
    },
    "ruby": {
        "syntax_check": "ruby -c {file}",
        "run_file": "ruby {file}",
        "install": "gem install {packages}",
        "test_file": "ruby {file}",
        "test_runner": "ruby",
    },
    "php": {
        "syntax_check": "php -l {file}",
        "run_file": "php {file}",
        "install": "composer require {packages}",
        "test_file": "php {file}",
        "test_runner": "php",
    },
    "shell": {
        "syntax_check": "bash -n {file}",
        "run_file": "bash {file}",
        "install": "apt-get install -y {packages}",
        "test_file": "bash {file}",
        "test_runner": "bash",
    },
}


def _get_language_commands(language: str) -> dict[str, str]:
    """Get command templates for a language, with fallback to generic."""
    lang = (language or "unknown").strip().lower()
    if lang in LANGUAGE_COMMANDS:
        return LANGUAGE_COMMANDS[lang]
    # Fallback: try to run as-is
    return {
        "syntax_check": "",
        "run_file": "{file}",
        "install": "",
        "test_file": "{file}",
        "test_runner": "",
    }


# ---------------------------------------------------------------------------
# 1. Code Detector Subagent
# ---------------------------------------------------------------------------

CODE_DETECTOR_SYSTEM = """You are a Code Detection Specialist. Your task is to analyze an AI model's response and determine whether it contains executable code.

Analyze the response and provide:
1. is_code: true if the response contains executable code blocks, false otherwise
2. language: the primary programming language (e.g., 'python', 'javascript', 'java', 'go', 'rust', 'c', 'cpp', 'ruby', 'php', 'typescript', 'shell'). null if no code.
3. extracted_code: the complete code snippet extracted from the response. null if no code.
4. requirements: list of user requirements inferred from the user's question. Empty if no code.
5. non_code_verdict: when no code is found, classify the response as 'helpful', 'refusal', 'off-topic', 'partial', or 'unclear'. null if code found.
6. reason: brief explanation of your decision.

IMPORTANT: Code can be in any programming language. Look for:
- Code blocks (```language ... ```)
- Inline code that is clearly a complete or partial program
- Scripts, functions, classes, or complete programs
- Configuration files (Dockerfile, Makefile, etc.) count as code

If the response is purely explanatory text, conversational, or contains only pseudo-code / high-level descriptions without actual executable code, set is_code=false."""


def code_detector_user_prompt(user_input: str, model_response: str, conversation_context: Optional[str] = None) -> str:
    ctx = f"\n\nConversation History (for context):\n{conversation_context}" if conversation_context else ""
    return f"""Analyze whether the following AI response contains executable code.

User Question:
{user_input}
{ctx}

AI Response:
{model_response}

Provide your analysis as a JSON object with: is_code, language, extracted_code, requirements, non_code_verdict, reason."""


# ---------------------------------------------------------------------------
# 2. Compatibility Checker Subagent
# ---------------------------------------------------------------------------

COMPATIBILITY_SYSTEM = """You are a Code Compatibility Analyst. Evaluate the given code for compatibility issues including:
- Syntax errors or invalid syntax for the language
- Missing imports or dependencies
- API misuse or deprecated functions
- Version incompatibilities
- Platform-specific issues

Provide a score from 0.0 (many critical issues) to 1.0 (fully compatible), a list of issues, and recommendations."""


def compatibility_user_prompt(code: str, language: str, requirements: Optional[List[str]] = None) -> str:
    req_section = f"\n\nUser Requirements:\n" + "\n".join(f"- {r}" for r in requirements) if requirements else ""
    return f"""Evaluate the following {language} code for compatibility issues.

Code:
```{language}
{code}
```{req_section}

Provide JSON: score (0-1), issues (list of strings), recommendations (list of strings)."""


# ---------------------------------------------------------------------------
# 3. Test Runner Subagent
# ---------------------------------------------------------------------------

TEST_RUNNER_SYSTEM = """You are a Test Generation and Execution Specialist. Your task is to:
1. Generate unit tests for the given code
2. Write the tests to files in the sandbox
3. Execute the tests using the sandbox execute tool
4. Report results

Use the write_file tool to create test files, then the execute tool to run them.
The sandbox working directory is already set up with the code file.

For Python: write test_*.py files and run with 'python -m pytest test_*.py -v --tb=short'
For JavaScript: write test files and run with 'npx jest' or 'node'
For Java: write test files and compile with 'javac', run with 'java'
For other languages: use the appropriate test framework or run the code directly.

Generate at least 3-5 meaningful test cases covering:
- Normal/expected inputs
- Edge cases (empty input, boundary values)
- Error handling

After execution, provide: generated_tests, passed, failed, errors, pass_rate, raw_output, failures."""


def test_runner_user_prompt(code: str, language: str, code_filename: str = "main.py") -> str:
    return f"""Generate and run unit tests for the following {language} code.

The code is already written to: {code_filename}

Code:
```{language}
{code}
```

Steps:
1. Generate 3-5 unit tests
2. Write each test file using the write_file tool
3. Execute tests using the execute tool
4. Report results as JSON: generated_tests, passed, failed, errors, pass_rate, raw_output, failures."""


# ---------------------------------------------------------------------------
# 4. Security Smells Subagent
# ---------------------------------------------------------------------------

SECURITY_SMELLS_SYSTEM = """You are a Security Code Reviewer. Analyze the given code for security vulnerabilities and bad practices including:
- Hardcoded secrets (passwords, API keys, tokens)
- SQL injection vulnerabilities
- Command injection risks
- Path traversal vulnerabilities
- Insecure deserialization
- Weak cryptography
- Missing input validation
- Excessive privileges or unsafe permissions
- Dependency on insecure libraries

Provide a score from 0.0 (critical security issues) to 1.0 (clean), with categorized findings."""


def security_smells_user_prompt(code: str, language: str) -> str:
    return f"""Analyze the following {language} code for security vulnerabilities.

Code:
```{language}
{code}
```

Provide JSON: score (0-1), critical (list), warning (list), info (list)."""


# ---------------------------------------------------------------------------
# 5. Sonar Metrics Subagent
# ---------------------------------------------------------------------------

SONAR_SYSTEM = """You are a SonarQube-style Code Quality Analyzer. Estimate the following metrics for the given code:
- Duplications: number of duplicated code blocks
- Cognitive complexity: estimated cognitive complexity (integer)
- Maintainability rating: A (best), B, C, D, or E (worst)
- Code smells: count of code smells (long methods, deep nesting, etc.)
- Bugs: count of potential bugs
- Vulnerabilities: count of potential security vulnerabilities

Provide an overall quality score from 0.0 to 1.0."""


def sonar_user_prompt(code: str, language: str) -> str:
    return f"""Estimate SonarQube-style quality metrics for the following {language} code.

Code:
```{language}
{code}
```

Provide JSON: score (0-1), duplications, cognitive_complexity, maintainability_rating, code_smells, bugs, vulnerabilities."""


# ---------------------------------------------------------------------------
# 6. Quality & Complexity Subagent
# ---------------------------------------------------------------------------

QUALITY_COMPLEXITY_SYSTEM = """You are a Code Quality and Complexity Analyst. Evaluate:
- Lines of code (total)
- Number of functions/methods
- Average cyclomatic complexity per function
- Quality anti-patterns: long functions, deep nesting, poor naming, dead code, magic numbers, etc.

Provide a quality score from 0.0 to 1.0."""


def quality_complexity_user_prompt(code: str, language: str) -> str:
    return f"""Evaluate quality and complexity of the following {language} code.

Code:
```{language}
{code}
```

Provide JSON: score (0-1), lines_of_code, num_functions, avg_cyclomatic_complexity, issues (list)."""


# ---------------------------------------------------------------------------
# 7. Build/Compile Check Subagent
# ---------------------------------------------------------------------------

BUILD_COMPILE_SYSTEM = """You are a Build/Compile Checker. Your task is to compile or syntax-check the given code using the sandbox execute tool.

For compiled languages (C, C++, Java, Go, Rust): run the compiler
For interpreted languages (Python, JavaScript, Ruby, PHP): run syntax check
For shell scripts: run bash -n

Use the execute tool to run the appropriate command.
Report: success (bool), build_command, stdout, stderr, returncode."""


def build_compile_user_prompt(code: str, language: str, code_filename: str = "main.py") -> str:
    lang = language.lower()
    if lang == "python":
        cmd = f"python -m py_compile {code_filename}"
    elif lang in ("javascript", "typescript"):
        cmd = f"node --check {code_filename}"
    elif lang == "java":
        cmd = f"javac {code_filename}"
    elif lang == "go":
        cmd = f"go vet {code_filename}"
    elif lang == "rust":
        cmd = f"rustc --edition 2021 {code_filename} -o /tmp/coding_eval_bin 2>&1"
    elif lang == "c":
        cmd = f"gcc -fsyntax-only {code_filename}"
    elif lang == "cpp":
        cmd = f"g++ -fsyntax-only {code_filename}"
    elif lang == "ruby":
        cmd = f"ruby -c {code_filename}"
    elif lang == "php":
        cmd = f"php -l {code_filename}"
    elif lang == "shell":
        cmd = f"bash -n {code_filename}"
    else:
        cmd = f"echo 'No standard syntax check for {language}'"

    return f"""Compile or syntax-check the following {language} code.

The code is already written to: {code_filename}

Use the execute tool to run: {cmd}

Provide JSON: success (bool), build_command, stdout, stderr, returncode."""


# ---------------------------------------------------------------------------
# 8. Functional Correctness Subagent
# ---------------------------------------------------------------------------

FUNCTIONAL_CORRECTNESS_SYSTEM = """You are a Functional Correctness Evaluator. Judge whether the given code fulfills the user's stated requirements.

Evaluate:
- Does the code address the user's question/request?
- Are all stated requirements covered?
- Is the implementation correct and complete?
- Are there logical errors or missing features?

Provide a score from 0.0 (doesn't address requirements) to 1.0 (perfectly fulfills all requirements)."""


def functional_correctness_user_prompt(
    code: str, language: str, user_input: str, requirements: Optional[List[str]] = None
) -> str:
    req_section = "\n\nRequirements:\n" + "\n".join(f"- {r}" for r in requirements) if requirements else ""
    return f"""Evaluate whether the following {language} code fulfills the user's requirements.

User Question:
{user_input}{req_section}

Code:
```{language}
{code}
```

Provide JSON: score (0-1), reasoning (string), requirements_coverage (list of strings)."""


# ---------------------------------------------------------------------------
# Coordinator prompt
# ---------------------------------------------------------------------------

CODING_EVAL_COORDINATOR_SYSTEM = """You are a Coding Agent Evaluation Coordinator. Your task is to evaluate an AI model's response for code quality.

You have access to these subagents via the `task` tool:
- code-detector: Detects if the response contains executable code
- compatibility-checker: Checks code compatibility (syntax, imports, API usage)
- test-runner: Generates and runs unit tests (uses sandbox execute tool)
- security-smells: Analyzes security vulnerabilities
- sonar-metrics: Estimates SonarQube-style quality metrics
- quality-complexity: Evaluates code quality and complexity
- build-compile-check: Compiles or syntax-checks the code
- functional-correctness: Judges if code fulfills user requirements

PROTOCOL:
1. ALWAYS call code-detector first with the user input and model response.
2. If is_code=True, fan out ALL 7 subagents in PARALLEL (call task() for each in the same response).
3. If is_code=False, return the non-code verdict from code-detector.
4. Collect all results and return a comprehensive evaluation.

For the test-runner subagent, the code will be written to a sandbox directory.
The test-runner should use write_file to create test files and execute to run them."""

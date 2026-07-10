"""
Local shell sandbox for executing code during coding evaluation.

Provides isolated execution of generated code and test cases using
subprocess in per-message temp directories. No external sandbox service needed.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Base directory for all coding eval temp files
CODING_EVAL_BASE_DIR = "/tmp/coding_eval"


@dataclass
class ExecutionResult:
    """Result of a sandbox command execution."""
    stdout: str
    stderr: str
    returncode: int


class LocalShellBackend:
    """
    Local shell execution backend for coding evaluation.

    Creates an isolated temp directory per message under /tmp/coding_eval/{message_id}/
    and executes commands there. Directories are cleaned up after evaluation.
    """

    def __init__(self, message_id: str, timeout: int = 60):
        self.message_id = message_id
        self.timeout = timeout
        self.work_dir = os.path.join(CODING_EVAL_BASE_DIR, message_id)
        self._created = False

    def _ensure_dir(self) -> str:
        """Create the working directory if it doesn't exist."""
        if not self._created:
            os.makedirs(self.work_dir, exist_ok=True)
            self._created = True
        return self.work_dir

    def execute(self, command: str, timeout: Optional[int] = None) -> ExecutionResult:
        """
        Execute a shell command in the isolated work directory.

        Args:
            command: Shell command to execute.
            timeout: Timeout in seconds (overrides default).

        Returns:
            ExecutionResult with stdout, stderr, and return code.
        """
        effective_timeout = timeout or self.timeout
        work_dir = self._ensure_dir()

        logger.debug("CodingEval sandbox exec [%s]: %s", self.message_id[:8], command[:120])

        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
                cwd=work_dir,
            )
            return ExecutionResult(
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                returncode=proc.returncode,
            )
        except subprocess.TimeoutExpired:
            logger.warning("CodingEval sandbox timeout [%s]: %s", self.message_id[:8], command[:120])
            return ExecutionResult(
                stdout="",
                stderr=f"Command timed out after {effective_timeout}s",
                returncode=-1,
            )
        except Exception as exc:
            logger.error("CodingEval sandbox error [%s]: %s", self.message_id[:8], exc)
            return ExecutionResult(
                stdout="",
                stderr=f"Execution error: {exc}",
                returncode=-1,
            )

    def write_file(self, filename: str, content: str) -> str:
        """Write a file into the sandbox directory. Returns the full path."""
        work_dir = self._ensure_dir()
        filepath = os.path.join(work_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return filepath

    def cleanup(self) -> None:
        """Remove the entire work directory for this message."""
        if self._created and os.path.exists(self.work_dir):
            try:
                shutil.rmtree(self.work_dir, ignore_errors=True)
                logger.debug("CodingEval sandbox cleaned up: %s", self.message_id[:8])
            except Exception as exc:
                logger.warning("CodingEval sandbox cleanup failed [%s]: %s", self.message_id[:8], exc)

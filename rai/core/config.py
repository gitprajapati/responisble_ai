"""Environment-driven configuration for the Agentic RAI platform."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

AGENT_MODEL = os.getenv("AGENT_MODEL", "gemini/gemini-flash-latest")
METRICS_MODEL = os.getenv("METRICS_MODEL", "gemini/gemini-flash-latest")
AGENT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.3"))
METRICS_MAX_TOKENS = int(os.getenv("METRICS_MAX_TOKENS", "8192"))

DB_PATH = str(PROJECT_ROOT / os.getenv("RAI_DB_PATH", "data/rai_platform.db"))
ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

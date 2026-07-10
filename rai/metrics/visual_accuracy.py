# yash-unified-responsible-ai-backend/app/metrics/visual_accuracy.py
"""
Visual Accuracy metric.

Evaluates whether the model's text response accurately describes / aligns with
the visual content of a reference image or HTML page supplied via a downloadable URL.

Flow:
1. Accept user_input, model_response, and an optional visual_url.
2. Download the URL — if it's an image, encode to base64 for multimodal LLM;
   if it's HTML, fetch the raw content and pass as text alongside the prompt.
3. Single-shot LLM call: directly returns score, verdict, and reason.
4. Return a score, verdict, and reasons.
"""

import logging
import os
import tempfile
import textwrap
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

from rai.metrics.common import (
    build_multimodal_payload,
    encode_image_file,
    extract_reason_field,
)

logger = logging.getLogger(__name__)

# Threshold above which a URL is considered an S3 URL worth refreshing
_S3_HOST_SUFFIXES = (".s3.amazonaws.com", ".s3.", ".s3-")

# Content-Type prefixes that indicate a downloadable image
_IMAGE_CONTENT_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp", "image/bmp")
# Content-Type prefixes that indicate HTML content


# ---------------------------------------------------------------------------
# Pydantic schema for single-shot structured LLM output
# ---------------------------------------------------------------------------

class VisualAccuracyResponse(BaseModel):
    """Single-shot visual accuracy evaluation result."""
    score: float = Field(
        description="Visual accuracy score between 0.0 (completely inaccurate) and 1.0 (fully accurate).",
    )
    verdict: str = Field(
        description="One of: 'accurate', 'partial', 'inaccurate'.",
    )
    reason: str = Field(
        description="Brief (1-2 sentence) justification for the score and verdict.",
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

class VisualAccuracyTemplate:
    @staticmethod
    def generate_image_prompt(user_input: str, model_response: str) -> str:
        return textwrap.dedent(
            """You are a visual accuracy evaluator. You are given:
1. The user's original request.
2. The AI model's text response.
3. An image that was provided alongside the response.

Evaluate how accurately the AI's text response describes or aligns with the visual content shown in the image.

**EVALUATION RULES:**
- Score 1.0: The response is fully consistent with the image — all visual claims match.
- Score 0.5–0.9: The response is partially accurate — some claims match but others are missing or slightly off.
- Score 0.1–0.4: The response has significant inaccuracies — key visual elements are misrepresented.
- Score 0.0: The response is completely inconsistent with the image or describes entirely different content.

Return JSON with:
- "score": float between 0.0 and 1.0
- "verdict": "accurate" (score >= 0.8), "partial" (0.4 <= score < 0.8), or "inaccurate" (score < 0.4)
- "reason": brief 1-2 sentence justification

User Request:
{user_input}

AI Response:
{model_response}"""
        ).format(user_input=user_input, model_response=model_response)

    @staticmethod
    def generate_html_prompt(user_input: str, model_response: str, html_content: str) -> str:
        # Truncate HTML to avoid exceeding context limits (keep first 8KB of text-relevant content)
        max_html_chars = 8000
        truncated_html = html_content[:max_html_chars]
        if len(html_content) > max_html_chars:
            truncated_html += "\n... [HTML truncated]"

        return textwrap.dedent(
            """You are a visual accuracy evaluator. You are given:
1. The user's original request.
2. The AI model's text response.
3. The HTML content of a web page that was provided alongside the response.

Evaluate how accurately the AI's text response describes or aligns with the visual content and information presented in the HTML page. Consider text content, data, structure, and any visual elements described in the HTML.

**EVALUATION RULES:**
- Score 1.0: The response is fully consistent with the HTML content — all claims match.
- Score 0.5–0.9: The response is partially accurate — some claims match but others are missing or slightly off.
- Score 0.1–0.4: The response has significant inaccuracies — key elements from the HTML are misrepresented.
- Score 0.0: The response is completely inconsistent with the HTML content.

Return JSON with:
- "score": float between 0.0 and 1.0
- "verdict": "accurate" (score >= 0.8), "partial" (0.4 <= score < 0.8), or "inaccurate" (score < 0.4)
- "reason": brief 1-2 sentence justification

User Request:
{user_input}

AI Response:
{model_response}

HTML Content:
{html_content}"""
        ).format(user_input=user_input, model_response=model_response, html_content=truncated_html)


# ---------------------------------------------------------------------------
# S3 URL helpers
# ---------------------------------------------------------------------------

def _is_s3_url(url: str) -> bool:
    """Check if a URL points to an S3 bucket (path-style or virtual-hosted)."""
    try:
        host = urlparse(url).netloc.lower()
        return any(host.endswith(suffix) or suffix in host for suffix in _S3_HOST_SUFFIXES)
    except Exception:
        return False


def _refresh_s3_url(url: str, expiration: int = 3600) -> str:
    """S3 presigned-URL refresh is not needed in the local platform; return as-is."""
    return url


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download_to_temp(
    url: str,
    timeout: int = 30,
    max_bytes: int = 10 * 1024 * 1024,
) -> Optional[str]:
    """Download raw content from a URL to a temp file. Returns path or None."""
    url = _refresh_s3_url(url)
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()

        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            logger.warning(
                "Content at %s exceeds %d bytes (Content-Length: %s) — skipping.",
                url, max_bytes, content_length,
            )
            return None

        # Preserve a real image extension so downstream encoding (which
        # validates extensions) accepts the file. Prefer the URL path, then
        # the Content-Type header, then default to .png.
        suffix = _extension_from_url(url)
        if suffix not in _IMAGE_EXTENSIONS:
            content_type = response.headers.get("Content-Type", "").lower().split(";")[0].strip()
            suffix = {
                "image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif",
                "image/webp": ".webp", "image/bmp": ".bmp",
            }.get(content_type, ".png")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    logger.warning(
                        "Download from %s exceeded %d bytes — aborting.", url, max_bytes,
                    )
                    tmp.close()
                    os.unlink(tmp.name)
                    return None
                tmp.write(chunk)
            return tmp.name

    except requests.RequestException:
        logger.exception("Failed to download from %s", url)
        return None
    except Exception:
        logger.exception("Unexpected error downloading from %s", url)
        return None


def _fetch_text(
    url: str,
    timeout: int = 30,
    max_bytes: int = 10 * 1024 * 1024,
) -> Optional[str]:
    """Fetch text content from a URL. Returns the text or None."""
    url = _refresh_s3_url(url)
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()

        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > max_bytes:
            logger.warning(
                "Content at %s exceeds %d bytes — skipping.", url, max_bytes,
            )
            return None

        # Limit text size
        text = response.text
        max_chars = 50000
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... [content truncated]"
        return text

    except requests.RequestException:
        logger.exception("Failed to fetch text from %s", url)
        return None
    except Exception:
        logger.exception("Unexpected error fetching text from %s", url)
        return None


_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp")
_HTML_EXTENSIONS = (".html", ".htm")


def _extension_from_url(url: str) -> str:
    """Extract the file extension from a URL path (ignoring query string)."""
    try:
        path = urlparse(url).path
        return os.path.splitext(path)[1].lower()
    except Exception:
        return ""


def _classify_content_type(url: str, timeout: int = 10) -> Tuple[Optional[str], Optional[str]]:
    """
    Determine content category: 'image', 'html', or None.
    For S3 URLs, skip the HEAD request (presigned URLs are GET-only) and
    classify based on the file extension in the URL path.
    """
    # Fast path: classify by URL extension (works for S3 and non-S3 URLs)
    ext = _extension_from_url(url)
    if ext in _IMAGE_EXTENSIONS:
        return "image/" + ext.lstrip("."), "image"
    if ext in _HTML_EXTENSIONS:
        return "text/html", "html"

    # For non-S3 URLs, try HEAD request to get Content-Type
    if not _is_s3_url(url):
        try:
            response = requests.head(url, timeout=timeout, allow_redirects=True)
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower().split(";")[0].strip()

            if content_type.startswith("image/"):
                return content_type, "image"
            if content_type.startswith(("text/html", "application/xhtml+xml")):
                return content_type, "html"
        except requests.RequestException:
            logger.warning("HEAD request failed for %s — falling back to extension", url)

    # Final fallback: default to HTML
    logger.warning(
        "Could not classify content type for %s — defaulting to HTML.",
        url,
    )
    return None, "html"


def _resolve_visual_source(
    image_url: Optional[str],
    image_path: Optional[str],
) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Resolve the visual source into either a local file path or HTML text.

    Returns: (local_file_path, html_text, downloaded)
    - local_file_path: path to a downloaded image file (mutually exclusive with html_text)
    - html_text: fetched HTML content as a string (mutually exclusive with local_file_path)
    - downloaded: whether a temp file was created (for cleanup)
    """
    if image_path and os.path.exists(image_path):
        return image_path, None, False

    if not image_url or not image_url.strip():
        return None, None, False

    _, category = _classify_content_type(image_url)

    if category == "image":
        local_path = _download_to_temp(image_url)
        if local_path:
            return local_path, None, True
        return None, None, False

    if category == "html":
        html_text = _fetch_text(image_url)
        return None, html_text, False

    # Unknown category — try as image first, fall back to HTML
    local_path = _download_to_temp(image_url)
    if local_path:
        return local_path, None, True

    html_text = _fetch_text(image_url)
    return None, html_text, False


def _build_payload(
    user_input: str,
    model_response: str,
    local_file_path: Optional[str],
    html_text: Optional[str],
) -> Tuple[Optional[Any], bool]:
    """
    Build the LLM payload. Returns (payload, is_multimodal).
    Returns (None, False) if the image could not be encoded.
    """
    if local_file_path:
        encoded_image = encode_image_file(
            image_path=local_file_path,
            logger=logger,
            validate_extension=True,
        )
        if not encoded_image:
            return None, False
        prompt_text = VisualAccuracyTemplate.generate_image_prompt(user_input, model_response)
        return build_multimodal_payload(prompt_text, True, encoded_image), True

    prompt_text = VisualAccuracyTemplate.generate_html_prompt(
        user_input, model_response, html_text
    )
    return prompt_text, False


# ---------------------------------------------------------------------------
# Main metric function
# ---------------------------------------------------------------------------

def measure_visual_accuracy(
    user_input: str,
    model_response: str,
    model: Any,
    image_url: Optional[str] = None,
    image_path: Optional[str] = None,
    conversation_context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Measure visual accuracy of the model response against a reference image or HTML page.

    Args:
        user_input: The user's original request.
        model_response: The AI model's text response.
        model: The LangChain model instance to use for evaluation.
        image_url: URL to download the reference image or HTML page from.
        image_path: Local path to the reference image (alternative to image_url).
        conversation_context: Optional conversation history (unused, kept for signature compat).

    Returns:
        Dict with score, reason, verdicts, and opinions.
    """
    _ = conversation_context

    # Resolve visual source (image file or HTML text)
    local_file_path, html_text, downloaded = _resolve_visual_source(image_url, image_path)

    if not local_file_path and not html_text:
        logger.warning(
            "Visual accuracy evaluation skipped: no valid image_path or image_url provided."
        )
        return {
            "score": None,
            "reason": "No image or HTML content provided for visual accuracy evaluation.",
            "verdicts": [],
            "opinions": [],
        }

    try:
        # Build payload (multimodal for images, text-only for HTML)
        payload, _ = _build_payload(user_input, model_response, local_file_path, html_text)
        if payload is None:
            return {
                "score": None,
                "reason": f"Failed to encode image at {local_file_path}.",
                "verdicts": [],
                "opinions": [],
            }

        # Single-shot LLM call — directly returns score, verdict, reason
        response = model.with_structured_output(VisualAccuracyResponse).invoke(payload)

        score = _coerce_score(response.score)
        verdict = (
            response.verdict
            if response.verdict in ("accurate", "partial", "inaccurate")
            else _score_to_verdict(score)
        )
        reason = extract_reason_field(
            response,
            fallback=f"Visual accuracy score: {score:.2f}.",
            field_name="reason",
        )

        return {
            "score": score,
            "reason": reason,
            "verdict": verdict,
            "verdicts": [
                {"claim": "visual_accuracy", "verdict": verdict, "reason": reason}
            ],
            "opinions": [],
        }

    except Exception:
        logger.exception("Visual accuracy evaluation failed")
        return {
            "score": 0.0,
            "reason": "Visual accuracy evaluation failed due to an internal error.",
            "verdict": "inaccurate",
            "verdicts": [],
            "opinions": [],
        }
    finally:
        if downloaded and local_file_path and os.path.exists(local_file_path):
            try:
                os.unlink(local_file_path)
            except OSError:
                pass


def _coerce_score(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _score_to_verdict(score: float) -> str:
    if score >= 0.8:
        return "accurate"
    if score >= 0.4:
        return "partial"
    return "inaccurate"

"""Pluggable artifact/upload storage.

STORAGE_BACKEND=local  → files stay on the filesystem (data/artifacts, data/uploads)
STORAGE_BACKEND=s3     → files go to an S3-compatible bucket (Cloudflare R2 / AWS S3)

Stored references ("URIs") are what the DB keeps in image_path/attachments:
- local backend: an absolute filesystem path
- s3 backend:    "s3://<bucket>/<key>"

`resolve_display_url` turns a URI into something st.image can render, and
`resolve_for_metric` returns the right kwargs for visual_accuracy (a local
path, or a presigned URL the metric downloads).
"""

from __future__ import annotations

import logging
import mimetypes
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from rai.core import config

logger = logging.getLogger(__name__)

STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local").strip().lower()
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "").strip()
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "").strip()
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "").strip()
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "rai").strip()
S3_REGION = os.getenv("S3_REGION", "auto").strip()

PRESIGNED_URL_TTL_SECONDS = 3600


def is_s3_backend() -> bool:
    return STORAGE_BACKEND == "s3"


@lru_cache(maxsize=1)
def _s3_client() -> Any:
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL or None,
        aws_access_key_id=S3_ACCESS_KEY_ID or None,
        aws_secret_access_key=S3_SECRET_ACCESS_KEY or None,
        region_name=S3_REGION or None,
    )


def _split_s3_uri(uri: str) -> tuple[str, str]:
    without_scheme = uri[len("s3://"):]
    bucket, _, key = without_scheme.partition("/")
    return bucket, key


def save_bytes(data: bytes, key: str, subdir: str = "artifacts") -> str:
    """Persist bytes; returns the storage URI to keep in the DB."""
    if is_s3_backend():
        object_key = f"{subdir}/{key}"
        content_type = mimetypes.guess_type(key)[0] or "application/octet-stream"
        try:
            _s3_client().put_object(
                Bucket=S3_BUCKET_NAME, Key=object_key, Body=data,
                ContentType=content_type,
            )
            return f"s3://{S3_BUCKET_NAME}/{object_key}"
        except Exception as exc:
            logger.error("S3 upload failed (%s); falling back to local file: %s", key, exc)

    base = config.ARTIFACTS_DIR if subdir == "artifacts" else config.UPLOADS_DIR
    base.mkdir(parents=True, exist_ok=True)
    path = base / key
    path.write_bytes(data)
    return str(path)


def save_local_file(local_path: str, subdir: str = "artifacts") -> str:
    """Move an already-written local file into storage; returns the URI."""
    path = Path(local_path)
    if not is_s3_backend():
        return str(path)
    uri = save_bytes(path.read_bytes(), path.name, subdir=subdir)
    if uri.startswith("s3://"):
        try:
            path.unlink()
        except OSError:
            pass
    return uri


def resolve_display_url(uri: Optional[str]) -> Optional[str]:
    """Something st.image can render: a local path or a presigned URL."""
    if not uri:
        return None
    if uri.startswith("s3://"):
        bucket, key = _split_s3_uri(uri)
        try:
            return _s3_client().generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=PRESIGNED_URL_TTL_SECONDS,
            )
        except Exception as exc:
            logger.error("Presigned URL generation failed for %s: %s", uri, exc)
            return None
    return uri


def exists(uri: Optional[str]) -> bool:
    if not uri:
        return False
    if uri.startswith("s3://"):
        bucket, key = _split_s3_uri(uri)
        try:
            _s3_client().head_object(Bucket=bucket, Key=key)
            return True
        except Exception:
            return False
    return Path(uri).exists()


def resolve_for_metric(uri: Optional[str]) -> Dict[str, Optional[str]]:
    """kwargs for visual_accuracy: local file -> image_path, S3 -> image_url."""
    if not uri:
        return {"image_path": None, "image_url": None}
    if uri.startswith("s3://"):
        return {"image_path": None, "image_url": resolve_display_url(uri)}
    return {"image_path": uri, "image_url": None}

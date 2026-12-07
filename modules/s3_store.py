# modules/s3_store.py
"""
S3 copies of notebook files, at users/<verified email>/<notebook id>/<filename>.

  AIVA_S3_BUCKET  bucket name. Unset turns this off.
  AIVA_S3_REGION  bucket region.

Credentials come from boto3's default chain (the server's instance role).
Functions raise S3Error on failure; with no bucket set they do nothing.
"""

import functools
import logging
import mimetypes
import os

logger = logging.getLogger(__name__)


class S3Error(Exception):
    pass


def _bucket() -> str:
    return os.environ.get("AIVA_S3_BUCKET", "").strip()


@functools.lru_cache(maxsize=1)
def _client():
    import boto3
    from botocore.config import Config
    return boto3.client(
        "s3",
        region_name=os.environ.get("AIVA_S3_REGION", "").strip() or None,
        config=Config(connect_timeout=5, read_timeout=30, retries={"max_attempts": 2}),
    )


def _prefix(email: str, notebook_id: str) -> str:
    email = (email or "").strip().lower()
    if not email or not notebook_id or "/" in email or "/" in notebook_id:
        raise S3Error("No verified email or notebook for the S3 key")
    return f"users/{email}/{notebook_id}/"


def _guarded(fn):
    @functools.wraps(fn)
    def wrapper(*args):
        if not _bucket():
            return
        try:
            fn(*args)
        except Exception as e:
            logger.error("S3 %s failed: %s", fn.__name__, e)
            raise S3Error(str(e)) from e
    return wrapper


@_guarded
def put(email: str, notebook_id: str, filename: str, data: bytes) -> None:
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    _client().put_object(Bucket=_bucket(), Key=_prefix(email, notebook_id) + filename, Body=data, ContentType=ctype)


@_guarded
def delete(email: str, notebook_id: str, filename: str) -> None:
    _client().delete_object(Bucket=_bucket(), Key=_prefix(email, notebook_id) + filename)


@_guarded
def delete_notebook(email: str, notebook_id: str) -> None:
    pages = _client().get_paginator("list_objects_v2").paginate(
        Bucket=_bucket(), Prefix=_prefix(email, notebook_id))
    for page in pages:
        for obj in page.get("Contents", []):
            _client().delete_object(Bucket=_bucket(), Key=obj["Key"])

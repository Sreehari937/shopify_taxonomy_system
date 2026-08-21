"""
Resilient product-image handling.

Every function here is written so that *any* failure (network timeout, 404,
truncated download, corrupt/undecodable file, unsupported format, oversized
file) degrades to "no image signal" rather than raising -- the caller
(`tasks.py`) always gets a usable result object and the batch keeps moving.
This directly answers requirement #11 / candidate question #8.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from io import BytesIO

import requests

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10MB guard against decompression bombs / huge files
REQUEST_TIMEOUT_SECONDS = 6
MAX_IMAGES_PER_PRODUCT = 3  # cap embedding work; extra images are marked SKIPPED, not fetched
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


@dataclass
class ImageFetchResult:
    ok: bool
    status: str          # matches ProductImage.FetchStatus values
    error: str = ""
    image_bytes: bytes | None = None


def fetch_image(url: str) -> ImageFetchResult:
    """Download a single image URL defensively. Never raises."""
    try:
        response = requests.get(
            url, timeout=REQUEST_TIMEOUT_SECONDS, stream=True,
            headers={"User-Agent": "shopify-taxonomy-classifier/1.0"},
        )
    except requests.exceptions.Timeout:
        return ImageFetchResult(ok=False, status="UNREACHABLE", error="Timed out")
    except requests.exceptions.RequestException as exc:
        return ImageFetchResult(ok=False, status="UNREACHABLE", error=str(exc)[:500])

    if response.status_code != 200:
        return ImageFetchResult(ok=False, status="UNREACHABLE", error=f"HTTP {response.status_code}")

    content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        return ImageFetchResult(ok=False, status="INVALID", error=f"Unsupported content-type: {content_type}")

    buf = BytesIO()
    downloaded = 0
    try:
        for chunk in response.iter_content(chunk_size=64 * 1024):
            downloaded += len(chunk)
            if downloaded > MAX_IMAGE_BYTES:
                return ImageFetchResult(ok=False, status="INVALID", error="Exceeded max image size")
            buf.write(chunk)
    except requests.exceptions.RequestException as exc:
        return ImageFetchResult(ok=False, status="UNREACHABLE", error=f"Stream interrupted: {exc}"[:500])

    raw = buf.getvalue()
    if not _looks_like_image(raw):
        return ImageFetchResult(ok=False, status="INVALID", error="Content failed image decode check")

    return ImageFetchResult(ok=True, status="OK", image_bytes=raw)


def _looks_like_image(raw: bytes) -> bool:
    """Cheap decode check using Pillow; isolated so a corrupt/truncated file
    can never propagate an exception up into the batch pipeline."""
    try:
        from PIL import Image
        with Image.open(BytesIO(raw)) as img:
            img.verify()
        return True
    except Exception:  # noqa: BLE001 - deliberately broad: any decode failure -> not an image
        return False


def embed_image(image_bytes: bytes) -> "list[float] | None":
    """Produce an embedding vector for a validated image, using CLIP's
    image tower (see `clip_embedder.py`).

    Returns None on ANY failure -- missing dependency, no route to
    huggingface.co, corrupt image the earlier `_looks_like_image` check let
    through, OOM, whatever -- which callers already treat as "no image
    signal, fall back to text-only". This keeps the resilience path and the
    "model not available" path identical, exactly as documented below.

    HONESTY NOTE: the real CLIP forward pass has not been exercised in the
    sandbox this was developed in (no route to huggingface.co there). The
    plumbing and error handling are tested with a monkeypatched fake model
    (see test_clip_embedder.py); the actual model weights need verifying on
    a machine with real internet access -- see prototype/smoke_test_clip.py.
    """
    try:
        from taxonomy.classification.clip_embedder import ClipEmbedder
        embedder = _get_shared_clip_embedder()
        vector = embedder.embed_image_bytes(image_bytes)
        return vector.tolist() if vector is not None else None
    except Exception:  # noqa: BLE001
        logger.exception("Image embedding failed; falling back to text-only classification.")
        return None


_shared_clip_embedder = None


def _get_shared_clip_embedder():
    """Process-local singleton, mirroring `tasks.get_category_index()` --
    the ~600MB CLIP model should load once per worker, not once per image."""
    global _shared_clip_embedder
    if _shared_clip_embedder is None:
        from taxonomy.classification.clip_embedder import ClipEmbedder
        _shared_clip_embedder = ClipEmbedder()
    return _shared_clip_embedder

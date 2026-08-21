"""
CLIP-based image embedding, for the image half of classification
(candidate question #3 / requirement #4).

Mirrors `embedder.SentenceTransformerEmbedder`'s pattern deliberately: a
lazy, thread-safe singleton model load (so the ~600MB weights are loaded
once per worker process, not once per product), and every public function
degrades to `None` on failure rather than raising -- consistent with
`image_handler.py`'s "any failure -> no image signal" contract.

WHY CLIP AND NOT A SEPARATE VISION CLASSIFIER: CLIP has a joint text/image
embedding space, so a category's *name* can be embedded with CLIP's own
text tower and compared directly against a product photo's image-tower
embedding -- no separate vision-classifier training pipeline, no labelled
image dataset, and it extends to Shopify's ~14,600 categories the same way
the text path does (retrieval over an index, not a trained N-way head).
This is the same reasoning already written up in ANSWERS.md Q3/Q1.

HONESTY NOTE ON WHAT'S VERIFIED WHERE: this module was written and its
logic tested (see test_clip_embedder.py) using a monkeypatched fake model,
because this development sandbox has no route to huggingface.co (same
constraint documented for the sentence-transformers hybrid backend).
The real CLIP forward pass -- actual model weights, actual image
semantics -- has NOT been exercised end to end here. It needs to be run
once on a machine with real internet access, exactly like the semantic
hybrid backend was. See `prototype/smoke_test_clip.py` for that check.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"

# CLIP zero-shot accuracy is measurably better with a templated prompt than
# a bare category name -- this is the "a photo of a {}" trick from the
# original CLIP paper (Radford et al. 2021, section on prompt engineering),
# not something invented for this project.
TEXT_PROMPT_TEMPLATE = "a photo of {article} {name}"


def _article_for(name: str) -> str:
    return "an" if name[:1].lower() in "aeiou" else "a"


class ClipEmbedder:
    """Lazy-loaded CLIP model wrapping both towers. Not a `BaseEmbedder`
    subclass (the text-index `CategoryIndex` interface assumes a single
    modality in and out); used directly by `ImageCategoryIndex` instead.
    """

    def __init__(self, model_name: str = DEFAULT_CLIP_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._lock = threading.Lock()
        self._load_failed = False

    def _get_model(self):
        if self._model is None and not self._load_failed:
            with self._lock:
                if self._model is None and not self._load_failed:
                    try:
                        from transformers import CLIPModel, CLIPProcessor  # local import: optional dep
                        self._model = CLIPModel.from_pretrained(self.model_name)
                        self._processor = CLIPProcessor.from_pretrained(self.model_name)
                        self._model.eval()
                    except Exception:
                        # Permanent for this process, mirroring HybridEmbedder's
                        # _semantic_ok() pattern: don't retry a slow network
                        # failure on every single product.
                        self._load_failed = True
                        logger.warning(
                            "CLIP model unavailable (%s); image classification "
                            "will return None for the rest of this process.",
                            self.model_name, exc_info=True,
                        )
        return self._model, self._processor

    def embed_texts(self, names: list[str]) -> np.ndarray | None:
        """Embed category names with CLIP's text tower, templated per the
        original paper's prompting recipe. L2-normalized so cosine
        similarity against image embeddings is a plain dot product."""
        model, processor = self._get_model()
        if model is None:
            return None
        try:
            import torch
            prompts = [TEXT_PROMPT_TEMPLATE.format(article=_article_for(n), name=n) for n in names]
            inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                features = model.get_text_features(**inputs)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            return features.cpu().numpy()
        except Exception:
            logger.exception("CLIP text embedding failed for a batch of %d categories.", len(names))
            return None

    def embed_image_bytes(self, image_bytes: bytes) -> np.ndarray | None:
        """Embed one already-validated image with CLIP's image tower.
        Returns a single L2-normalized vector, or None on any failure
        (unsupported mode, decode error, OOM, model unavailable -- all
        collapse to the same 'no image signal' outcome per image_handler.py's
        contract)."""
        model, processor = self._get_model()
        if model is None:
            return None
        try:
            import torch
            from io import BytesIO
            from PIL import Image
            with Image.open(BytesIO(image_bytes)) as img:
                img = img.convert("RGB")  # CLIP expects 3-channel input; guards against P/L/RGBA modes
                inputs = processor(images=img, return_tensors="pt")
                with torch.no_grad():
                    features = model.get_image_features(**inputs)
                features = features / features.norm(p=2, dim=-1, keepdim=True)
                return features.cpu().numpy()[0]
        except Exception:
            logger.exception("CLIP image embedding failed; falling back to no image signal.")
            return None

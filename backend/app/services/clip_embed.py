"""CLIP image / text embeddings: text search, near-duplicates, label suggestion,
"label this one next".

Model: CLIP ViT-B/32 (Radford et al., "Learning Transferable Visual Models From
Natural Language Supervision", ICML 2021; OpenAI `clip` package, MIT licence).
The same weights file is already baked into the Docker image for YOLO-World's
text encoder, so no new dependency or download.

CLIP maps an image and a sentence into the same 512-d space; their cosine
similarity says how well the text describes the image. That works for any kind
of image, so it keeps the tool general-purpose.

Image embeddings are cached on disk per project
(/data/models/projects/<id>/clip/<image id>_<file version>.npy, 2 KB each) and
removed with the project.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)

MODEL_NAME = "ViT-B-32.pt"
BATCH = 16


class ClipService:
    def __init__(self) -> None:
        self._model = None
        self._preprocess = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            import clip

            from app.services.ai_runtime import configure_runtime

            configure_runtime()
            path = get_settings().builtin_models_dir / "clip" / MODEL_NAME
            name = str(path) if path.exists() else "ViT-B/32"  # outside Docker: clip downloads it
            self._model, self._preprocess = clip.load(name, device="cpu", jit=False)
            self._model.eval()
            logger.info("Loaded CLIP %s", name)
        return self._model, self._preprocess

    def embed_pil(self, images: list) -> np.ndarray:
        """L2-normalised embeddings (N, 512) of PIL images."""
        import torch

        if not images:
            return np.zeros((0, 512), dtype=np.float32)
        with self._lock:
            model, pre = self._load()
            out = []
            with torch.no_grad():
                for i in range(0, len(images), BATCH):
                    x = torch.stack([pre(im.convert("RGB")) for im in images[i:i + BATCH]])
                    out.append(model.encode_image(x).float())
            e = torch.cat(out)
            return (e / e.norm(dim=-1, keepdim=True)).numpy()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """L2-normalised embeddings (N, 512) of sentences."""
        import clip
        import torch

        with self._lock:
            model, _ = self._load()
            with torch.no_grad():
                e = model.encode_text(clip.tokenize(texts, truncate=True)).float()
            return (e / e.norm(dim=-1, keepdim=True)).numpy()


_service: ClipService | None = None


def get_clip() -> ClipService:
    global _service
    if _service is None:
        _service = ClipService()
    return _service


def text_prompts(name: str, synonyms: list[str] | None = None) -> list[str]:
    return [f"a photo of {n}." for n in [name, *(synonyms or [])] if n.strip()]


def label_text_embeddings(clip_svc, labels: list[tuple[str, list[str]]]) -> np.ndarray:
    """One embedding per label: mean of its name and synonyms ("a photo of X."), normalised."""
    out = []
    for name, syn in labels:
        e = clip_svc.embed_texts(text_prompts(name, syn)).mean(0)
        out.append(e / np.linalg.norm(e))
    return np.stack(out) if out else np.zeros((0, 512), dtype=np.float32)


def crop(img, box: tuple[float, float, float, float], pad: float = 0.1):
    """PIL crop of box (x, y, w, h) with a little context around it."""
    x, y, w, h = box
    W, H = img.size
    px, py = pad * w, pad * h
    l, t = max(0, int(x - px)), max(0, int(y - py))
    r, b = min(W, int(np.ceil(x + w + px))), min(H, int(np.ceil(y + h + py)))
    return img.crop((l, t, max(r, l + 1), max(b, t + 1)))


# ---------- per-image cache ----------

def _cache_dir(project_id: int) -> Path:
    return get_settings().models_dir / "projects" / str(project_id) / "clip"


def image_embeddings(project_id: int, images: list[tuple[int, str, Path]], clip_svc=None) -> np.ndarray:
    """Embeddings (N, 512) of (image id, file version, path), computed once and cached."""
    from PIL import Image as PILImage

    clip_svc = clip_svc or get_clip()
    d = _cache_dir(project_id)
    out: list[np.ndarray | None] = []
    todo = []
    for k, (iid, ver, path) in enumerate(images):
        f = d / f"{iid}_{ver}.npy"
        if f.exists():
            out.append(np.load(f))
        else:
            out.append(None)
            todo.append((k, iid, ver, path))
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        pics = []
        for _, _, _, path in chunk:
            with PILImage.open(path) as im:
                im.draft("RGB", (448, 448))  # JPEG: decode at reduced size (CLIP uses 224 px)
                pics.append(im.convert("RGB"))
        emb = clip_svc.embed_pil(pics)
        d.mkdir(parents=True, exist_ok=True)
        for (k, iid, ver, _), e in zip(chunk, emb):
            np.save(d / f"{iid}_{ver}.npy", e.astype(np.float32))
            out[k] = e
    return np.stack(out).astype(np.float32) if out else np.zeros((0, 512), dtype=np.float32)

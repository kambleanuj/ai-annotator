"""Shared AI plumbing: where model weights come from, which device to use,
and PyTorch / Ultralytics settings. Used by every model service."""

import logging
import os
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)
_configured = False


def configure_runtime() -> None:
    """One-time setup, called before the first model is loaded."""
    global _configured
    if _configured:
        return
    # Never pip-install packages at runtime (Ultralytics' default "AutoUpdate"):
    # the server must behave the same offline and must not change its own
    # environment. Also set in the Dockerfile so it applies before any import.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    from ultralytics import settings as ultralytics_settings

    # Privacy: Ultralytics sends anonymous usage analytics unless disabled.
    ultralytics_settings.update({"sync": False})
    # Ultralytics sets PyTorch to 1 thread on import (a training default). For
    # interactive inference we want all cores: measured embedding time on a
    # 12-core CPU drops from ~1.0 s to ~0.7 s (eval/results/sam_speed.csv).
    threads = get_settings().torch_threads or os.cpu_count() or 1
    torch.set_num_threads(threads)
    logger.info("PyTorch %s using %d CPU thread(s)", torch.__version__, threads)
    _configured = True


def pick_device() -> str:
    wanted = get_settings().ai_device
    if wanted != "auto":
        return wanted
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def resolve_weights(name: str) -> Path:
    """Path to a weights file: baked into the image if present, otherwise in the
    persistent models volume (downloaded there once by Ultralytics)."""
    s = get_settings()
    builtin = s.builtin_models_dir / name
    if builtin.exists():
        return builtin
    target = s.models_dir / name
    if not target.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        logger.info("Downloading %s to %s (first use)", name, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(str(target))
    if not target.exists():
        raise FileNotFoundError(f"Model weights '{name}' not found and could not be downloaded.")
    return target

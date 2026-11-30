"""Where image files live on disk.

Layout (under DATA_DIR/media):

    project_<id>/
        originals/<uuid>.<ext>   exact uploaded bytes
        working/<uuid>.png|jpg   normalized copy (only when needed)
        thumbs/<uuid>.webp       thumbnails

Files are named by random UUIDs, never by the user's filename, so names can't
collide or escape the folder (no path traversal).
"""

import shutil
from pathlib import Path

from app.config import get_settings
from app.models.image import Image


def project_dir(project_id: int) -> Path:
    return get_settings().media_dir / f"project_{project_id}"


def originals_dir(project_id: int) -> Path:
    return project_dir(project_id) / "originals"


def working_dir(project_id: int) -> Path:
    return project_dir(project_id) / "working"


def thumbs_dir(project_id: int) -> Path:
    return project_dir(project_id) / "thumbs"


def ensure_project_dirs(project_id: int) -> None:
    for d in (originals_dir(project_id), working_dir(project_id), thumbs_dir(project_id)):
        d.mkdir(parents=True, exist_ok=True)


def original_path(image: Image) -> Path:
    return originals_dir(image.project_id) / image.original_file


def working_path(image: Image) -> Path:
    """The image every annotation refers to (falls back to the original)."""
    if image.working_file:
        return working_dir(image.project_id) / image.working_file
    return original_path(image)


def thumb_path(image: Image) -> Path:
    return thumbs_dir(image.project_id) / image.thumb_file


def delete_image_files(image: Image) -> None:
    """Remove every file belonging to one image (missing files are ignored)."""
    paths = [original_path(image), thumb_path(image)]
    if image.working_file:
        paths.append(working_dir(image.project_id) / image.working_file)
    for p in paths:
        p.unlink(missing_ok=True)


def delete_project_files(project_id: int) -> None:
    shutil.rmtree(project_dir(project_id), ignore_errors=True)

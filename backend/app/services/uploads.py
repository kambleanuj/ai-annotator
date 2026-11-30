"""Store uploaded files (single images or .zip archives) as Image rows + files.

Every file gets its own result entry (created / duplicate / error) so the UI can
tell the user exactly what happened to each file, and one bad file never
breaks the rest of the upload.
"""

import hashlib
import logging
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.image import Image
from app.services import storage
from app.services.image_processing import (
    EXTENSION_BY_FORMAT,
    InvalidImageError,
    encode_thumbnail,
    encode_working,
    process_image,
)

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MB per image
MAX_ZIP_ENTRIES = 5000
MAX_ZIP_TOTAL_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB uncompressed (zip-bomb guard)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass
class FileResult:
    filename: str
    status: str  # "created" | "duplicate" | "error"
    image_id: int | None = None
    message: str | None = None


@dataclass
class UploadReport:
    results: list[FileResult] = field(default_factory=list)

    def add(self, r: FileResult) -> None:
        self.results.append(r)


def is_zip(filename: str, fileobj: BinaryIO) -> bool:
    """Zip by extension or by its magic bytes ("PK\\x03\\x04")."""
    head = fileobj.read(4)
    fileobj.seek(0)
    return filename.lower().endswith(".zip") or head == b"PK\x03\x04"


def _iter_zip_images(fileobj: BinaryIO, report: UploadReport, zip_name: str):
    """Yield (name, bytes) for image entries in a zip, skipping junk safely.

    The zip is read straight from FastAPI's temporary upload file, so a large
    archive is never loaded into memory as a whole; only one image at a time.
    """
    try:
        zf = zipfile.ZipFile(fileobj)
    except zipfile.BadZipFile:
        report.add(FileResult(zip_name, "error", message="Not a valid zip archive."))
        return

    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_ZIP_ENTRIES:
            report.add(FileResult(zip_name, "error", message=f"Zip has more than {MAX_ZIP_ENTRIES} files."))
            return
        if sum(i.file_size for i in infos) > MAX_ZIP_TOTAL_BYTES:
            report.add(FileResult(zip_name, "error", message="Zip is too large when extracted."))
            return

        for info in infos:
            path = PurePosixPath(info.filename)
            # Skip macOS metadata and hidden files (e.g. "__MACOSX/", "._img.jpg", ".DS_Store").
            if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
                continue
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                report.add(FileResult(info.filename, "error", message="Skipped: not an image file."))
                continue
            if info.file_size > MAX_FILE_BYTES:
                report.add(FileResult(info.filename, "error", message="File is larger than 100 MB."))
                continue
            # We only read bytes into memory; nothing is extracted to disk by
            # name, so malicious paths like "../../etc" are harmless.
            yield path.name, zf.read(info)


def store_one(db: Session, project_id: int, filename: str, data: bytes) -> FileResult:
    """Validate, process and save one image. Commits on success."""
    if len(data) > MAX_FILE_BYTES:
        return FileResult(filename, "error", message="File is larger than 100 MB.")

    sha = hashlib.sha256(data).hexdigest()
    existing = db.scalar(select(Image.id).where(Image.project_id == project_id, Image.sha256 == sha))
    if existing is not None:
        return FileResult(filename, "duplicate", image_id=existing, message="Already in this project.")

    try:
        processed = process_image(data)
    except InvalidImageError as e:
        return FileResult(filename, "error", message=str(e))

    storage.ensure_project_dirs(project_id)
    stem = uuid.uuid4().hex
    original_file = f"{stem}.{EXTENSION_BY_FORMAT[processed.format]}"
    thumb_file = f"{stem}.webp"
    working_file = None

    written = []
    try:
        p = storage.originals_dir(project_id) / original_file
        p.write_bytes(data)
        written.append(p)

        if processed.needs_working_copy:
            wbytes, ext = encode_working(processed.working, processed.format)
            working_file = f"{stem}.{ext}"
            p = storage.working_dir(project_id) / working_file
            p.write_bytes(wbytes)
            written.append(p)

        p = storage.thumbs_dir(project_id) / thumb_file
        p.write_bytes(encode_thumbnail(processed.thumbnail))
        written.append(p)

        image = Image(
            project_id=project_id,
            original_filename=filename[:255],
            original_file=original_file,
            working_file=working_file,
            thumb_file=thumb_file,
            sha256=sha,
            file_size=len(data),
            width=processed.width,
            height=processed.height,
            original_format=processed.format,
            original_mode=processed.mode,
            exif_orientation=processed.orientation,
        )
        db.add(image)
        db.commit()
    except IntegrityError:
        # Same file uploaded concurrently: treat as duplicate, clean up our files.
        db.rollback()
        for f in written:
            f.unlink(missing_ok=True)
        return FileResult(filename, "duplicate", message="Already in this project.")
    except Exception:
        db.rollback()
        for f in written:
            f.unlink(missing_ok=True)
        logger.exception("Failed to store %s", filename)
        return FileResult(filename, "error", message="Server error while saving this file.")

    return FileResult(filename, "created", image_id=image.id)


def handle_upload(db: Session, project_id: int, files: list[tuple[str, BinaryIO]]) -> UploadReport:
    """Store a batch of uploaded files (name, file object); .zip files are expanded."""
    report = UploadReport()
    for filename, fileobj in files:
        if is_zip(filename, fileobj):
            for inner_name, inner_data in _iter_zip_images(fileobj, report, filename):
                report.add(store_one(db, project_id, inner_name, inner_data))
        else:
            # Read at most one byte over the limit, enough to detect "too large".
            report.add(store_one(db, project_id, filename, fileobj.read(MAX_FILE_BYTES + 1)))
    return report

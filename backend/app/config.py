"""Application settings, read from environment variables.

All configuration lives here so the rest of the code never reads `os.environ`
directly. Values come from the environment (set by docker-compose.yml) and fall
back to the defaults below, which are suitable for local development.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings object. Field names map to upper-case env vars."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # SQLAlchemy URL. psycopg 3 driver is selected with "postgresql+psycopg".
    database_url: str = "postgresql+psycopg://annotator:annotator@localhost:5432/annotator"

    # Root folder for everything stored on disk (uploaded images, thumbnails,
    # cached SAM embeddings, model weights). In Docker this is a named volume.
    data_dir: Path = Path("./data")

    log_level: str = "info"

    # ---- AI models ----
    # SAM-family model for click-to-segment. Any SAM / SAM 2 / SAM 2.1 weights
    # Ultralytics knows, e.g. mobile_sam.pt, sam2.1_t.pt, sam2.1_s.pt, sam2.1_b.pt.
    sam_model: str = "sam2.1_t.pt"
    # "auto" = CUDA GPU if available, else CPU. Or force "cpu" / "cuda" / "cuda:1".
    ai_device: str = "auto"
    # CPU threads for PyTorch (0 = all cores). Ultralytics defaults to 1 for training.
    torch_threads: int = 0
    # How many image embeddings to keep in memory (~17 MB each for SAM 2.1).
    sam_cache_size: int = 12
    # Open-vocabulary detector for auto-label: YOLO-World v2 (yolov8s-worldv2.pt,
    # default, baked in) or YOLOE (e.g. yoloe-26s-seg.pt, also predicts masks).
    detector_model: str = "yolov8s-worldv2.pt"
    # Detector input size (larger finds smaller objects, but is slower).
    detector_imgsz: int = 640
    # "Find more like this" (visual examples): a YOLOE model, loaded on first use.
    # Only its visual-prompt encoder is used, so no extra text encoder is downloaded.
    examples_model: str = "yoloe-26s-seg.pt"
    # Load models when the server starts (tests turn this off and use a fake).
    ai_load_on_startup: bool = True
    # Weights baked into the Docker image at build time (works offline).
    builtin_models_dir: Path = Path("/opt/models")

    @property
    def media_dir(self) -> Path:
        """Uploaded originals and generated thumbnails."""
        return self.data_dir / "media"

    @property
    def models_dir(self) -> Path:
        """Downloaded model weights (persisted so the app works offline)."""
        return self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (env is read only once)."""
    return Settings()

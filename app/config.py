"""Настройки через переменные окружения (все имеют разумные значения по умолчанию)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


MODELS_DIR = Path(os.environ.get("FS_MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("FS_DATA_DIR", ROOT / "data"))
# auto | cuda | cpu
DEVICE = os.environ.get("FS_DEVICE", "auto").lower()
API_TOKEN = os.environ.get("FS_API_TOKEN", "").strip()
MAX_UPLOAD_MB = _int("FS_MAX_UPLOAD_MB", 200)       # видео
MAX_FACE_MB = _int("FS_MAX_FACE_MB", 15)            # фото
MAX_DURATION_S = _int("FS_MAX_DURATION_S", 120)     # длина видео
MAX_SIDE = _int("FS_MAX_SIDE", 1920)                # видео больше уменьшается до этой стороны
MAX_QUEUE = _int("FS_MAX_QUEUE", 10)                # задач в очереди
JOB_TTL_S = _int("FS_JOB_TTL_S", 3600)              # через сколько удалять файлы задачи
CLEANUP_EVERY_S = _int("FS_CLEANUP_EVERY_S", 60)
DET_SIZE = _int("FS_DET_SIZE", 640)

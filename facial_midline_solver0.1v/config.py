from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
PREVIEW_SIZE = (520, 520)

# Official MediaPipe model endpoint. See README for setup.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

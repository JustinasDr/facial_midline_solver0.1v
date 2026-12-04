from __future__ import annotations

from urllib.request import urlretrieve

from config import MODEL_DIR, MODEL_PATH, MODEL_URL


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe Face Landmarker model to {MODEL_PATH} ...")
    urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model download complete.")


if __name__ == "__main__":
    main()

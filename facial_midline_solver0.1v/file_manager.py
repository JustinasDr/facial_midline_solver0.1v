from __future__ import annotations

from pathlib import Path
from tkinter import filedialog

import cv2
import numpy as np

from config import SUPPORTED_EXTENSIONS


def choose_input_image() -> Path | None:
    path = filedialog.askopenfilename(
        title="Select facial photograph",
        filetypes=[
            ("Supported images", "*.jpg *.jpeg *.png *.bmp"),
            ("JPEG", "*.jpg *.jpeg"),
            ("PNG", "*.png"),
            ("Bitmap", "*.bmp"),
            ("All files", "*.*"),
        ],
    )
    return Path(path) if path else None


def choose_output_directory() -> Path | None:
    path = filedialog.askdirectory(title="Select output directory")
    return Path(path) if path else None


def validate_image_path(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported image type. Supported: {supported}")


def read_image(path: Path) -> np.ndarray:
    validate_image_path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV could not read the selected image.")
    return image


def save_image(image: np.ndarray, directory: Path, source_path: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    suffix = source_path.suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".png"

    output_path = directory / f"{source_path.stem}_processed{suffix}"
    ok = cv2.imwrite(str(output_path), image)
    if not ok:
        raise OSError(f"Failed to save image to {output_path}")
    return output_path

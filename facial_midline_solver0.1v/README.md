# Facial Midline Solver for QC Team

A Python 3.12+ desktop application that uses **MediaPipe Tasks Vision**, OpenCV, NumPy, Pillow, and CustomTkinter to detect facial landmarks, estimate the facial midline, correct head roll, validate the result, preview it, and save the aligned image.

## Project structure

```text
facial_midline_solver/
├── main.py
├── gui.py
├── image_processor.py
├── file_manager.py
├── config.py
├── download_model.py
├── requirements.txt
├── models/
├── output/
└── assets/
```

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Download the official MediaPipe Face Landmarker task model:

```bash
python download_model.py
```

This places the model at:

```text
models/face_landmarker.task
```

You can also download it manually from the official MediaPipe model endpoint configured in `config.py` and place it at that path.

## Run

```bash
python main.py
```

## Workflow

1. Click **Upload Image** and choose JPG, JPEG, PNG, or BMP.
2. Confirm the original image appears in the left preview.
3. Click **Process Image**.
4. The application detects at least 468 face landmarks with the modern `mp.tasks` Face Landmarker API.
5. It extracts a set of central facial landmarks and estimates the dominant facial midline using PCA.
6. It tests both possible rotation signs and keeps the rotation whose re-detected midline is closest to vertical.
7. It performs a final validation pass and reports the residual roll angle in the status bar.
8. It draws the fitted facial midline in navy blue, the central midline landmarks in neon green, and the facial contour in neon green. Line thicknesses and landmark sizes scale with the processed image resolution.
9. Click **Save Output**, choose a directory, and save the annotated aligned image as `<original>_processed.jpg` or `.png`.

## Notes

- The processing code is isolated in `image_processor.py` and has no Tkinter dependency.
- The application intentionally does **not** use the legacy `mp.solutions` API.
- One face is processed at a time.
- If no face is detected, the model is missing, an image is unreadable, a dialog is cancelled, or saving fails, the GUI reports the issue without crashing.
- Rotation uses an expanded canvas so the image corners are not cropped; borders are replicated to fill newly exposed areas.
- Diagnostic overlays are drawn only after final alignment, using landmarks re-detected on the aligned image.

## Troubleshooting

If the application says the model is missing, run:

```bash
python download_model.py
```

If `mediapipe` cannot be installed for your exact Python/platform combination, use a Python release supported by the current MediaPipe wheel for your operating system while keeping the code itself unchanged.

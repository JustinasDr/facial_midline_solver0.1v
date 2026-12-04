from __future__ import annotations

from pathlib import Path
import threading

import customtkinter as ctk
import cv2
from PIL import Image
from tkinter import messagebox

from config import MODEL_PATH, PREVIEW_SIZE
from file_manager import (
    choose_input_image,
    choose_output_directory,
    read_image,
    save_image,
)
from image_processor import FaceAlignmentError, FacialMidlineProcessor, ProcessingResult


class FacialMidlineApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Facial Midline Solver")
        self.geometry("1180x760")
        self.minsize(980, 680)

        self.input_path: Path | None = None
        self.input_image = None
        self.processed_image = None
        self._input_preview = None
        self._output_preview = None
        self._processor: FacialMidlineProcessor | None = None

        self.grid_columnconfigure((0, 1), weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_previews()
        self._build_controls()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_header(self) -> None:
        title = ctk.CTkLabel(
            self,
            text="Ordoline midline solver",
            font=ctk.CTkFont(size=28, weight="bold"),
        )
        title.grid(row=0, column=0, columnspan=2, padx=24, pady=(22, 8))

    def _build_previews(self) -> None:
        left = ctk.CTkFrame(self)
        right = ctk.CTkFrame(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(24, 10), pady=12)
        right.grid(row=1, column=1, sticky="nsew", padx=(10, 24), pady=12)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(left, text="Original Image", font=ctk.CTkFont(size=18, weight="bold")).grid(
            row=0, column=0, pady=(14, 8)
        )
        ctk.CTkLabel(right, text="Processed Image", font=ctk.CTkFont(size=18, weight="bold")).grid(
            row=0, column=0, pady=(14, 8)
        )

        self.original_label = ctk.CTkLabel(left, text="Upload an image to begin")
        self.processed_label = ctk.CTkLabel(right, text="Processed result will appear here")
        self.original_label.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        self.processed_label.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

    def _build_controls(self) -> None:
        controls = ctk.CTkFrame(self)
        controls.grid(row=2, column=0, columnspan=2, sticky="ew", padx=24, pady=(0, 22))
        controls.grid_columnconfigure(3, weight=1)

        self.upload_button = ctk.CTkButton(controls, text="Upload Image", command=self.upload_image)
        self.process_button = ctk.CTkButton(
            controls, text="Process Image", command=self.process_image, state="disabled"
        )
        self.save_button = ctk.CTkButton(
            controls, text="Save Output", command=self.save_output, state="disabled"
        )
        self.upload_button.grid(row=0, column=0, padx=(14, 8), pady=14)
        self.process_button.grid(row=0, column=1, padx=8, pady=14)
        self.save_button.grid(row=0, column=2, padx=8, pady=14)

        self.status_label = ctk.CTkLabel(controls, text="Status: Ready", anchor="w")
        self.status_label.grid(row=0, column=3, sticky="ew", padx=16, pady=14)

    def upload_image(self) -> None:
        try:
            path = choose_input_image()
            if path is None:
                self._set_status("Image selection cancelled.")
                return
            image = read_image(path)
        except Exception as exc:
            messagebox.showerror("Image loading error", str(exc))
            self._set_status("Could not load image.")
            return

        self.input_path = path
        self.input_image = image
        self.processed_image = None
        self._show_bgr(image, self.original_label, output=False)
        self.processed_label.configure(image=None, text="Processed result will appear here")
        self.process_button.configure(state="normal")
        self.save_button.configure(state="disabled")
        self._set_status(f"Image loaded: {path.name}")

    def process_image(self) -> None:
        if self.input_image is None:
            return

        self._set_busy(True)
        self._set_status("Processing facial landmarks and alignment...")
        image_copy = self.input_image.copy()
        threading.Thread(
            target=self._process_worker,
            args=(image_copy,),
            daemon=True,
        ).start()

    def _process_worker(self, image) -> None:
        try:
            if self._processor is None:
                self._processor = FacialMidlineProcessor(MODEL_PATH)
            result = self._processor.process(image)
            self.after(0, self._processing_complete, result)
        except (FileNotFoundError, FaceAlignmentError, RuntimeError, ValueError) as exc:
            self.after(0, self._processing_failed, str(exc))
        except Exception as exc:
            self.after(0, self._processing_failed, f"Unexpected processing error: {exc}")

    def _processing_complete(self, result: ProcessingResult) -> None:
        self.processed_image = result.image
        self._show_bgr(result.image, self.processed_label, output=True)
        self.save_button.configure(state="normal")
        self._set_busy(False)
        residual = (
            f"{abs(result.residual_roll_degrees):.2f}°"
            if result.residual_roll_degrees is not None
            else "unavailable"
        )
        self._set_status(
            f"Done. Detected {result.landmark_count} landmarks; "
            f"rotation {result.applied_rotation_degrees:+.2f}°; residual {residual}."
        )

    def _processing_failed(self, message: str) -> None:
        self._set_busy(False)
        self._set_status("Processing failed.")
        messagebox.showerror("Processing error", message)

    def save_output(self) -> None:
        if self.processed_image is None or self.input_path is None:
            return
        try:
            directory = choose_output_directory()
            if directory is None:
                self._set_status("Save cancelled.")
                return
            output_path = save_image(self.processed_image, directory, self.input_path)
        except (OSError, PermissionError, ValueError) as exc:
            messagebox.showerror("Save error", str(exc))
            self._set_status("Save failed.")
            return

        self._set_status(f"Saved: {output_path}")
        messagebox.showinfo("Saved", f"Processed image saved to:\n{output_path}")

    def _show_bgr(self, image, label: ctk.CTkLabel, output: bool) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
        ctk_image = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
        label.configure(image=ctk_image, text="")
        if output:
            self._output_preview = ctk_image
        else:
            self._input_preview = ctk_image

    def _set_busy(self, busy: bool) -> None:
        self.upload_button.configure(state="disabled" if busy else "normal")
        self.process_button.configure(state="disabled" if busy else "normal")
        if busy:
            self.save_button.configure(state="disabled")
        elif self.processed_image is not None:
            self.save_button.configure(state="normal")

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=f"Status: {text}")

    def _on_close(self) -> None:
        if self._processor is not None:
            self._processor.close()
        self.destroy()

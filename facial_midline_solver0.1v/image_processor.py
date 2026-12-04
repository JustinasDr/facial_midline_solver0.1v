from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np


# Stable points close to the anatomical facial center line in the 468-point mesh.
# The fit is intentionally based on multiple points rather than one pair so that
# small local landmark noise has less influence on the estimated head roll.
CENTRAL_LANDMARK_INDICES: tuple[int, ...] = (
    10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 0, 17, 18, 200, 199, 175, 152
)

# Ordered MediaPipe Face Landmarker indices around the outer facial contour.
# Kept locally so the application never depends on the legacy mp.solutions API.
FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# OpenCV uses BGR tuples rather than RGB tuples.
NEON_GREEN_BGR: tuple[int, int, int] = (97, 242, 104)
NAVY_BLUE_BGR: tuple[int, int, int] = (255, 77, 13)


@dataclass(frozen=True)
class ProcessingResult:
    image: np.ndarray
    input_roll_degrees: float
    applied_rotation_degrees: float
    residual_roll_degrees: float | None
    landmark_count: int


class FaceAlignmentError(RuntimeError):
    """Raised when a face cannot be detected or aligned."""


class FacialMidlineProcessor:
    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                "MediaPipe model is missing. Expected: "
                f"{self.model_path}. See README.md for the download command."
            )

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FacialMidlineProcessor":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def process(self, bgr_image: np.ndarray) -> ProcessingResult:
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Input image is empty.")

        landmarks = self._detect_landmarks(bgr_image)
        points = self._central_points(landmarks, bgr_image.shape)
        input_roll = self._estimate_roll(points)

        # Because image coordinates use a downward-positive Y axis, choose the
        # rotation sign by transforming the detected midline and selecting the
        # candidate that is mathematically closest to vertical.
        candidate_a = self._rotate_bound(bgr_image, input_roll)
        candidate_b = self._rotate_bound(bgr_image, -input_roll)
        rotated = self._select_more_vertical(candidate_a, candidate_b)

        applied_rotation = input_roll if rotated is candidate_a else -input_roll

        # Re-detect on the selected aligned image so validation and all output
        # annotations are based on the final image coordinates.
        post_landmarks = self._detect_landmarks(rotated)
        post_points = self._central_points(post_landmarks, rotated.shape)
        residual_roll = self._estimate_roll(post_points)
        annotated = self._draw_alignment_overlay(
            rotated, post_landmarks, post_points
        )

        return ProcessingResult(
            image=annotated,
            input_roll_degrees=float(input_roll),
            applied_rotation_degrees=float(applied_rotation),
            residual_roll_degrees=(
                float(residual_roll) if residual_roll is not None else None
            ),
            landmark_count=len(landmarks),
        )

    def _detect_landmarks(self, bgr_image: np.ndarray) -> Sequence:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            raise FaceAlignmentError("No face was detected in the image.")

        landmarks = result.face_landmarks[0]
        if len(landmarks) < 468:
            raise FaceAlignmentError(
                f"Expected at least 468 facial landmarks, received {len(landmarks)}."
            )
        return landmarks

    @staticmethod
    def _central_points(landmarks: Sequence, shape: tuple[int, ...]) -> np.ndarray:
        height, width = shape[:2]
        points = np.array(
            [
                [landmarks[index].x * width, landmarks[index].y * height]
                for index in CENTRAL_LANDMARK_INDICES
            ],
            dtype=np.float32,
        )

        # Reject extreme outliers using distance from the median center. This
        # protects the fit from occasional unstable points near the mouth/chin.
        center = np.median(points, axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        median_distance = float(np.median(distances))
        if median_distance > 0:
            keep = distances <= median_distance * 3.0
            if np.count_nonzero(keep) >= 6:
                points = points[keep]
        return points

    @staticmethod
    def _estimate_roll(points: np.ndarray) -> float:
        if len(points) < 2:
            raise FaceAlignmentError("Not enough central landmarks for alignment.")

        # PCA gives the dominant axis through the facial midline landmarks.
        centered = points - points.mean(axis=0, keepdims=True)
        covariance = np.cov(centered.T)
        values, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, int(np.argmax(values))]

        # Force the direction to point downward for a stable sign convention.
        if direction[1] < 0:
            direction = -direction

        dx, dy = float(direction[0]), float(direction[1])
        return float(np.degrees(np.arctan2(dx, dy)))

    def _select_more_vertical(
        self, candidate_a: np.ndarray, candidate_b: np.ndarray
    ) -> np.ndarray:
        scores: list[float] = []
        for image in (candidate_a, candidate_b):
            try:
                landmarks = self._detect_landmarks(image)
                points = self._central_points(landmarks, image.shape)
                scores.append(abs(self._estimate_roll(points)))
            except FaceAlignmentError:
                scores.append(float("inf"))

        if scores[0] == float("inf") and scores[1] == float("inf"):
            raise FaceAlignmentError(
                "Face was detected initially, but alignment validation failed."
            )
        return candidate_a if scores[0] <= scores[1] else candidate_b

    @staticmethod
    def _landmark_point(landmark, width: int, height: int) -> tuple[int, int]:
        x = int(round(float(landmark.x) * width))
        y = int(round(float(landmark.y) * height))
        return (
            int(np.clip(x, 0, max(width - 1, 0))),
            int(np.clip(y, 0, max(height - 1, 0))),
        )

    @staticmethod
    def _line_endpoints(
        points: np.ndarray,
        y_min: float,
        y_max: float,
        width: int,
        height: int,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return endpoints for the PCA midline over the face's vertical span."""
        centered = points - points.mean(axis=0, keepdims=True)
        covariance = np.cov(centered.T)
        values, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, int(np.argmax(values))]
        if direction[1] < 0:
            direction = -direction

        center = points.mean(axis=0)
        dx, dy = float(direction[0]), float(direction[1])
        if abs(dy) < 1e-6:
            x = float(center[0])
            raw = ((x, y_min), (x, y_max))
        else:
            x_top = float(center[0]) + (y_min - float(center[1])) * dx / dy
            x_bottom = float(center[0]) + (y_max - float(center[1])) * dx / dy
            raw = ((x_top, y_min), (x_bottom, y_max))

        def clamp(point: tuple[float, float]) -> tuple[int, int]:
            return (
                int(np.clip(round(point[0]), 0, max(width - 1, 0))),
                int(np.clip(round(point[1]), 0, max(height - 1, 0))),
            )

        return clamp(raw[0]), clamp(raw[1])

    def _draw_alignment_overlay(
        self,
        image: np.ndarray,
        landmarks: Sequence,
        central_points: np.ndarray,
    ) -> np.ndarray:
        """Draw face contour, midline landmarks, and fitted facial midline."""
        output = image.copy()
        height, width = output.shape[:2]
        short_side = max(1, min(width, height))

        # Scale marks with the photograph so they remain legible without
        # overwhelming either a small preview or a high-resolution QC image.
        contour_thickness = max(1, int(round(short_side * 0.0010)))
        midline_thickness = max(1, int(round(short_side * 0.0010)))
        landmark_radius = max(1, int(round(short_side * 0.0022)))

        contour = np.array(
            [
                self._landmark_point(landmarks[index], width, height)
                for index in FACE_OVAL_INDICES
            ],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(
            output,
            [contour],
            isClosed=True,
            color=NEON_GREEN_BGR,
            thickness=contour_thickness,
            lineType=cv2.LINE_AA,
        )

        # Draw only the landmarks used to estimate the midline, rather than all
        # 468 points, so the diagnostic image stays clear and useful for QC.
        for index in CENTRAL_LANDMARK_INDICES:
            point = self._landmark_point(landmarks[index], width, height)
            cv2.circle(
                output,
                point,
                landmark_radius,
                NEON_GREEN_BGR,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

        contour_xy = contour.reshape((-1, 2))
        y_min = float(np.min(contour_xy[:, 1]))
        y_max = float(np.max(contour_xy[:, 1]))
        start, end = self._line_endpoints(
            central_points, y_min, y_max, width, height
        )
        cv2.line(
            output,
            start,
            end,
            NAVY_BLUE_BGR,
            thickness=midline_thickness,
            lineType=cv2.LINE_AA,
        )
        return output

    @staticmethod
    def _rotate_bound(image: np.ndarray, angle_degrees: float) -> np.ndarray:
        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)

        cos_value = abs(matrix[0, 0])
        sin_value = abs(matrix[0, 1])
        new_width = int((height * sin_value) + (width * cos_value))
        new_height = int((height * cos_value) + (width * sin_value))

        matrix[0, 2] += (new_width / 2.0) - center[0]
        matrix[1, 2] += (new_height / 2.0) - center[1]

        return cv2.warpAffine(
            image,
            matrix,
            (new_width, new_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

from typing import Any, List, Callable

import cv2
import numpy as np

import roop.globals
import roop.processors.frame.core
from roop.core import update_status
from roop.face_analyser import get_many_faces
from roop.typing import Frame, Face
from roop.utilities import is_image, is_video

NAME = 'ROOP.SKIN-RESTORER'


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _make_skin_mask(face: Face, shape: tuple[int, int], origin: tuple[int, int]) -> np.ndarray:
    """Build a conservative face-oval mask and exclude eyes and mouth."""
    height, width = shape
    mask = np.zeros((height, width), dtype=np.float32)
    origin_x, origin_y = origin

    x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.float32)
    x1, x2 = x1 - origin_x, x2 - origin_x
    y1, y2 = y1 - origin_y, y2 - origin_y
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    # Keep the mask inside the central facial oval, away from the outer bbox.
    center = (int(x1 + bw * 0.50), int(y1 + bh * 0.53))
    axes = (max(1, int(bw * 0.405)), max(1, int(bh * 0.435)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

    # InsightFace's five keypoints are conventionally eyes, nose, mouth corners.
    kps = getattr(face, 'kps', None)
    if kps is not None:
        try:
            points = np.asarray(kps, dtype=np.float32).reshape(-1, 2).copy()
            points[:, 0] -= origin_x
            points[:, 1] -= origin_y
            if len(points) >= 5:
                eye_radius = max(2, int(bw * 0.075))
                mouth_center = np.mean(points[3:5], axis=0)
                mouth_axes = (max(2, int(bw * 0.13)), max(2, int(bh * 0.055)))
                for point in points[:2]:
                    cv2.circle(mask, tuple(np.round(point).astype(int)), eye_radius, 0.0, -1)
                cv2.ellipse(mask, tuple(np.round(mouth_center).astype(int)),
                            mouth_axes, 0, 0, 360, 0.0, -1)
        except (TypeError, ValueError, cv2.error):
            pass

    # Feather the mask to avoid visible boundaries.
    blur_size = max(3, (int(min(bw, bh) * 0.045) | 1))
    mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    return np.clip(mask, 0.0, 1.0)


def restore_skin_texture(frame: Frame, face: Face) -> Frame:
    """Recover restrained local high-frequency detail without adding a new model."""
    try:
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.float32)
        x1 = max(0, int(np.floor(x1)))
        y1 = max(0, int(np.floor(y1)))
        x2 = min(frame_w, int(np.ceil(x2)))
        y2 = min(frame_h, int(np.ceil(y2)))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return frame

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return frame

        strength = _clamp(getattr(roop.globals, 'skin_strength', 0.30), 0.0, 2.0)
        texture_amount = _clamp(getattr(roop.globals, 'skin_texture', 0.40), 0.0, 2.0)
        smoothing = _clamp(getattr(roop.globals, 'skin_smoothing', 0.10), 0.0, 1.0)
        edge_preserve = _clamp(getattr(roop.globals, 'skin_detail_preserve', 0.85), 0.0, 1.0)

        if strength <= 0.0 or texture_amount <= 0.0:
            return frame

        # Mild edge-preserving smoothing; no learned/synthetic texture is generated.
        base = cv2.bilateralFilter(crop, d=5, sigmaColor=22, sigmaSpace=3)
        smoothed = cv2.addWeighted(crop, 1.0 - smoothing, base, smoothing, 0)

        # Extract existing fine detail from the processed frame.
        low_frequency = cv2.GaussianBlur(smoothed, (0, 0), sigmaX=1.15, sigmaY=1.15)
        detail = smoothed.astype(np.float32) - low_frequency.astype(np.float32)

        # Suppress strong edges (eyes, nostrils, lips, jawline) to avoid halos.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gradient = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        edge_strength = np.abs(gradient)
        edge_limit = float(np.percentile(edge_strength, 80)) + 1e-6
        edge_gate = 1.0 - edge_preserve * np.clip(edge_strength / edge_limit, 0.0, 1.0)
        skin_mask = _make_skin_mask(face, crop.shape[:2], (x1, y1))
        effective_mask = skin_mask * edge_gate

        gain = strength * texture_amount * 0.65
        original_float = crop.astype(np.float32)
        restored = (
            original_float
            + (smoothed.astype(np.float32) - original_float) * skin_mask[..., None]
            + detail * gain * effective_mask[..., None]
        )
        frame[y1:y2, x1:x2] = np.clip(restored, 0, 255).astype(np.uint8)
        return frame
    except Exception as error:
        update_status(f'[Skin Restorer] Frame skipped: {error}', NAME)
        return frame


def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame) -> Frame:
    if temp_frame is None or temp_frame.size == 0:
        return temp_frame
    faces = get_many_faces(temp_frame)
    for face in faces:
        temp_frame = restore_skin_texture(temp_frame, face)
    return temp_frame


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    for frame_path in temp_frame_paths:
        frame = cv2.imread(frame_path)
        if frame is not None:
            result = process_frame(None, None, frame)
            cv2.imwrite(frame_path, result)
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    frame = cv2.imread(target_path)
    if frame is None:
        update_status('Unable to read target image.', NAME)
        return
    result = process_frame(None, None, frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    roop.processors.frame.core.process_video(None, temp_frame_paths, process_frames)


def pre_check() -> bool:
    return True


def pre_start() -> bool:
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    return True


def post_process() -> None:
    pass

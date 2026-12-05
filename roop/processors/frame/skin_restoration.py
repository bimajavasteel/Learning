"""OpenCV-based, opt-in skin restoration stages."""
from typing import Any, Callable, Dict, Optional, Tuple
import cv2
import numpy as np

_TRACKS: Dict[int, Dict[str, Any]] = {}
_NEXT_ID = 1

def _strength(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

def _iou(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0

def _mask_skin(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if h < 3 or w < 3:
        return np.zeros((h, w), dtype=np.float32)
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    chroma = cv2.inRange(ycc[:, :, 2], 65, 145)
    chroma = cv2.bitwise_and(chroma, cv2.inRange(ycc[:, :, 1], 120, 185))
    chroma = cv2.bitwise_and(chroma, cv2.inRange(ycc[:, :, 0], 28, 250))
    oval = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(oval, (w // 2, h // 2),
                (max(1, int(w * 0.47)), max(1, int(h * 0.47))),
                0, 0, 360, 255, -1)
    mask = cv2.bitwise_and(chroma, oval)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, min(w, h) * 0.025))
    return mask.astype(np.float32) / 255.0

def reset_temporal_state() -> None:
    global _NEXT_ID
    _TRACKS.clear()
    _NEXT_ID = 1

def _find_track(bbox: Tuple[float, ...], frame_index: int) -> Optional[int]:
    best_id, best_score = None, 0.0
    for track_id, track in _TRACKS.items():
        gap = frame_index - track["frame"]
        if gap < 1 or gap > 3:
            continue
        score = _iou(bbox, track["bbox"])
        if score > best_score:
            best_id, best_score = track_id, score
    return best_id if best_score >= 0.12 else None

def restore_skin(
    face_crop: np.ndarray,
    face_bbox: Optional[Tuple[float, float, float, float]] = None,
    frame_index: Optional[int] = None,
    denoise_strength: float = 0.35,
    texture_strength: float = 0.20,
    detail_strength: float = 0.20,
    temporal_alpha: float = 0.75,
    stage_callback: Optional[Callable[[str, str], None]] = None
) -> np.ndarray:
    """Denoise, recover source texture, enhance edges and stabilize skin over time."""
    global _NEXT_ID
    if not isinstance(face_crop, np.ndarray) or face_crop.size == 0:
        return face_crop
    if face_crop.ndim != 3 or face_crop.shape[2] != 3:
        return face_crop
    denoise = _strength(denoise_strength)
    texture = _strength(texture_strength)
    detail = _strength(detail_strength)
    alpha = _strength(temporal_alpha)
    if denoise == 0 and texture == 0 and detail == 0:
        return face_crop
    original = face_crop
    mask = _mask_skin(original)
    if not np.any(mask > 0.05):
        if stage_callback:
            for stage in ('Skin Denoising', 'Texture Recovery', 'Adaptive Detail Enhancement', 'Temporal Skin Consistency'):
                stage_callback(stage, 'SKIPPED: no skin region detected')
        return original

    # 1. Edge-preserving skin denoising.
    smooth = cv2.bilateralFilter(original, d=5, sigmaColor=24, sigmaSpace=5)
    work = cv2.addWeighted(original, 1.0 - denoise, smooth, denoise, 0)
    if stage_callback:
        stage_callback('Skin Denoising', 'DONE' if denoise > 0 else 'SKIPPED: strength=0')

    # 2. Recover restrained high-frequency texture from the original crop.
    base = work.astype(np.float32)
    source = original.astype(np.float32)
    texture_layer = source - cv2.GaussianBlur(source, (0, 0), sigmaX=1.25)
    base += texture_layer * (texture * 0.65)
    if stage_callback:
        stage_callback('Texture Recovery', 'DONE' if texture > 0 else 'SKIPPED: strength=0')

    # 3. Edge-aware detail enhancement; avoid sharpening flat areas.
    if detail > 0:
        work_u8 = np.clip(base, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(work_u8, cv2.COLOR_BGR2GRAY)
        edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        adaptive = (0.15 + 0.85 * np.clip(edge / 48.0, 0.0, 1.0))[:, :, None]
        high = base - cv2.GaussianBlur(base, (0, 0), sigmaX=0.85)
        base += high * (detail * 0.55) * adaptive
    if stage_callback:
        stage_callback('Adaptive Detail Enhancement', 'DONE' if detail > 0 else 'SKIPPED: strength=0')
    work = np.clip(base, 0, 255).astype(np.uint8)
    mask3 = mask[:, :, None]
    restored = np.clip(
        work.astype(np.float32) * mask3 +
        original.astype(np.float32) * (1.0 - mask3), 0, 255
    ).astype(np.uint8)

    # 4. Temporal EMA; caller must process video frames in order.
    temporal_applied = frame_index is not None and face_bbox is not None and len(face_bbox) == 4
    if temporal_applied:
        bbox = tuple(float(v) for v in face_bbox)
        track_id = _find_track(bbox, frame_index)
        previous = _TRACKS[track_id]["image"] if track_id is not None else None
        if track_id is None:
            track_id = _NEXT_ID
            _NEXT_ID += 1
        if previous is not None:
            if previous.shape[:2] != restored.shape[:2]:
                previous = cv2.resize(previous, (restored.shape[1], restored.shape[0]))
            current_weight = max(0.55, alpha)
            blended = cv2.addWeighted(restored, current_weight, previous, 1.0 - current_weight, 0)
            restored = np.clip(
                blended.astype(np.float32) * mask3 +
                restored.astype(np.float32) * (1.0 - mask3), 0, 255
            ).astype(np.uint8)
        _TRACKS[track_id] = {"bbox": bbox, "image": restored.copy(), "frame": int(frame_index)}
        stale = [key for key, value in _TRACKS.items() if frame_index - value["frame"] > 3]
        for key in stale:
            _TRACKS.pop(key, None)
    if stage_callback:
        stage_callback('Temporal Skin Consistency', 'DONE' if temporal_applied else 'SKIPPED: frame tracking unavailable')
    return restored

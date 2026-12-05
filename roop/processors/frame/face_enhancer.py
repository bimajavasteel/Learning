from typing import Any, List, Callable, Optional
import cv2
import threading
import time
import numpy as np
from gfpgan.utils import GFPGANer

import roop.globals
import roop.processors.frame.core
from roop.core import update_status
from roop.face_analyser import get_many_faces
from roop.typing import Frame, Face
from roop.utilities import conditional_download, resolve_relative_path, is_image, is_video
from roop.processors.frame import skin_restoration

# ============================================================
# GLOBALS
# ============================================================

FACE_ENHANCER = None
THREAD_SEMAPHORE = threading.Semaphore()
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-ENHANCER'

# ================= TEMPORAL ENHANCER =================
TEMPORAL_ENHANCER_CACHE = {}
BASE_TEMPORAL_ALPHA = 0.7  # 0.65–0.8 recommended

# ============================================================
# DEVICE & MODEL
# ============================================================

def get_device() -> str:
    if 'CUDAExecutionProvider' in roop.globals.execution_providers:
        return 'cuda'
    if 'CoreMLExecutionProvider' in roop.globals.execution_providers:
        return 'mps'
    return 'cpu'


def get_face_enhancer() -> Any:
    global FACE_ENHANCER
    with THREAD_LOCK:
        if FACE_ENHANCER is None:
            model_path = resolve_relative_path('../models/GFPGANv1.4.pth')
            FACE_ENHANCER = GFPGANer(
                model_path=model_path,
                upscale=1,
                device=get_device()
            )
    return FACE_ENHANCER


def clear_face_enhancer() -> None:
    global FACE_ENHANCER
    FACE_ENHANCER = None

# ============================================================
# TEMPORAL EMA (ANTI-FLICKER) — FIXED
# ============================================================

def temporal_smooth_enhanced(
    face_id: int,
    enhanced_crop: np.ndarray,
    motion: float
) -> np.ndarray:
    """
    Temporal Exponential Moving Average (EMA)
    + Adaptive Alpha (motion-aware)
    FIXED: motion dijamin float valid
    """

    prev = TEMPORAL_ENHANCER_CACHE.get(face_id)

    # ===== adaptive alpha (SAFE) =====
    if motion < 4.0:
        alpha = 0.80
    elif motion < 10.0:
        alpha = BASE_TEMPORAL_ALPHA
    else:
        alpha = 0.55

    if prev is None or prev.shape != enhanced_crop.shape:
        TEMPORAL_ENHANCER_CACHE[face_id] = enhanced_crop
        return enhanced_crop

    smoothed = (
        alpha * enhanced_crop.astype(np.float32) +
        (1.0 - alpha) * prev.astype(np.float32)
    )

    smoothed = np.clip(smoothed, 0, 255).astype(np.uint8)
    TEMPORAL_ENHANCER_CACHE[face_id] = smoothed
    return smoothed

# ============================================================
# BLENDING & COLOR MATCH
# ============================================================

def apply_blend_and_color_match(
    enhanced_crop: np.ndarray,
    original_crop: np.ndarray,
    fidelity: float
) -> np.ndarray:
    try:
        h, w = original_crop.shape[:2]
        if enhanced_crop.shape[:2] != (h, w):
            enhanced_crop = cv2.resize(enhanced_crop, (w, h))

        # Color mean matching (anti-flicker spatial)
        orig_mean = np.mean(original_crop, axis=(0, 1))
        enh_mean = np.mean(enhanced_crop, axis=(0, 1))
        corrected = enhanced_crop.astype(np.float32) + (orig_mean - enh_mean)
        corrected = np.clip(corrected, 0, 255).astype(np.uint8)

        # Fidelity blending
        blended = cv2.addWeighted(
            corrected, fidelity,
            original_crop, 1.0 - fidelity,
            0
        )

        # Soft elliptical mask
        mask = np.zeros((h, w), dtype=np.float32)
        center = (w // 2, h // 2)
        axes = (int(w * 0.45), int(h * 0.45))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)

        blur = int(min(w, h) * 0.1)
        if blur % 2 == 0:
            blur += 1
        mask = cv2.GaussianBlur(mask, (blur, blur), 0)
        mask_3ch = np.dstack([mask] * 3)

        result = (
            blended * mask_3ch +
            original_crop * (1.0 - mask_3ch)
        ).astype(np.uint8)

        return result

    except Exception as e:
        update_status(f"[Enhancer] Blend error: {e}", NAME)
        return original_crop

# ============================================================
# FACE ENHANCE CORE (FIXED)
# ============================================================

def enhance_face(target_face: Face, temp_frame: Frame, frame_index: Optional[int] = None, skin_stage_callback=None) -> Frame:
    try:
        face_x1, face_y1, face_x2, face_y2 = map(int, target_face['bbox'])
        pad_x = int((face_x2 - face_x1) * 0.2)
        pad_y = int((face_y2 - face_y1) * 0.2)

        h, w = temp_frame.shape[:2]
        x1 = max(0, face_x1 - pad_x)
        y1 = max(0, face_y1 - pad_y)
        x2 = min(w, face_x2 + pad_x)
        y2 = min(h, face_y2 + pad_y)

        face_crop = temp_frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return temp_frame

        with THREAD_SEMAPHORE:
            _, _, enhanced = get_face_enhancer().enhance(
                face_crop,
                paste_back=True
            )

        blend_amount = (
            roop.globals.face_enhancer_blend
            if roop.globals.face_enhancer_blend is not None
            else 0.6
        )

        result_face = apply_blend_and_color_match(
            enhanced,
            face_crop,
            fidelity=blend_amount
        )

        # The skin engine owns temporal smoothing when enabled. The legacy cache
        # keys by Python object identity, which is not stable across video frames.
        if not roop.globals.skin_restoration_enabled:
            face_id = id(target_face)
            motion = float(getattr(target_face, "motion", None) or 0.0)
            result_face = temporal_smooth_enhanced(face_id, result_face, motion)

        if roop.globals.skin_restoration_enabled:
            # Use full-frame coordinates for stable cross-frame identity matching.
            global_bbox = (face_x1, face_y1, face_x2, face_y2)
            result_face = skin_restoration.restore_skin(
                result_face,
                face_bbox=global_bbox,
                frame_index=frame_index,
                denoise_strength=roop.globals.skin_denoise_strength,
                texture_strength=roop.globals.skin_texture_strength,
                detail_strength=roop.globals.skin_detail_strength,
                temporal_alpha=roop.globals.skin_temporal_alpha,
                stage_callback=skin_stage_callback
            )

        temp_frame[y1:y2, x1:x2] = result_face
        return temp_frame

    except Exception as e:
        update_status(f"[Enhancer] Face error: {e}", NAME)
        return temp_frame

# ============================================================
# FRAME PROCESSING
# ============================================================

def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame, frame_index: Optional[int] = None, skin_stage_callback=None) -> Frame:
    faces = get_many_faces(temp_frame)
    if not faces:
        return temp_frame

    for face in faces:
        temp_frame = enhance_face(face, temp_frame, frame_index, skin_stage_callback)
    return temp_frame


def process_frames(
    source_path: str,
    temp_frame_paths: List[str],
    update: Callable[[], None]
) -> None:
    for frame_path in temp_frame_paths:
        frame = cv2.imread(frame_path)
        if frame is None:
            update_status(f'[Enhancer] Unable to read frame: {frame_path}', NAME)
            if update:
                update()
            continue
        result = process_frame(None, None, frame)
        if not cv2.imwrite(frame_path, result):
            raise RuntimeError(f'Unable to write processed frame: {frame_path}')
        if update:
            update()


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    frame = cv2.imread(target_path)
    if frame is None:
        raise RuntimeError(f'Unable to read target image: {target_path}')
    if roop.globals.skin_restoration_enabled:
        update_status('Starting image skin restoration...', 'ROOP.SKIN-RESTORATION')
        result = process_frame(
            None, None, frame,
            skin_stage_callback=lambda stage, status: update_status(
                f'{stage}: {status}', 'ROOP.SKIN-RESTORATION'
            )
        )
    else:
        result = process_frame(None, None, frame)
    if not cv2.imwrite(output_path, result):
        raise RuntimeError(f'Unable to write output image: {output_path}')


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    if roop.globals.skin_restoration_enabled:
        # Preserve chronological order for temporal association.
        skin_restoration.reset_temporal_state()
        total = len(temp_frame_paths)
        started = time.time()
        progress_step = max(1, total // 100)
        stage_reported = False

        update_status(
            f'Started | frames={total} | denoise={roop.globals.skin_denoise_strength:.2f} '
            f'| texture={roop.globals.skin_texture_strength:.2f} '
            f'| detail={roop.globals.skin_detail_strength:.2f} '
            f'| temporal_alpha={roop.globals.skin_temporal_alpha:.2f}',
            'ROOP.SKIN-RESTORATION'
        )

        def report_stage(stage: str, status: str) -> None:
            nonlocal stage_reported
            update_status(f'{stage}: {status}', 'ROOP.SKIN-RESTORATION')
            stage_reported = True

        for frame_index, frame_path in enumerate(temp_frame_paths):
            frame = cv2.imread(frame_path)
            if frame is None:
                update_status(f'Frame {frame_index + 1}/{total}: unable to read; skipped', 'ROOP.SKIN-RESTORATION')
                continue
            callback = report_stage if not stage_reported else None
            result = process_frame(None, None, frame, frame_index, callback)
            if not cv2.imwrite(frame_path, result):
                raise RuntimeError(f'Unable to write processed frame: {frame_path}')

            completed = frame_index + 1
            if completed == total or completed % progress_step == 0:
                percent = completed * 100.0 / max(total, 1)
                elapsed = time.time() - started
                rate = completed / elapsed if elapsed > 0 else 0.0
                remaining = (total - completed) / rate if rate > 0 else 0.0
                update_status(
                    f'Progress {completed}/{total} ({percent:.1f}%) | '
                    f'{rate:.2f} frames/s | elapsed {elapsed:.1f}s | ETA {remaining:.1f}s',
                    'ROOP.SKIN-RESTORATION'
                )

        if not stage_reported:
            update_status(
                'No face crop reached the skin engine; stage execution was not observed.',
                'ROOP.SKIN-RESTORATION'
            )
        update_status(f'Completed | {total} frames | elapsed {time.time() - started:.1f}s', 'ROOP.SKIN-RESTORATION')
        return

    if 'face_enhancer' in roop.globals.frame_processors:
        update_status(
            'DISABLED: add --skin-restoration to enable the four skin restoration stages.',
            'ROOP.SKIN-RESTORATION'
        )
    roop.processors.frame.core.process_video(None, temp_frame_paths, process_frames)

# ============================================================
# LIFECYCLE
# ============================================================

def pre_check() -> bool:
    download_dir = resolve_relative_path('../models')
    conditional_download(
        download_dir,
        ['https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth']
    )
    return True


def pre_start() -> bool:
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    return True


def post_process() -> None:
    clear_face_enhancer()
    TEMPORAL_ENHANCER_CACHE.clear()
    skin_restoration.reset_temporal_state()

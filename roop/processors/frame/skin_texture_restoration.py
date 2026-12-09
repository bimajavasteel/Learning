"""Conservative, stateless skin-texture transfer using classical OpenCV.

This module is deliberately isolated: it does not import or modify the face
swapper, face enhancer, CLI, globals, or frame scheduler. It operates on paired
pre-enhancement and post-enhancement face crops supplied by a future adapter.
"""
from typing import Optional, Tuple, Union

import cv2
import numpy as np


def _unit(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number in [0, 1]") from exc
    if not np.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return number


def _validate_image(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if image.dtype != np.uint8:
        raise TypeError(f"{name} must have dtype uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must have shape (height, width, 3)")
    if image.shape[0] < 3 or image.shape[1] < 3:
        raise ValueError(f"{name} dimensions must be at least 3x3")


def build_soft_face_mask(
    image_shape: Tuple[int, int, int],
    supplied_mask: Optional[np.ndarray] = None,
    feather: float = 0.04,
) -> np.ndarray:
    """Return a float32 mask in [0, 1].

    A supplied semantic skin mask is preferred. Without one, an oval fallback
    is used only as a conservative spatial boundary; it is NOT a skin parser
    and does not reliably exclude eyes, lips, brows, hair, or facial hair.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    feather = _unit(feather, "feather")

    if supplied_mask is not None:
        if not isinstance(supplied_mask, np.ndarray):
            raise TypeError("supplied_mask must be a NumPy array")
        if supplied_mask.ndim != 2:
            raise ValueError("supplied_mask must be a 2D array")
        if supplied_mask.shape != (height, width):
            supplied_mask = cv2.resize(
                supplied_mask.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
        mask = supplied_mask.astype(np.float32)
        if mask.max(initial=0.0) > 1.0:
            mask /= 255.0
        mask = np.clip(mask, 0.0, 1.0)
    else:
        mask_u8 = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(
            mask_u8,
            (width // 2, height // 2),
            (max(1, int(width * 0.46)), max(1, int(height * 0.46))),
            0, 0, 360, 255, -1,
        )
        mask = mask_u8.astype(np.float32) / 255.0

    if feather > 0.0:
        sigma = max(0.5, min(height, width) * feather)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def restore_skin_texture(
    source_crop: np.ndarray,
    enhanced_crop: np.ndarray,
    texture_strength: float = 0.20,
    denoise_strength: float = 0.0,
    detail_strength: float = 0.0,
    mask_strength: float = 1.0,
    skin_mask: Optional[np.ndarray] = None,
    return_mask: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Transfer restrained source high-frequency detail onto an enhanced crop.

    The source crop must be the same face region before face enhancement.
    No temporal state is held, and no missing detail is synthetically
    reconstructed. The caller owns face alignment and crop correspondence.
    """
    _validate_image(source_crop, "source_crop")
    _validate_image(enhanced_crop, "enhanced_crop")

    texture = _unit(texture_strength, "texture_strength")
    denoise = _unit(denoise_strength, "denoise_strength")
    detail = _unit(detail_strength, "detail_strength")
    opacity = _unit(mask_strength, "mask_strength")

    height, width = enhanced_crop.shape[:2]
    if source_crop.shape[:2] != (height, width):
        source_crop = cv2.resize(
            source_crop, (width, height), interpolation=cv2.INTER_AREA
        )

    if texture == 0.0 and denoise == 0.0 and detail == 0.0:
        result = enhanced_crop.copy()
        mask = build_soft_face_mask(enhanced_crop.shape, skin_mask) * opacity
        return (result, mask) if return_mask else result

    enhanced = enhanced_crop.astype(np.float32)

    # Optional low-strength edge-preserving denoise on the enhanced image.
    if denoise > 0.0:
        filtered = cv2.bilateralFilter(
            enhanced_crop, d=5, sigmaColor=24, sigmaSpace=5
        ).astype(np.float32)
        enhanced = enhanced * (1.0 - denoise) + filtered * denoise

    # Transfer high-frequency texture only from the aligned pre-enhancement crop.
    source = source_crop.astype(np.float32)
    source_low = cv2.GaussianBlur(source, (0, 0), sigmaX=1.2)
    source_high = source - source_low
    restored = enhanced + source_high * (texture * 0.65)

    # Optional edge-gated sharpening; suppresses sharpening in flat regions.
    if detail > 0.0:
        preview = np.clip(restored, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        edge = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        gate = (0.15 + 0.85 * np.clip(edge / 48.0, 0.0, 1.0))[:, :, None]
        high = restored - cv2.GaussianBlur(restored, (0, 0), sigmaX=0.85)
        restored += high * (detail * 0.35) * gate

    mask = build_soft_face_mask(enhanced_crop.shape, skin_mask) * opacity
    mask3 = mask[:, :, None]
    output = restored * mask3 + enhanced * (1.0 - mask3)
    output = np.clip(output, 0, 255).astype(np.uint8)
    return (output, mask) if return_mask else output

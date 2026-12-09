# Skin Texture Restoration — isolated feature

## Objective
Develop a conservative classical-CV stage that transfers available high-frequency
texture from a pre-enhancement face crop onto its corresponding enhanced crop.

## Repository isolation
- Base branch: `VER-3`
- Feature branch: `feature/skin-texture-restoration`
- Do not modify `face_swapper.py`, `face_enhancer.py`, `core.py`,
  `globals.py`, or the frame scheduler in this phase.
- No CLI flag or runtime integration is added in this phase.
- Feature remains unreachable from the existing application until a separately
  reviewed adapter is designed and approved.

## Algorithm contract
1. Inputs are paired, spatially corresponding BGR uint8 face crops.
2. Source high-frequency detail is extracted using Gaussian low-pass subtraction.
3. Texture is transferred with a bounded strength parameter.
4. Optional bilateral denoising and edge-gated detail enhancement are disabled
   at zero strength.
5. A supplied semantic skin mask is preferred. The oval fallback is only a
   spatial boundary and must not be described as a semantic skin detector.
6. The module is stateless. No temporal smoothing or cross-frame tracking occurs.

## Important limitations
- The method cannot recover pores or details absent from the source crop.
- Crop misalignment can create ghosting or double edges.
- The oval fallback can affect eyes, lips, eyebrows, hair, or facial hair.
- A robust semantic skin mask/face parser is a separate future requirement.
- No video, visual-quality, or performance benchmark has been completed.

## Validation plan
- Unit tests: argument bounds, dtype/shape checks, zero-strength identity,
  output shape/dtype/range, supplied-mask resizing.
- Visual QA: multiple skin tones, lighting, makeup, facial hair, occlusions,
  source blur, and crop alignment.
- Compare input enhancer output and restored output at native crop scale.
- Only after QA, design an opt-in adapter in a separate change. Video temporal
  behavior must use ordered frame processing; do not share temporal state across
  the current parallel frame workers.

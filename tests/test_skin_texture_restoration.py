import unittest

import numpy as np

from roop.processors.frame.skin_texture_restoration import (
    build_soft_face_mask,
    restore_skin_texture,
)


class SkinTextureRestorationTests(unittest.TestCase):
    def setUp(self):
        self.source = np.full((96, 80, 3), 120, dtype=np.uint8)
        self.enhanced = np.full((96, 80, 3), 128, dtype=np.uint8)

    def test_zero_strength_returns_enhanced_copy(self):
        result = restore_skin_texture(
            self.source, self.enhanced,
            texture_strength=0, denoise_strength=0, detail_strength=0,
        )
        np.testing.assert_array_equal(result, self.enhanced)
        self.assertIsNot(result, self.enhanced)

    def test_output_contract(self):
        result, mask = restore_skin_texture(
            self.source, self.enhanced, return_mask=True
        )
        self.assertEqual(result.shape, self.enhanced.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(int(result.min()), 0)
        self.assertLessEqual(int(result.max()), 255)
        self.assertEqual(mask.shape, self.enhanced.shape[:2])
        self.assertGreaterEqual(float(mask.min()), 0.0)
        self.assertLessEqual(float(mask.max()), 1.0)

    def test_supplied_mask_is_resized(self):
        mask = np.ones((24, 20), dtype=np.uint8) * 255
        result = build_soft_face_mask(self.enhanced.shape, mask)
        self.assertEqual(result.shape, self.enhanced.shape[:2])

    def test_invalid_strength_is_rejected(self):
        with self.assertRaises(ValueError):
            restore_skin_texture(
                self.source, self.enhanced, texture_strength=1.5
            )

    def test_invalid_dtype_is_rejected(self):
        with self.assertRaises(TypeError):
            restore_skin_texture(
                self.source.astype(np.float32), self.enhanced
            )

    def test_invalid_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            restore_skin_texture(
                self.source[:, :, 0], self.enhanced
            )


if __name__ == "__main__":
    unittest.main()

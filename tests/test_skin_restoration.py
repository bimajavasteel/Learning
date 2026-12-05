import unittest

import numpy as np

from roop.processors.frame import skin_restoration


class SkinRestorationTests(unittest.TestCase):
    def setUp(self):
        skin_restoration.reset_temporal_state()

    def test_empty_input_is_returned(self):
        image = np.empty((0, 0, 3), dtype=np.uint8)
        self.assertIs(skin_restoration.restore_skin(image), image)

    def test_shape_and_dtype_are_preserved(self):
        image = np.full((96, 80, 3), 150, dtype=np.uint8)
        result = skin_restoration.restore_skin(image)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, image.dtype)

    def test_zero_strengths_are_identity(self):
        image = np.random.randint(0, 256, (80, 80, 3), dtype=np.uint8)
        result = skin_restoration.restore_skin(
            image, denoise_strength=0, texture_strength=0, detail_strength=0
        )
        np.testing.assert_array_equal(result, image)

    def test_stage_callback_reports_execution(self):
        # BGR skin-like patch falls within the current YCrCb skin mask.
        image = np.full((80, 80, 3), (100, 150, 200), dtype=np.uint8)
        events = []
        skin_restoration.restore_skin(
            image,
            face_bbox=(10, 10, 70, 70),
            frame_index=0,
            stage_callback=lambda stage, status: events.append((stage, status))
        )
        self.assertEqual(
            [event[0] for event in events],
            ['Skin Denoising', 'Texture Recovery',
             'Adaptive Detail Enhancement', 'Temporal Skin Consistency']
        )
        self.assertTrue(all(status for _, status in events))

    def test_temporal_path_preserves_shape(self):
        image = np.full((80, 80, 3), 140, dtype=np.uint8)
        first = skin_restoration.restore_skin(image, (10, 10, 70, 70), 0)
        second = skin_restoration.restore_skin(image, (11, 10, 71, 70), 1)
        self.assertEqual(first.shape, second.shape)
        self.assertEqual(second.dtype, image.dtype)


if __name__ == '__main__':
    unittest.main()

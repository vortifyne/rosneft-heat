from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'desktop'))
from viewer_model import PropData


class FrameQueriesTest(unittest.TestCase):
    def test_overlapping_layers_and_nearest_node_ties(self):
        # Small frames use scalar picking. Larger frames use array operations.
        for count in (2, 33):
            with self.subTest(layers=count):
                layers = {}
                for layer in range(count):
                    offset = layer * 100
                    layers[f'Layer_{layer}'] = pd.DataFrame([
                        [0, 0, 0, 10, 5, 20 + offset, 30 + offset, 25 + offset],
                        [2, 0, 2, 12, 7, 30 + offset, 40 + offset, 35 + offset],
                    ])
                frame = PropData(layers).frame(0)
                self.assertEqual(frame.pick(1, 6), ('Layer_0', 25))
                self.assertEqual(frame.pick(1.1, 6), ('Layer_0', 35))
                self.assertIsNone(frame.pick(1, 0))
                self.assertIsNone(frame.pick(3, 6))

                rows = frame.profile_rows(1)
                offsets = np.arange(count - 1, -1, -1) * 100
                for interpolate in (False, True):
                    values, depths, boundaries = frame.profile(rows, interpolate)
                    expected = ([20, 30] if interpolate else [25, 25]) + offsets[:, None]
                    np.testing.assert_array_equal(values, expected.ravel())
                    np.testing.assert_array_equal(depths, np.tile([0, 10], count))
                    np.testing.assert_array_equal(boundaries, [0, 10])
                self.assertEqual(len(frame.profile_rows(3)), 0)

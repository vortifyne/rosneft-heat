from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'desktop'))
from viewer_data import load_directory


class ViewerWorkbookTest(unittest.TestCase):
    def test_dense_blocks_and_sparse_excel_fallback(self):
        columns = ['X', 'Time_Ma', 'Z_Top [m]', 'Z_Bot [m]', 'Z_Aver [m]',
                   'Top [C]', 'Bot [C]', 'Aver [C]']
        values = np.arange(24000, dtype=float).reshape(-1, 8) / 7
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'Temperature.xlsx'
            for sparse in (False, True):
                if sparse:
                    values[1010, 5] = np.nan
                pd.DataFrame(values, columns=columns).to_excel(path, index=False)
                expected = pd.read_excel(path)
                with patch('pandas.read_excel', wraps=pd.read_excel) as general_reader:
                    data, props, units = load_directory(temp)
                    self.assertEqual(general_reader.called, sparse)
                self.assertEqual(props, ['Temperature'])
                self.assertEqual(units, {'Temperature': 'C'})
                pd.testing.assert_frame_equal(data['Temperature']['Sheet1'], expected,
                                              check_dtype=False, check_exact=True)

    def test_configuration_ages_include_sparse_and_non_ascii_sheets(self):
        from viewer_data import configuration_ages

        columns = ['X', 'Time_Ma', 'Z_Top [m]', 'Z_Bot [m]', 'Z_Aver [m]',
                   'Top [°C]', 'Bot [°C]', 'Aver [°C]']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Depth.xlsx'
            with pd.ExcelWriter(path) as writer:
                for index, ages in enumerate(([0., 1.25], [1.25, 7.5])):
                    rows = np.zeros((2, 8))
                    rows[:, 1] = ages
                    if index:
                        rows[0, 5] = np.nan
                    pd.DataFrame(rows, columns=columns).to_excel(writer, sheet_name=f'Layer_{index}', index=False)
            self.assertEqual(configuration_ages(path, lambda: False), (7.5, 1.25, 0.))
            with self.assertRaises(InterruptedError):
                configuration_ages(path, lambda: True)

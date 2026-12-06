from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'desktop'))
from inverse_results import InverseHistory


class InverseHistoryTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.write('progress.csv', 'iteration,evaluation,objective\n0,1,1\n')
        self.write('initial_parameters.csv', 'age_ma,basal_heat_flux_mw_m2\n20,80\n0,50\n')
        self.write('parameters.csv', 'age_ma,basal_heat_flux_mw_m2\n0,60\n20,90\n')
        self.write_observation('NA', 1)

    def write(self, name, content):
        (self.directory / name).write_text(content)

    def write_observation(self, well, uncertainty):
        self.write('observations.csv', 'kind,well,x,z,observed,calculated,error,normalized_residual\n'
                   f'temperature,{well},10,12,100,101,{uncertainty},1\n')

    def test_legacy_flux_is_joined_by_age(self):
        self.assertEqual(InverseHistory(self.directory).flux.final.tolist(), [90, 60])

    def test_legacy_flux_with_a_different_age_is_rejected(self):
        self.write('parameters.csv', 'age_ma,basal_heat_flux_mw_m2\n5,60\n20,90\n')
        with self.assertRaisesRegex(ValueError, 'same distinct ages'):
            InverseHistory(self.directory)

    def test_well_name_is_preserved(self):
        self.assertEqual(InverseHistory(self.directory).wells('final').well.tolist(), ['NA'])

    def test_negative_measurement_error_is_rejected(self):
        self.write_observation('A', -1)
        with self.assertRaisesRegex(ValueError, 'Measurement error'):
            InverseHistory(self.directory)

    def test_invalid_progress_is_rejected_while_loading(self):
        for values in ('0,1,pending', ',1,1', '0.5,1,1', '0,1.5,1', '0,1,1\n1,1,2'):
            with self.subTest(values=values):
                self.write('progress.csv', f'iteration,evaluation,objective\n{values}\n')
                with self.assertRaisesRegex(ValueError, 'progress.csv'):
                    InverseHistory(self.directory)

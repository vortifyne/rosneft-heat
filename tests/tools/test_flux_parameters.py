import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'desktop'))
from flux_parameters import FluxSettings


class FluxSettingsTest(unittest.TestCase):
    def test_solver_inputs_for_each_combination(self):
        ages = (80., 40., 0.)
        custom = ((80., 91.), (65., 70.), (0., 55.))
        manual = {False: ((80., 88.), (40., 75.), (0., 60.)),
                  True: ((80., 88.), (65., 75.), (0., 60.))}
        for custom_mode in (False, True):
            for manual_mode in (False, True):
                with self.subTest(custom=custom_mode, manual=manual_mode):
                    settings = FluxSettings('72', custom_mode, manual_mode, custom, manual)
                    options = settings.options()
                    self.assertEqual(options['parameterization'], 'manual' if custom_mode else 'default')
                    self.assertEqual(options['initial-approximation'], 'manual' if manual_mode else 'constant')
                    self.assertEqual(options.get('initial-q'), None if manual_mode else '72')
                    if manual_mode:
                        expected = manual[custom_mode]
                    elif custom_mode:
                        expected = tuple((age, 72.) for age, _ in custom)
                    else:
                        expected = None
                    self.assertEqual(settings.initial_knots(ages), expected)

    def test_manual_curve_without_edits_uses_selected_knots(self):
        settings = FluxSettings('70', manual_mode=True)
        self.assertEqual(settings.initial_knots((2., 0.)), ((2., 75.), (0., 75.)))

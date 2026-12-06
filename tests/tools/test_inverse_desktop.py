import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'desktop'))
from inverse_pipeline import check_linear_start, check_nodes, flux_bounds, validate_options


class InverseOptions(unittest.TestCase):
    def test_limits_are_positive_integers(self):
        for value in ('1.5', '0', '-2', 'nan', 'inf', '2147483648'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_options({'optim-maxfev': value})

    def test_residual_zero_disables_tolerance(self):
        self.assertEqual(validate_options({'residual-tol': '0'}), {'residual-tol': '0'})

    def test_forward_parameters_are_accepted_and_validated(self):
        self.assertEqual(validate_options({'dx':'100','linear-maxiter':'1200'}),
                         {'dx':'100','linear-maxiter':'1200'})
        with self.assertRaises(ValueError):
            validate_options({'nonlinear-maxiter':'1.5'})

    def test_regularization_accepts_finite_nonnegative_values(self):
        for value in ('0', '0.25'):
            self.assertEqual(validate_options({'regularization': value}), {'regularization': value})
        for value in ('-1', 'nan', 'inf'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_options({'regularization': value})

    def test_linear_start_defaults_and_endpoints(self):
        self.assertEqual(check_linear_start({}, 30, 80), (55, 20))
        for average in ('39', '71'):
            with self.subTest(average=average), self.assertRaises(ValueError):
                check_linear_start({'flux-init-aver': average, 'flux-init-diff': '20'}, 30, 80)

    def test_flux_bounds_reject_an_overflowing_range(self):
        with self.assertRaisesRegex(ValueError, 'flux range'):
            flux_bounds({'flux-min': '-1.7e308', 'flux-max': '1.7e308'})

    def test_manual_nodes_must_follow_configuration_ages(self):
        ages = (200, 187.5, 0)
        check_nodes(ages, ((200, 80), (187.5, 76), (0, 60)), 50, 100)
        for nodes in (((200, 80), (190, 76), (0, 60)), ((200, 80), (0, 81)), ((187.5, 76), (0, 60))):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                check_nodes(ages, nodes, 50, 100)

    def test_normalized_options(self):
        options = {'flux-min': '40', 'optim-maxiter': '1', 'optim-maxfev': '2', 'temperature-error-percent': '2.5'}
        self.assertEqual(validate_options(options), options)

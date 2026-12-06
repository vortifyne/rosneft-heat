"""Desktop options and result verification for the basin inverse solver."""
import json
import math
from pathlib import Path

import pipeline

INVERSE_PARAMETERS = (
    'method', 'flux-min', 'flux-max', 'flux-init-aver', 'flux-init-diff', 'flux-init-csv',
    'flux-init-guess1d', 'guess1d-x-coord', 'guess1d-well', 'temperature-error-percent',
    'vitrinite-error-percent', 'regularization', 'optim-maxiter', 'optim-maxfev', 'residual-tol',
)
EDITABLE = (*pipeline.COMMON_PARAMETERS, *INVERSE_PARAMETERS)
CHOICES = {**pipeline.CHOICES, 'method': ('gauss-newton', 'pounders'),
           'flux-init-guess1d': ('off', 'on')}


def read_defaults():
    return pipeline.read_defaults(inverse=True)


def validate_input(directory):
    pipeline.validate_input(directory, inverse=True)


def linear_defaults(lower, upper):
    return lower / 2 + upper / 2, 0.4 * upper - 0.4 * lower


def validate_options(options):
    unknown = set(options) - set(EDITABLE)
    if unknown:
        raise ValueError('Unknown editable parameters: ' + ', '.join(sorted(unknown)))
    checked = pipeline.validate_options({k: v for k, v in options.items() if k in pipeline.COMMON_PARAMETERS})
    for key in INVERSE_PARAMETERS:
        if key not in options:
            continue
        raw = str(options[key]).strip()
        if key in CHOICES:
            if raw not in CHOICES[key]:
                raise ValueError(f'{key}: select one of {", ".join(CHOICES[key])}')
            checked[key] = raw
        elif key == 'flux-init-csv':
            if raw:
                checked[key] = pipeline.csv_path(key, raw)
        elif key == 'guess1d-well':
            if raw:
                checked[key] = raw
        elif raw or key not in ('flux-init-aver', 'flux-init-diff', 'guess1d-x-coord'):
            number = finite_number(key, raw)
            if key in ('optim-maxiter', 'optim-maxfev'):
                if not number.is_integer() or not 1 <= number <= 2147483647:
                    raise ValueError(f'{key}: expected a positive integer up to 2147483647')
                checked[key] = str(int(number))
            else:
                if key in ('regularization', 'residual-tol', 'flux-init-diff') and number < 0:
                    raise ValueError(f'{key}: expected a non-negative number')
                if key.endswith('-error-percent') and number <= 0:
                    raise ValueError(f'{key}: expected a positive percentage')
                checked[key] = format(number, '.17g')
    if 'flux-init-csv' in checked and {'flux-init-aver', 'flux-init-diff'} & checked.keys():
        raise ValueError('Choose either a flux CSV or a linear start.')
    section_wells = [well.strip() for well in checked.get('guess1d-well', '').split(',') if well.strip()]
    if checked.get('flux-init-guess1d') == 'on':
        if 'guess1d-x-coord' not in checked or not section_wells:
            raise ValueError('A 1D start needs a section X coordinate and at least one well.')
    elif 'guess1d-x-coord' in checked or 'guess1d-well' in checked:
        raise ValueError('Section options require a 1D start.')
    return checked


def finite_number(key, raw):
    try:
        number = float(raw)
    except ValueError:
        raise ValueError(f'{key}: enter a number') from None
    if not math.isfinite(number):
        raise ValueError(f'{key}: expected a finite number')
    return number


def flux_bounds(options):
    lower, upper = (finite_number(key, options[key]) for key in ('flux-min', 'flux-max'))
    if lower >= upper:
        raise ValueError('flux-min must be less than flux-max.')
    if not math.isfinite(upper - lower):
        raise ValueError('The flux range is too large.')
    return lower, upper


def check_linear_start(options, lower, upper):
    average, drop = linear_defaults(lower, upper)
    average = float(options.get('flux-init-aver', average))
    drop = float(options.get('flux-init-diff', drop))
    tolerance = math.ulp(1.0) * max(abs(lower), abs(upper))
    if (average < lower or average > upper or average + drop / 2 - upper > tolerance
            or lower - (average - drop / 2) > tolerance):
        raise ValueError('Both ends of the linear profile must lie between flux-min and flux-max.')
    return average, drop


def check_nodes(ages, nodes, lower, upper):
    if len(nodes) < 2 or nodes[0][0] != ages[0] or nodes[-1][0] != ages[-1]:
        raise ValueError('The profile must include the oldest and youngest configurations.')
    if any(age not in ages or not lower <= flux <= upper for age, flux in nodes):
        raise ValueError('Use configuration ages and keep the flux within its bounds.')
    if any(a <= b or q < r for (a, q), (b, r) in zip(nodes, nodes[1:])):
        raise ValueError('Ages must decrease strictly and flux cannot increase towards the present.')


def check_results(source, directory):
    import numpy as np
    import pandas as pd
    from inverse_results import InverseHistory

    history = InverseHistory(directory)
    original = pd.read_csv(history.directory / 'input/observations.csv', converters={'well': str})
    for profile in history.profiles:
        compared = history.wells(profile)
        if len(original) != len(compared):
            raise ValueError(f'{profile}: well observations are missing.')
        for column in ('kind', 'well', 'x', 'z'):
            matches = (np.allclose(original[column], compared[column], rtol=0, atol=1e-8)
                       if column in ('x', 'z') else np.array_equal(original[column], compared[column]))
            if not matches:
                raise ValueError(f'{profile}: inconsistent observation {column}.')
        if not np.allclose(original.value, compared.observed, rtol=1e-12):
            raise ValueError(f'{profile}: inconsistent observed value.')
        if not np.allclose(compared.calculated - compared.observed,
                           compared.error * compared.normalized_residual, atol=1e-10):
            raise ValueError(f'{profile}: inconsistent normalized residual.')

    configurations = pd.read_csv(history.directory / 'input/configurations.csv').age_ma
    ages = history.flux.age_ma
    if len(ages) < 2 or ages.iloc[0] != configurations.iloc[0] or ages.iloc[-1] != configurations.iloc[-1]:
        raise ValueError('Recovered flux must span the model ages.')
    if not (np.diff(ages) < 0).all():
        raise ValueError('Recovered flux ages must decrease strictly.')
    status_path = history.directory / 'status.json'
    if (directory / 'internal').is_dir():
        termination = json.loads(status_path.read_text())['termination']
    else:
        summary = (history.directory / 'summary.txt').read_text()
        termination = dict(line.split('=', 1) for line in summary.splitlines() if '=' in line)['termination']
    if termination not in ('measurement_tolerance', 'optimizer_converged', 'limit_reached',
                           'iteration_limit', 'evaluation_limit'):
        raise ValueError(f'Optimizer failed: {termination}')
    pipeline.check_results(source, directory, inverse=True)
    print(f'Verified {len(ages)} flux nodes and {len(original)} observations; '
          f'termination={termination}', flush=True)


class Pipeline(pipeline.Pipeline):
    inverse = True
    validate_options = staticmethod(validate_options)

    def solver_arguments(self, options, internal, nodes):
        from prepare_basin_input import write_csv

        settings = {'snapshots': 'final', **options}
        lower, upper = flux_bounds({**read_defaults(), **settings})
        if nodes:
            if {'flux-init-csv', 'flux-init-aver', 'flux-init-diff'} & settings.keys():
                raise ValueError('Manual nodes require their own starting profile.')
            path = internal / 'initial_nodes.csv'
            write_csv(path, ('age_ma', 'basal_heat_flux_mw_m2'), nodes)
            settings['flux-init-csv'] = str(path)
        if 'flux-init-csv' not in settings:
            check_linear_start(settings, lower, upper)
        guess1d = settings.pop('flux-init-guess1d', 'off') == 'on'
        wells = settings.pop('guess1d-well', '')
        arguments = ['--save-forward', *super().solver_arguments(settings, internal, ())]
        if guess1d:
            arguments.append('--flux-init-guess1d')
            for well in (name.strip() for name in wells.split(',')):
                if well:
                    arguments.extend(('--guess1d-well', well))
        return arguments

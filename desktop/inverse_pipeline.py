"""Desktop orchestration for the existing basin inverse solver and its plots."""
from run_profile import RunProfile
from datetime import datetime
import csv
import json
import math
from pathlib import Path

from pipeline import Pipeline as ForwardPipeline, Cancelled, create_run_directory, self_command, solver_command
from pipeline import read_defaults as native_defaults, validate_input as common_validate_input
from pipeline import check_results as check_field_results
from pipeline import EDITABLE as FORWARD_PARAMETERS, CHOICES as FORWARD_CHOICES, validate_options as validate_forward_options

INVERSE_PARAMETERS = ('parameterization', 'initial-approximation', 'initial-q', 'maxiter', 'maxfev', 'residual-tol')
EDITABLE = (*FORWARD_PARAMETERS, *INVERSE_PARAMETERS)

INVERSE_CHOICES = {
    'parameterization': ['default', 'manual'],
    'initial-approximation': ['constant', 'manual']
}
CHOICES = {**FORWARD_CHOICES, **INVERSE_CHOICES}


def read_defaults():
    defaults = native_defaults(inverse=True)
    defaults.update({
        'parameterization': 'default',
        'initial-approximation': 'constant'
    })
    return defaults


def validate_input(directory):
    common_validate_input(directory, inverse=True)


def validate_options(options):
    if set(options) - set(EDITABLE):
        raise ValueError('Неизвестные параметры: ' + ', '.join(sorted(set(options) - set(EDITABLE))))
    checked = validate_forward_options({key: value for key, value in options.items() if key in FORWARD_PARAMETERS})
    for key, raw in options.items():
        if key in FORWARD_PARAMETERS:
            continue
        if key in INVERSE_CHOICES:
            value = str(raw).strip()
            if value not in INVERSE_CHOICES[key]:
                raise ValueError(f'{key}: выберите одно из {", ".join(INVERSE_CHOICES[key])}')
            checked[key] = value
            continue
        try:
            value = float(str(raw).strip())
        except ValueError:
            raise ValueError(f'{key}: введите число') from None
        if not math.isfinite(value) or (value < 0 if key == 'residual-tol' else value <= 0):
            raise ValueError(f'{key}: недопустимое значение')
        if key == 'initial-q' and not 50 <= value <= 100:
            raise ValueError('initial-q: ожидается от 50 до 100 мВт/м² (границы решателя).')
        if key in ('maxiter', 'maxfev'):
            if not value.is_integer() or value > 2147483647:
                raise ValueError(f'{key}: введите положительное целое число до 2147483647')
            checked[key] = str(int(value))
        else:
            checked[key] = format(value, '.17g')
    return checked

def validate_knots(ages, flux, endpoints=None):
    import numpy as np
    ages, flux = np.asarray(ages, dtype=float), np.asarray(flux, dtype=float)
    if (ages.ndim != 1 or ages.size < 2 or not np.isfinite(ages).all()
            or not (np.diff(ages) < 0).all()):
        raise ValueError('At least two knots with strictly decreasing ages are required.')
    if endpoints is not None and (ages[0], ages[-1]) != tuple(endpoints):
        raise ValueError('Knot endpoints must match the oldest and youngest configurations.')
    if (flux.shape != ages.shape or not np.isfinite(flux).all() or (flux < 50).any()
            or (flux > 100).any() or (np.diff(flux) > 0).any()):
        raise ValueError('Heat flux must stay within 50–100 mW/m² and never increase toward the present.')


def check_results(source, directory):
    import numpy as np
    import pandas as pd
    tables = {name: pd.read_csv(directory / name, float_precision='round_trip') for name in
              ('parameters.csv', 'initial_parameters.csv', 'observations.csv', 'progress.csv')}
    for name, frame in tables.items():
        numbers = frame.select_dtypes(include='number')
        if frame.empty or numbers.empty or not np.isfinite(numbers.to_numpy()).all():
            raise ValueError(f'{name}: отсутствуют или некорректны результаты')
    original = pd.read_csv(directory / 'input/observations.csv')
    compared = tables['observations.csv']
    if len(original) != len(compared):
        raise ValueError('В результатах потеряны скважинные наблюдения')
    for column in ('kind', 'well', 'x', 'z'):
        matches = (np.allclose(original[column], compared[column], rtol=0, atol=1e-8) if column in ('x', 'z')
                   else np.array_equal(original[column].to_numpy(), compared[column].to_numpy()))
        if not matches:
            raise ValueError(f'Наблюдения не совпадают: {column}')
    if not np.allclose(compared.calculated - compared.observed,
                       compared.error * compared.normalized_residual, atol=1e-10):
        raise ValueError('Некорректная нормированная невязка')
    configurations = pd.read_csv(directory / 'input/configurations.csv', float_precision='round_trip')
    knot_file = directory / 'input/flux_knots.csv'
    expected = pd.read_csv(knot_file, float_precision='round_trip') if knot_file.exists() else configurations
    for name in ('initial_parameters.csv', 'parameters.csv'):
        frame = tables[name]
        validate_knots(frame.age_ma, frame.basal_heat_flux_mw_m2,
                       (configurations.age_ma.max(), configurations.age_ma.min()))
        if not np.array_equal(frame.age_ma, expected.age_ma):
            raise ValueError(f'{name}: knot ages differ from the requested parameterization')
    if knot_file.exists() and not np.allclose(tables['initial_parameters.csv'].basal_heat_flux_mw_m2,
                                              expected.basal_heat_flux_mw_m2, rtol=1e-14, atol=0):
        raise ValueError('Initial heat flux differs from the requested curve')
    summary = dict(line.split('=', 1) for line in (directory / 'summary.txt').read_text().splitlines() if '=' in line)
    if summary['termination'] not in ('measurement_tolerance', 'optimizer_converged', 'iteration_limit', 'evaluation_limit', 'limit_reached'):
        raise ValueError('Оптимизатор завершился с ошибкой: ' + summary['termination'])
    check_field_results(source, directory, inverse=True)
    print(f'Verified {len(expected)} parameters and {len(compared)} observations; '
          f'termination={summary["termination"]}', flush=True)


class Pipeline(ForwardPipeline):
    def run(self, source, output, options, run_name=None, *, knots=None):
        source, output = Path(source).resolve(), Path(output).resolve()
        options = validate_options(options)
        if not source.is_dir():
            raise ValueError(f'Input directory does not exist: {source}')
        directory = create_run_directory(source, output, run_name)
        self.directory = directory
        with (directory / 'run.log').open('w', encoding='utf-8', buffering=1) as log:
            def write(message):
                line = f'[{datetime.now().astimezone().isoformat(timespec="seconds")}] {message}'
                log.write(line + '\n')
                self.emit(line)

            profile = RunProfile()

            def stage(key, message):
                profile.stage(key)
                write('STAGE: ' + message)

            status = 'error'
            try:
                stage('validate', 'Validating Excel workbooks')
                self._execute([*self_command(), '--inverse', '--validate', str(source)], write)
                stage('prepare', 'Preparing input data')
                self._execute([*self_command(), '--inverse', '--prepare', str(source), str(directory / 'input')], write)
                settings = dict(read_defaults(), **options)
                settings['snapshots'] = 'final'
                if 'manual' in (settings['parameterization'], settings['initial-approximation']):
                    if not knots:
                        raise ValueError('Manual mode requires a heat flux curve.')
                    import pandas as pd
                    ages = pd.read_csv(directory / 'input/configurations.csv', float_precision='round_trip').age_ma
                    knot_ages, flux = zip(*knots)
                    validate_knots(knot_ages, flux, (ages.max(), ages.min()))
                    if settings['parameterization'] == 'default' and tuple(ages) != knot_ages:
                        raise ValueError('Default knots must match the configuration ages.')
                    path = directory / 'input/flux_knots.csv'
                    with path.open('w', newline='', encoding='utf-8') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(('age_ma', 'basal_heat_flux_mw_m2'))
                        writer.writerows(knots)
                    settings.pop('initial-q', None)
                    settings['initial-parameters'] = str(path)
                (directory / 'configuration.json').write_text(json.dumps(settings, indent=2))
                arguments = [item for key, value in settings.items() if value != 'none' and key not in INVERSE_CHOICES
                             for item in ('--' + key, value)]
                stage('solve', 'Recovering basal heat flux')
                self._execute([*solver_command(inverse=True), str(directory / 'input'), str(directory), '--save-forward', *arguments],
                              write, initialization_timeout=60)
                stage('export', 'Exporting Excel results')
                self._execute([*self_command(), '--inverse', '--export', str(source), str(directory)], write)
                stage('check', 'Checking results')
                self._execute([*self_command(), '--inverse', '--check-results', str(source), str(directory)], write)
                try:
                    profile.save(directory, inverse=True)
                except (OSError, ValueError) as error:
                    write(f'Performance report unavailable: {error}')
                status = 'success'
                write('SUCCESS: Inverse calculation completed; see summary.txt for termination reason')
                return directory
            except Cancelled:
                status = 'cancelled'
                write('CANCELLED: Calculation stopped; partial files are diagnostic only')
                raise
            except Exception as error:
                write(f'ERROR: {error}')
                raise
            finally:
                (directory / 'status.json').write_text(json.dumps({
                    'status': status, 'finished': datetime.now().astimezone().isoformat(),
                    'input': str(source), 'output': str(directory)}, indent=2))

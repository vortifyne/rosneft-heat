"""Inverse history indexed by the solver's forward evaluation number."""
from pathlib import Path


def read_progress(path):
    import numpy as np
    import pandas as pd

    progress = pd.read_csv(path)
    if progress.empty:
        raise ValueError('The solver recorded no forward evaluations.')
    keys = ('iteration', 'evaluation', 'objective')
    if not set(keys).issubset(progress.columns):
        raise ValueError('progress.csv is missing iteration, evaluation or objective.')
    for key in (*keys, 'temperature_rmse_c', 'vitrinite_rmse_pp'):
        if key in progress:
            try:
                progress[key] = pd.to_numeric(progress[key])
            except ValueError as error:
                raise ValueError(f'progress.csv has a non-numeric {key}.') from error
    if not np.isfinite(progress[list(keys)].to_numpy()).all():
        raise ValueError('progress.csv has missing or non-finite required values.')
    for key in ('iteration', 'evaluation'):
        if (progress[key] < 0).any() or (progress[key] % 1 != 0).any():
            raise ValueError(f'progress.csv requires non-negative integer values for {key}.')
    if not progress.evaluation.is_unique:
        raise ValueError('progress.csv has duplicate evaluation numbers.')
    progress['evaluation'] = progress.evaluation.map(int)
    return progress.set_index('evaluation')


def find_history_directory(directory):
    """Find diagnostics for a run or one of its organized XLSX solution folders."""
    directory = Path(directory)
    root = directory.parent if directory.name in ('initial_solution', 'final_solution') else directory
    internal = root / 'internal'
    if internal.is_dir():
        if all((internal / name).is_file()
               for name in ('progress.csv', 'flux_history.csv', 'well_history.csv')):
            return root
        if root == directory:
            return None
    if not (directory / 'progress.csv').is_file():
        return None
    names = (('well_history.csv',) if (directory / 'flux_history.csv').is_file()
             else ('initial_parameters.csv', 'parameters.csv', 'observations.csv'))
    return directory if all((directory / name).is_file() for name in names) else None


class InverseHistory:
    def __init__(self, directory):
        import numpy as np
        import pandas as pd

        directory = Path(directory)
        self.directory = directory / 'internal' if (directory / 'internal').is_dir() else directory
        self.progress = read_progress(self.directory / 'progress.csv')
        if (self.directory / 'flux_history.csv').is_file():
            self.flux = pd.read_csv(self.directory / 'flux_history.csv')
            self._wells = pd.read_csv(self.directory / 'well_history.csv', converters={'well': str})
            self.profiles = ('initial', *(f'eval_{n}' for n in self.progress.index), 'final')
        elif self.directory == directory:
            initial = pd.read_csv(self.directory / 'initial_parameters.csv').set_index('age_ma')
            final = pd.read_csv(self.directory / 'parameters.csv').set_index('age_ma')
            if (not initial.index.is_unique or not final.index.is_unique
                    or not initial.index.sort_values().equals(final.index.sort_values())):
                raise ValueError('Initial and final flux must have the same distinct ages.')
            self.flux = initial[['basal_heat_flux_mw_m2']].rename(columns={'basal_heat_flux_mw_m2': 'initial'})
            self.flux['final'] = final.basal_heat_flux_mw_m2
            self.flux = self.flux.sort_index(ascending=False).reset_index()
            self._wells = pd.read_csv(self.directory / 'observations.csv', converters={'well': str}).assign(profile='final')
            self.profiles = ('final',)
        else:
            raise ValueError('The result is missing flux_history.csv.')
        self._profile_rows = self._wells.groupby('profile', sort=False).indices
        if not set(self.profiles) <= (set(self.flux.columns) & self._profile_rows.keys()):
            raise ValueError('Flux, wells and convergence history have different evaluation numbers.')
        columns = ['x', 'z', 'observed', 'calculated', 'error', 'normalized_residual']
        if (not np.isfinite(self.flux.to_numpy()).all()
                or not np.isfinite(self._wells[columns].to_numpy()).all()):
            raise ValueError('Inverse history contains non-finite results.')

        wells = self._wells
        if wells.well.str.strip().eq('').any():
            raise ValueError('Inverse history contains an unnamed well.')
        if wells.error.lt(0).any():
            raise ValueError('Measurement error cannot be negative.')
        residual = wells.observed - wells.calculated
        ranges = pd.DataFrame({
            'kind': wells.kind, 'well': wells.well,
            'profile_min': np.minimum(wells.observed - wells.error, wells.calculated),
            'profile_max': np.maximum(wells.observed + wells.error, wells.calculated),
            'residual_min': np.minimum(-wells.error, residual),
            'residual_max': np.maximum(wells.error, residual),
        })
        self._profile_ranges = ranges.groupby(['kind', 'well']).agg({
            'profile_min': 'min', 'profile_max': 'max',
            'residual_min': 'min', 'residual_max': 'max',
        }).to_dict('index')
        self._selected_residual_ranges = ranges[wells.profile != 'initial'].groupby(['kind', 'well']).agg({
            'residual_min': 'min', 'residual_max': 'max',
        }).to_dict('index')

    def wells(self, profile):
        return self._wells.iloc[self._profile_rows[profile]]

    def well_limits(self, kind, well, *, residual, include_initial=True):
        ranges = self._selected_residual_ranges if residual and not include_initial else self._profile_ranges
        lower = 'residual_min' if residual else 'profile_min'
        upper = 'residual_max' if residual else 'profile_max'
        limits = ranges[kind, well]
        return limits[lower], limits[upper]

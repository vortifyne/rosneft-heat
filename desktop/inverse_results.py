"""Inverse history indexed by the solver's forward evaluation number."""
from pathlib import Path


class InverseHistory:
    def __init__(self, directory):
        import numpy as np
        import pandas as pd

        directory = Path(directory)
        self.directory = directory / 'internal' if (directory / 'internal').is_dir() else directory
        self.progress = pd.read_csv(self.directory / 'progress.csv').set_index('evaluation', verify_integrity=True)
        if self.progress.empty:
            raise ValueError('The solver recorded no forward evaluations.')
        if (self.directory / 'flux_history.csv').is_file():
            self.flux = pd.read_csv(self.directory / 'flux_history.csv')
            self._wells = pd.read_csv(self.directory / 'well_history.csv', dtype={'well': str})
            self.profiles = ('initial', *(f'eval_{n}' for n in self.progress.index), 'final')
        elif self.directory == directory:
            initial = pd.read_csv(self.directory / 'initial_parameters.csv')
            final = pd.read_csv(self.directory / 'parameters.csv')
            self.flux = initial[['age_ma']].assign(initial=initial.basal_heat_flux_mw_m2,
                                                   final=final.basal_heat_flux_mw_m2)
            self._wells = pd.read_csv(self.directory / 'observations.csv', dtype={'well': str}).assign(profile='final')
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

    def wells(self, profile):
        return self._wells.iloc[self._profile_rows[profile]]

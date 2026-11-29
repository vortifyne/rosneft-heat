"""Basal heat-flux parameterization shared by the editor and inverse solver."""
from dataclasses import dataclass, field

Knots = tuple[tuple[float, float], ...]


@dataclass
class FluxSettings:
    constant: str
    custom_mode: bool = False
    manual_mode: bool = False
    custom: Knots = ()

    # Keep separate manual drafts for configuration ages and custom ages.
    manual: dict[bool, Knots] = field(default_factory=dict)

    def options(self):
        options = {
            'parameterization': 'manual' if self.custom_mode else 'default',
            'initial-approximation': 'manual' if self.manual_mode else 'constant',
        }

        if not self.manual_mode:
            options['initial-q'] = self.constant

        return options

    def initial_knots(self, ages):
        if not (self.custom_mode or self.manual_mode):
            return None

        base = self.custom if self.custom_mode else tuple((age, 75.) for age in ages)
        if self.manual_mode:
            return self.manual.get(self.custom_mode, base)

        return tuple((age, float(self.constant)) for age, _ in base)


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

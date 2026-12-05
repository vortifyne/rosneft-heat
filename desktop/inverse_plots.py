"""Embedded inverse diagnostics and three-slide navigation."""
import math

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PyQt5 import QtCore, QtWidgets

SLIDES = ('Basal heat flux', 'Well temperatures', 'Temperature residuals (observed − calculated)')
INITIAL_COLOR = 'royalblue'
FINAL_COLOR = 'firebrick'
TRIAL_COLOR = 'forestgreen'
ERROR_COLOR = '#d9dde1'


class InversePlots(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self._history = None
        self._slide = 0
        self._rendered = {}
        self._set_initial_residuals = None
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel()
        header.addWidget(self.title, 1)
        self.profile = QtWidgets.QComboBox()
        self.profile.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.profile.setMinimumContentsLength(16)
        self.profile.currentIndexChanged.connect(self._select_profile)
        header.addWidget(self.profile)
        layout.addLayout(header)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        self.show_initial = QtWidgets.QCheckBox('Show initial residual')
        self.show_initial.setStyleSheet('QCheckBox::indicator:unchecked { border: 1px solid #a0a0a0; border-radius: 2px; }')
        self.show_initial.toggled.connect(self._toggle_initial_residuals)
        layout.addWidget(self.show_initial)

        self.stack = QtWidgets.QStackedWidget()
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setAlignment(QtCore.Qt.AlignCenter)
        self.stack.addWidget(self.message)
        for _ in SLIDES:
            figure = Figure(facecolor='#fcfcfc', layout='constrained')
            self.stack.addWidget(FigureCanvasQTAgg(figure))
        layout.addWidget(self.stack, 1)

        navigation = QtWidgets.QHBoxLayout()
        self.previous = QtWidgets.QPushButton('◀')
        self.previous.setAccessibleName('Previous plot')
        self.previous.clicked.connect(lambda: self._show(self._slide - 1))
        self.next = QtWidgets.QPushButton('▶')
        self.next.setAccessibleName('Next plot')
        self.next.clicked.connect(lambda: self._show(self._slide + 1))
        navigation.addStretch()
        navigation.addWidget(self.previous)
        navigation.addWidget(self.next)
        navigation.addStretch()
        layout.addLayout(navigation)
        self.reset('Complete an inverse calculation to see its graphs.')

    def reset(self, message):
        self._history = None
        self._slide = 0
        self._rendered.clear()
        self._set_initial_residuals = None
        self.show_initial.setChecked(True)
        self.show_initial.hide()
        for index in range(1, self.stack.count()):
            self.stack.widget(index).figure.clear()
        self.profile.clear()
        self.profile.setEnabled(False)
        self.metrics.clear()
        self.metrics.hide()
        self.title.clear()
        self.message.setText(message)
        self.stack.setCurrentIndex(0)
        self.previous.setEnabled(False)
        self.next.setEnabled(False)

    def set_history(self, history):
        self._history = history
        with QtCore.QSignalBlocker(self.profile):
            self.profile.addItem('Final result', 'final')
            for profile in history.profiles:
                if profile.startswith('eval_'):
                    self.profile.addItem(f'Evaluation {profile[5:]}', profile)
        self.profile.setEnabled(self.profile.count() > 1)
        self._select_profile()

    def _select_profile(self, *_):
        if self._history is None:
            return
        profile = self.profile.currentData()
        self.metrics.setVisible(profile != 'final')
        if profile != 'final':
            row = self._history.progress.loc[int(profile[5:])]
            text = f'Iteration {int(row.iteration)} · Objective {row.objective:.4g}'
            for key, unit in (('temperature_rmse_c', '°C'), ('vitrinite_rmse_pp', 'pp Ro')):
                if key in row and math.isfinite(row[key]):
                    text += f' · RMSE {row[key]:.4g} {unit}'
            self.metrics.setText(text)
        self._show(self._slide)

    def _show(self, index):
        self._slide = index
        profile = self.profile.currentData()
        self.title.setText(f'{SLIDES[index]}  ({index + 1}/{len(SLIDES)})')
        self.previous.setEnabled(index > 0)
        self.next.setEnabled(index < len(SLIDES) - 1)
        canvas = self.stack.widget(index + 1)
        self.stack.setCurrentWidget(canvas)
        if index != 2:
            self.show_initial.hide()
        elif self._rendered.get(index) == profile:
            self.show_initial.setVisible(self._set_initial_residuals is not None)
        if self._rendered.get(index) == profile:
            return
        figure = canvas.figure
        figure.clear()
        if index == 0:
            plot_flux(figure, self._history.flux, profile)
        else:
            initial = self._history.wells('initial') if 'initial' in self._history.profiles else None
            toggle = plot_temperature(figure, self._history.wells(profile), initial, profile, residual=index == 2)
            if index == 2:
                self._set_initial_residuals = toggle
                self.show_initial.setVisible(toggle is not None)
                if toggle is not None and self.show_initial.isChecked():
                    toggle(True)
        self._rendered[index] = profile
        canvas.draw_idle()

    def _toggle_initial_residuals(self, visible):
        if self._slide == 2 and self._set_initial_residuals is not None:
            self._set_initial_residuals(visible)
            self.stack.currentWidget().draw_idle()


def plot_flux(figure, flux, profile):
    axis = figure.subplots()
    axis.plot(flux.age_ma, flux.initial, '.-', color=INITIAL_COLOR, label='Initial q(t)')
    label = 'Recovered q(t)' if profile == 'final' else f'Evaluation {profile[5:]} q(t)'
    axis.plot(flux.age_ma, flux[profile], '.-', color=FINAL_COLOR if profile == 'final' else TRIAL_COLOR,
              label=label)
    axis.invert_xaxis()
    axis.set(xlabel='Age, Ma', ylabel='Basal heat flux, mW/m²')
    axis.grid(alpha=0.3)
    axis.legend()


def plot_temperature(figure, selected, initial, profile, *, residual=False):
    temperatures = selected[selected.kind == 'temperature'].sort_values(['well', 'z'])
    if temperatures.empty:
        figure.text(0.5, 0.5, 'No temperature observations in this calculation.',
                    ha='center', va='center')
        return
    initial_by_well = {} if initial is None else dict(tuple(
        initial[initial.kind == 'temperature'].sort_values('z').groupby('well')))
    wells = temperatures.groupby('well', sort=False)
    columns = min(5, wells.ngroups)
    rows = math.ceil(wells.ngroups / columns)
    axes = figure.subplots(rows, columns, squeeze=False, sharey=True).ravel()
    color = FINAL_COLOR if profile == 'final' else TRIAL_COLOR
    recovered = 'Recovered q(t)' if profile == 'final' else f'Evaluation {profile[5:]}'
    legend = [Line2D([], [], color=color, label=recovered),
              Patch(facecolor=ERROR_COLOR, label='Measurement error')]
    if initial_by_well and not residual:
        legend.insert(0, Line2D([], [], color=INITIAL_COLOR, label='Initial q(t)'))
    if not residual:
        legend.append(Line2D([], [], color='black', marker='.', linestyle='none', label='Observed'))

    initial_residuals = []
    for index, (axis, (well, points)) in enumerate(zip(axes, wells)):
        start = initial_by_well.get(well)
        if residual:
            axis.fill_betweenx(points.z, -points.error, points.error, color=ERROR_COLOR)
            axis.axvline(0, color='black', linewidth=0.7)
            axis.plot(points.observed - points.calculated, points.z, '.-', color=color, markersize=3)
            if start is not None:
                final_limits = axis.get_xlim()
                line, = axis.plot(start.observed - start.calculated, start.z, '--', color=INITIAL_COLOR,
                                  label='Initial q(t)')
                initial_residuals.append((line, final_limits, axis.get_xlim()))
                line.set_visible(False)
                axis.set_xlim(final_limits)
        else:
            axis.fill_betweenx(points.z, points.observed - points.error, points.observed + points.error,
                               color=ERROR_COLOR)
            if start is not None:
                axis.plot(start.calculated, start.z, color=INITIAL_COLOR)
            axis.plot(points.calculated, points.z, color=color)
            axis.plot(points.observed, points.z, 'k.', markersize=3)
        axis.set(title=str(well), xlabel='Observed − calculated, °C' if residual and columns == 1
                 else 'ΔT, °C' if residual else 'Temperature, °C' if columns == 1 else 'T, °C')
        if index % columns == 0:
            axis.set_ylabel('Depth, m')
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.grid(alpha=0.3)
    for axis in axes[wells.ngroups:]:
        axis.set_visible(False)
    axes[0].invert_yaxis()
    current_legend = figure.legend(handles=legend, loc='outside lower center', ncol=len(legend), fontsize='small')
    if not initial_residuals:
        return None

    def toggle_initial(visible):
        nonlocal current_legend
        for line, final_limits, combined_limits in initial_residuals:
            line.set_visible(visible)
            line.axes.set_xlim(combined_limits if visible else final_limits)
        handles = [initial_residuals[0][0], *legend] if visible else legend
        current_legend.remove()
        current_legend = figure.legend(handles=handles, loc='outside lower center',
                                       ncol=len(handles), fontsize='small')

    return toggle_initial

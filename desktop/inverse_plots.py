"""Embedded inverse diagnostics and slide navigation."""
import math

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from PyQt5 import QtCore, QtWidgets

SLIDES = ('Basal heat flux', 'Well temperatures', 'Temperature residuals (observed − calculated)',
          'Well vitrinite reflectance', 'Ro residuals (observed − calculated)')
WELL_SLIDES = (('temperature', False), ('temperature', True),
               ('reflectance', False), ('reflectance', True))
INITIAL_COLOR = 'royalblue'
FINAL_COLOR = 'firebrick'
TRIAL_COLOR = 'forestgreen'
ERROR_COLOR = '#d9dde1'


class DiagnosticCanvas(FigureCanvasQTAgg):
    rows = 1

    def adjust_layout(self):
        height = max(1, self.height())
        multirow = self.rows > 1
        bottom = min(0.4, 85 / height) if multirow else min(0.4, max(0.24, 66 / height))
        top = max(0.8, min(0.93, 1 - 25 / height))
        self.figure.subplots_adjust(left=0.13, right=0.98, bottom=bottom, top=top,
                                    wspace=0.23, hspace=1 if multirow else 0.6)
        for axis in self.figure.axes:
            locator = axis.xaxis.get_major_locator()
            if type(locator) is MaxNLocator:
                width = axis.bbox.width / self.device_pixel_ratio
                compact = width < 90
                locator.set_params(nbins=2 if compact else 3, min_n_ticks=1 if compact else 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.adjust_layout()


def update_legend_entry(legend, index, line):
    legend.get_texts()[index].set_text(line.get_label())
    legend.legend_handles[index].set_color(line.get_color())


class InversePlots(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self._history = None
        self._slide = 0
        self._rendered = {}
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel()
        self.title.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.title.setWordWrap(True)
        self.title.ensurePolished()
        font = self.title.fontMetrics()
        self.title.setFixedHeight(font.height() + font.lineSpacing())
        header.addWidget(self.title, 1)
        self.profile = QtWidgets.QComboBox()
        self.profile.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.profile.setMinimumContentsLength(16)
        self.profile.currentIndexChanged.connect(self._select_profile)
        header.addWidget(self.profile)
        layout.addLayout(header)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setWordWrap(True)
        self.metrics.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.metrics.ensurePolished()
        font = self.metrics.fontMetrics()
        self.metrics.setFixedHeight(font.height() + font.lineSpacing())
        layout.addWidget(self.metrics)
        self.show_initial = QtWidgets.QCheckBox('Show initial residual')
        self.show_initial.setStyleSheet('QCheckBox::indicator:unchecked { border: 1px solid #a0a0a0; border-radius: 2px; }')
        self.show_initial.toggled.connect(self._toggle_initial_residuals)
        layout.addWidget(self.show_initial)
        for control in (self.metrics, self.show_initial):
            policy = control.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            control.setSizePolicy(policy)

        self.stack = QtWidgets.QStackedWidget()
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setAlignment(QtCore.Qt.AlignCenter)
        self.stack.addWidget(self.message)
        for _ in SLIDES:
            figure = Figure(facecolor='#fcfcfc', layout='none')
            self.stack.addWidget(DiagnosticCanvas(figure))
        self._scroll = None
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
        self.show_initial.setChecked(True)
        self.show_initial.hide()
        for index in range(1, self.stack.count()):
            canvas = self.stack.widget(index)
            canvas.rows = 1
            canvas.figure.clear()
        self.profile.clear()
        self.profile.setEnabled(False)
        self.metrics.clear()
        self.metrics.hide()
        self.title.clear()
        self.message.setText(message)
        self.stack.setCurrentIndex(0)
        self.stack.setMinimumSize(0, 0)
        if self._scroll is not None:
            self._scroll.takeWidget()
            self.layout().replaceWidget(self._scroll, self.stack)
            self._scroll.hide()
            self._scroll.deleteLater()
            self._scroll = None
            self.stack.show()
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
        rendered_profile, update, toggle = self._rendered.get(index, (None, None, None))
        redraw = rendered_profile != profile
        if redraw:
            if update is None or not update(profile):
                figure = canvas.figure
                figure.clear()
                toggle, rows = None, 1
                if index == 0:
                    update = plot_flux(figure, self._history.flux, profile)
                else:
                    kind, residual = WELL_SLIDES[index - 1]
                    update, toggle, rows = plot_wells(figure, self._history, profile, kind, residual=residual)
                canvas.rows = rows
                canvas.adjust_layout()
            self._rendered[index] = (profile, update, toggle)
        if canvas.rows > 1:
            if self._scroll is None:
                self._scroll = QtWidgets.QScrollArea()
                self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
                self._scroll.setWidgetResizable(True)
                self.layout().replaceWidget(self.stack, self._scroll)
                self._scroll.setWidget(self.stack)
                self._scroll.show()
            self.stack.setMinimumSize(550, 150 * canvas.rows + 85)
        elif self._scroll is not None:
            self.stack.setMinimumSize(0, 0)
        self.show_initial.setVisible(toggle is not None)
        if toggle is not None:
            redraw = toggle(self.show_initial.isChecked()) or redraw
        if redraw:
            canvas.draw_idle()

    def _toggle_initial_residuals(self, visible):
        _, _, toggle = self._rendered.get(self._slide, (None, None, None))
        if toggle is not None and toggle(visible):
            self.stack.currentWidget().draw_idle()


def padded_limits(lower, upper):
    padding = 0.05 * (upper - lower or abs(lower) or 1)
    return lower - padding, upper + padding


def plot_flux(figure, flux, profile):
    axis = figure.subplots()
    axis.plot(flux.age_ma, flux.initial, '.-', color=INITIAL_COLOR, label='Initial q(t)')
    line, = axis.plot(flux.age_ma, flux[profile], '.-', label='Recovered q(t)')
    values = flux.drop(columns='age_ma').to_numpy()
    axis.set_ylim(padded_limits(values.min(), values.max()))
    axis.invert_xaxis()
    axis.set(xlabel='Age, Ma', ylabel='Basal heat flux, mW/m²')
    axis.grid(alpha=0.3)
    legend = axis.legend()

    def update(selected):
        line.set_ydata(flux[selected])
        line.set_label('Recovered q(t)' if selected == 'final' else f'Evaluation {selected[5:]} q(t)')
        line.set_color(FINAL_COLOR if selected == 'final' else TRIAL_COLOR)
        update_legend_entry(legend, 1, line)
        return True

    update(profile)
    return update


def plot_wells(figure, history, profile, kind, *, residual):
    def by_depth(selected):
        points = history.wells(selected)
        return points[points.kind == kind].sort_values(['well', 'z']).reset_index(drop=True)

    points_by_depth = by_depth(profile)
    quantity = 'temperature' if kind == 'temperature' else 'vitrinite reflectance'
    if points_by_depth.empty:
        figure.text(0.5, 0.5, f'No {quantity} observations in this calculation.',
                    ha='center', va='center')
        return None, None, 1
    initial_by_well = {}
    if 'initial' in history.profiles:
        initial = history.wells('initial')
        initial_by_well = dict(tuple(initial[initial.kind == kind].sort_values('z').groupby('well')))
    wells = points_by_depth.groupby('well', sort=False)
    columns = min(5, wells.ngroups)
    rows = math.ceil(wells.ngroups / columns)
    axes = figure.subplots(rows, columns, squeeze=False, sharey=True).ravel()
    color = FINAL_COLOR if profile == 'final' else TRIAL_COLOR
    symbol, units, residual_units = ('T', '°C', '°C') if kind == 'temperature' else ('Ro', '%', 'pp')
    recovered = 'Recovered q(t)' if profile == 'final' else f'Evaluation {profile[5:]}'
    recovered_handle = Line2D([], [], color=color, label=recovered)
    legend = [recovered_handle, Patch(facecolor=ERROR_COLOR, label='Measurement error')]
    if initial_by_well and not residual:
        legend.insert(0, Line2D([], [], color=INITIAL_COLOR, label='Initial q(t)'))
    if not residual:
        legend.append(Line2D([], [], color='black', marker='.', linestyle='none', label='Observed'))

    initial_residuals = []
    calculated_lines = []
    for index, (axis, (well, points)) in enumerate(zip(axes, wells)):
        start = initial_by_well.get(well)
        bounds = history.well_limits(kind, well, residual=residual, include_initial=not residual)
        axis.set_xlim(padded_limits(*bounds))
        if residual:
            axis.fill_betweenx(points.z, -points.error, points.error, color=ERROR_COLOR)
            axis.axvline(0, color='black', linewidth=0.7)
            line, = axis.plot(points.observed - points.calculated, points.z, '.-', color=color, markersize=3)
            calculated_lines.append((line, points.index.to_numpy()))
            if start is not None:
                line, = axis.plot(start.observed - start.calculated, start.z, '--', color=INITIAL_COLOR,
                                  label='Initial q(t)')
                visible_bounds = history.well_limits(kind, well, residual=True)
                initial_residuals.append((line, axis.get_xlim(), padded_limits(*visible_bounds)))
                line.set_visible(False)
        else:
            axis.fill_betweenx(points.z, points.observed - points.error, points.observed + points.error,
                               color=ERROR_COLOR)
            if start is not None:
                axis.plot(start.calculated, start.z, color=INITIAL_COLOR)
            line, = axis.plot(points.calculated, points.z, color=color)
            calculated_lines.append((line, points.index.to_numpy()))
            axis.plot(points.observed, points.z, 'k.', markersize=3)
        xlabel = f'Δ{symbol}, {residual_units}' if residual else f'{symbol}, {units}'
        axis.set(title=str(well), xlabel=xlabel)
        if index % columns == 0:
            axis.set_ylabel('Depth, m')
        axis.xaxis.set_major_locator(MaxNLocator(3, prune='both'))
        axis.tick_params(axis='x', labelsize='small')
        axis.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        axis.grid(alpha=0.3)
    for axis in axes[wells.ngroups:]:
        axis.set_visible(False)
    axes[0].invert_yaxis()
    current_legend = figure.legend(handles=legend, loc='lower center', ncol=len(legend), fontsize='small')
    showing_initial = False
    observation_columns = ['well', 'z', 'observed', 'error']
    observations = points_by_depth[observation_columns]

    def update(selected):
        points = by_depth(selected)
        if not observations.equals(points[observation_columns]):
            return False
        values = (points.observed - points.calculated if residual else points.calculated).to_numpy()
        color = FINAL_COLOR if selected == 'final' else TRIAL_COLOR
        recovered_handle.set_color(color)
        recovered_handle.set_label('Recovered q(t)' if selected == 'final' else f'Evaluation {selected[5:]}')
        for line, indices in calculated_lines:
            line.set_xdata(values[indices])
            line.set_color(color)
        legend_index = int(showing_initial or (bool(initial_by_well) and not residual))
        update_legend_entry(current_legend, legend_index, recovered_handle)
        return True

    def toggle_initial(visible):
        nonlocal current_legend, showing_initial
        if visible == showing_initial:
            return False
        showing_initial = visible
        for line, final_limits, combined_limits in initial_residuals:
            line.set_visible(visible)
            line.axes.set_xlim(combined_limits if visible else final_limits)
        handles = [initial_residuals[0][0], *legend] if visible else legend
        current_legend.remove()
        current_legend = figure.legend(handles=handles, loc='lower center',
                                       ncol=len(handles), fontsize='small')
        return True

    return update, toggle_initial if initial_residuals else None, rows

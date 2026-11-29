"""Interactive editor for the inverse solver's piecewise-linear heat flux."""
import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from flux_parameters import FluxSettings, validate_knots


class FluxPlot(pg.PlotWidget):
    changed = QtCore.pyqtSignal()
    selected = QtCore.pyqtSignal(int)

    def __init__(self, knots, edit_ages):
        super().__init__()
        self.ages, self.flux = np.array(knots, dtype=float).T.copy()
        self.edit_ages = edit_ages
        self.drag_index = None
        self.selected_index = -1
        self.edit_values = True
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.getViewBox().invertX()
        self.setLabel('bottom', 'Age (Ma)')
        self.setLabel('left', 'Basal heat flux (mW/m²)')
        self.setRange(xRange=(self.ages[-1], self.ages[0]), yRange=(50, 100), padding=.05)
        self.curve = self.plot(pen='#bbbbbb', symbol='o', symbolSize=9,
                               symbolPen=None, symbolBrush='#65cc89')
        self.ring = self.plot(pen=None, symbol='o', symbolSize=16,
                              symbolPen=pg.mkPen('#51c6ff', width=2), symbolBrush=pg.mkBrush(0, 0, 0, 0))
        self._ring_point = None
        self.redraw()

    def highlight(self, index):
        self.selected_index = index
        point = (self.ages[index], self.flux[index]) if 0 <= index < len(self.ages) else None
        if point != self._ring_point:
            self._ring_point = point
            self.ring.setData(self.ages[index:index+1], self.flux[index:index+1])

    def select(self, index):
        self.highlight(index)
        self.selected.emit(index)

    def redraw(self):
        self.curve.setData(self.ages, self.flux)
        self.highlight(self.selected_index)
        self.changed.emit()

    def mousePressEvent(self, event):
        view = self.getViewBox()
        scene_pos = self.mapToScene(event.pos())
        if not view.sceneBoundingRect().contains(scene_pos):
            return super().mousePressEvent(event)
        point = view.mapSceneToView(scene_pos)
        dx, dy = view.viewPixelSize()
        distances = ((self.ages - point.x()) / dx)**2 + ((self.flux - point.y()) / dy)**2
        index = int(distances.argmin())
        hit = distances[index] <= 9**2
        if event.button() == QtCore.Qt.RightButton:
            if hit and self.edit_ages and 0 < index < len(self.ages) - 1:
                self.ages = np.delete(self.ages, index)
                self.flux = np.delete(self.flux, index)
                self.selected_index = -1
                self.redraw()
                self.select(-1)
        elif event.button() == QtCore.Qt.LeftButton:
            if hit:
                self.select(index)
                if self.edit_values or self.edit_ages:
                    self.drag_index = index
            elif self.edit_ages and self.ages[-1] < point.x() < self.ages[0]:
                index = np.searchsorted(-self.ages, -point.x())
                if self.ages[index] != point.x():
                    self.ages = np.insert(self.ages, index, point.x())
                    flux = point.y() if self.edit_values else self.flux[0]
                    self.flux = np.insert(self.flux, index, flux)
                    self.drag_index = index
                    self.redraw()
                    self.select(index)
        event.accept()

    def mouseMoveEvent(self, event):
        index = self.drag_index
        if index is None:
            return super().mouseMoveEvent(event)
        point = self.getViewBox().mapSceneToView(self.mapToScene(event.pos()))
        if (self.edit_ages and 0 < index < len(self.ages) - 1
                and self.ages[index - 1] > point.x() > self.ages[index + 1]):
            self.ages[index] = point.x()
        if self.edit_values:
            self.flux[index] = np.clip(point.y(), *self.viewRange()[1])
        self.redraw()
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.drag_index is None:
            return super().mouseReleaseEvent(event)
        self.drag_index = None
        event.accept()


class CoordinateField(QtWidgets.QDoubleSpinBox):
    def __init__(self):
        super().__init__()
        self.setLocale(QtCore.QLocale.c())
        self.setDecimals(4)
        self.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.setKeyboardTracking(False)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)

    def textFromValue(self, value):
        return f'{value:.4f}'.rstrip('0').rstrip('.')


class FluxDialog(QtWidgets.QDialog):
    def __init__(self, ages, settings, parent):
        super().__init__(parent)
        self.setWindowTitle('Edit parameterization')
        self.resize(1050, 460)
        self.ages = ages
        self.custom = settings.custom or ((ages[0], 75.), (ages[-1], 75.))
        self.manual = dict(settings.manual)
        if settings.custom and settings.custom_mode and settings.manual_mode:
            self.manual.setdefault(True, settings.custom)
        layout = QtWidgets.QVBoxLayout(self)
        self.setStyleSheet("""
            QLineEdit#constantFlux, QDoubleSpinBox {
                background: #272a2d; color: white; border: 1px solid #e2e4e6;
                border-radius: 4px; padding: 3px 5px;
            }
            QDoubleSpinBox:read-only { background: #202224; color: #c2c4c6; border-color: #606468; }
            QLineEdit#constantFlux:focus, QDoubleSpinBox:focus { border-color: #51c6ff; }
            QSplitter::handle { background: #55595c; }
        """)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        layout.addWidget(self.splitter, 1)
        tree = QtWidgets.QWidget()
        sidebar = QtWidgets.QVBoxLayout(tree)
        sidebar.setContentsMargins(0, 0, 0, 0)
        charts = QtWidgets.QWidget()
        panel = QtWidgets.QVBoxLayout(charts)
        panel.setContentsMargins(0, 0, 0, 0)
        self.splitter.addWidget(tree)
        self.splitter.addWidget(charts)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([165, 850])
        sidebar.addWidget(QtWidgets.QLabel('Knots'))
        self.nodes = QtWidgets.QListWidget()
        self.nodes.setMinimumWidth(85)
        self.nodes.setStyleSheet('QListWidget::item:selected { border: 1px solid #51c6ff; color: white; }')
        sidebar.addWidget(self.nodes)
        self.parameter_mode = QtWidgets.QComboBox()
        self.parameter_mode.addItems(['Configuration ages', 'Custom knots'])
        self.parameter_mode.setCurrentIndex(int(settings.custom_mode))
        self.initial_mode = QtWidgets.QComboBox()
        self.initial_mode.addItems(['Constant', 'Manual curve'])
        self.initial_mode.setCurrentIndex(int(settings.manual_mode))
        self.constant = QtWidgets.QLineEdit(settings.constant)
        self.constant.setObjectName('constantFlux')
        controls = QtWidgets.QHBoxLayout()
        for title, mode in (('Flux parameterization', self.parameter_mode),
                            ('Initial heat flux', self.initial_mode)):
            controls.addWidget(QtWidgets.QLabel(title))
            controls.addWidget(mode, 1)
        controls.addWidget(self.constant, 1)
        panel.addLayout(controls)
        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        panel.addWidget(self.hint)
        self.plot = FluxPlot(self.custom, settings.custom_mode)
        panel.addWidget(self.plot, 1)
        self.coordinates = QtWidgets.QWidget()
        policy = self.coordinates.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.coordinates.setSizePolicy(policy)
        fields = QtWidgets.QFormLayout(self.coordinates)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.flux_field, self.age_field = CoordinateField(), CoordinateField()
        self.flux_field.setRange(-1e100, 1e100)
        self.age_field.setRange(ages[-1], ages[0])
        fields.addRow('Flux (mW/m²)', self.flux_field)
        fields.addRow('Age (Ma)', self.age_field)
        panel.addWidget(self.coordinates)
        self.message = QtWidgets.QLabel()
        layout.addWidget(self.message)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        for button in self.buttons.buttons():
            button.setAutoDefault(False)
            button.setDefault(False)
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.plot.selected.connect(self.select_node)
        self.nodes.currentRowChanged.connect(self.select_node)
        self.plot.changed.connect(self.curve_edited)
        self.parameter_mode.currentIndexChanged.connect(self.change_parameterization)
        self.initial_mode.currentIndexChanged.connect(self.refresh_curve)
        self.constant.textChanged.connect(self.refresh_curve)
        self.flux_field.valueChanged.connect(self.edit_flux)
        self.age_field.valueChanged.connect(self.edit_age)
        self.refresh_curve()

    def change_parameterization(self):
        self.plot.selected_index = -1
        self.refresh_curve()

    def refresh_curve(self):
        plot = self.plot
        plot.edit_ages = bool(self.parameter_mode.currentIndex())
        plot.edit_values = bool(self.initial_mode.currentIndex())
        self.constant.setVisible(not plot.edit_values)
        try:
            constant = float(self.constant.text())
        except ValueError:
            constant = np.nan

        ages = [age for age, _ in self.custom] if plot.edit_ages else self.ages
        plot.ages = np.array(ages, dtype=float)

        if plot.edit_values:
            saved = self.manual.get(plot.edit_ages)

            if saved is not None:
                plot.flux = np.array([flux for _, flux in saved], dtype=float)
            else:
                plot.flux = np.full(len(ages), constant if np.isfinite(constant) else 75.)
        else:
            plot.flux = np.full(len(ages), constant)
        if plot.edit_ages:
            hint = 'Click to add a knot, right-click to remove it. Endpoint ages are fixed.'
            hint += ' Drag to change age and flux.' if plot.edit_values else ' Drag horizontally to change age.'
        else:
            hint = 'Configuration ages are fixed.'

            if plot.edit_values:
                hint += ' Drag vertically to change flux.'

        self.hint.setText(hint)

        with QtCore.QSignalBlocker(plot):
            plot.redraw()

        self.update_controls()

    def curve_edited(self):
        plot = self.plot
        knots = tuple(zip(plot.ages.tolist(), plot.flux.tolist()))

        if plot.edit_ages:
            self.custom = knots
            # Move the manual draft with its knots when editing ages in "constant" mode
            if not plot.edit_values and True in self.manual:
                old_ages, old_flux = np.asarray(self.manual[True]).T

                if len(old_ages) != len(knots):
                    old_flux = np.interp(plot.ages, old_ages[::-1], old_flux[::-1])

                self.manual[True] = tuple(zip(plot.ages.tolist(), old_flux.tolist()))
        if plot.edit_values:
            self.manual[plot.edit_ages] = knots
        self.update_controls()

    def update_controls(self):
        count = len(self.plot.ages)
        if self.nodes.count() != count:
            with QtCore.QSignalBlocker(self.nodes):
                self.nodes.clear()
                self.nodes.addItems(['Left boundary', *(f'Knot {i}' for i in range(1, count-1)), 'Right boundary'])
        self.select_node(self.plot.selected_index)
        self.validate()

    def select_node(self, index):
        with QtCore.QSignalBlocker(self.nodes):
            self.nodes.setCurrentRow(index)
        plot = self.plot
        plot.highlight(index)
        selected = 0 <= index < len(plot.ages)
        self.coordinates.setVisible(selected)
        if selected:
            self.flux_field.setReadOnly(not plot.edit_values)
            self.age_field.setReadOnly(not (plot.edit_ages and 0 < index < len(plot.ages)-1))
            for field, value in ((self.age_field, plot.ages[index]), (self.flux_field, plot.flux[index])):
                with QtCore.QSignalBlocker(field):
                    if np.isfinite(value):
                        field.setValue(value)
                    else:
                        field.clear()

    def edit_age(self, value):
        plot = self.plot
        index = plot.selected_index

        if not plot.edit_ages or not 0 < index < len(plot.ages)-1:
            return
        if not plot.ages[index-1] > value > plot.ages[index+1]:
            self.select_node(index)
            self.message.setText('Age must lie strictly between the adjacent knots.')
            return

        plot.ages[index] = value
        plot.redraw()

    def edit_flux(self, value):
        plot = self.plot

        if plot.edit_values and plot.selected_index >= 0:
            plot.flux[plot.selected_index] = value
            plot.redraw()

    def validate(self):
        try:
            validate_knots(self.plot.ages, self.plot.flux)
            error = ''
        except ValueError as exc:
            error = str(exc)

        self.message.setText(error or f'{len(self.plot.ages)} knots')
        self.buttons.button(QtWidgets.QDialogButtonBox.Save).setEnabled(not error)
        return not error

    def accept(self):
        if self.validate():
            super().accept()

    def settings(self):
        manual = dict(self.manual)
        if self.plot.edit_values:
            manual[self.plot.edit_ages] = tuple(zip(self.plot.ages.tolist(), self.plot.flux.tolist()))

        return FluxSettings(
            constant=self.constant.text(),
            custom_mode=bool(self.parameter_mode.currentIndex()),
            manual_mode=bool(self.initial_mode.currentIndex()),
            custom=self.custom,
            manual=manual,
        )

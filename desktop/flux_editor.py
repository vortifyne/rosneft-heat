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
                if self.edit_values:
                    self.drag_index = index
            elif self.edit_ages and self.ages[-1] < point.x() < self.ages[0]:
                index = np.searchsorted(-self.ages, -point.x())
                if self.ages[index] != point.x():
                    self.ages = np.insert(self.ages, index, point.x())
                    self.flux = np.insert(self.flux, index, point.y())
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
        self.setDecimals(14)
        self.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.setKeyboardTracking(False)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)

    def textFromValue(self, value):
        return np.format_float_positional(value, trim='-')


class FluxDialog(QtWidgets.QDialog):
    def __init__(self, ages, settings, parent):
        super().__init__(parent)
        self.setWindowTitle('Edit parameterization')
        self.resize(1050, 460)
        self.ages = ages
        self.custom = settings.custom or ((ages[0], 75.), (ages[-1], 75.))
        self.manual = dict(settings.manual)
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
        panels = QtWidgets.QHBoxLayout(charts)
        panels.setContentsMargins(0, 0, 0, 0)
        self.splitter.addWidget(tree)
        self.splitter.addWidget(charts)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([165, 850])
        sidebar.addWidget(QtWidgets.QLabel('Knots'))
        self.nodes = QtWidgets.QListWidget()
        self.nodes.setMinimumWidth(85)
        self.nodes.setStyleSheet('QListWidget::item:selected { border: 1px solid #51c6ff; color: white; }')
        sidebar.addWidget(self.nodes)
        self.coordinates = {}
        self.fields = {}
        self.hints = {}
        self.parameter_mode = QtWidgets.QComboBox()
        self.parameter_mode.addItems(['Configuration ages', 'Custom knots'])
        self.parameter_mode.setCurrentIndex(int(settings.custom_mode))
        self.initial_mode = QtWidgets.QComboBox()
        self.initial_mode.addItems(['Constant', 'Manual curve'])
        self.initial_mode.setCurrentIndex(int(settings.manual_mode))
        self.constant = QtWidgets.QLineEdit(settings.constant)
        self.constant.setObjectName('constantFlux')
        self.left = FluxPlot(self.custom, True)
        self.right = FluxPlot(self.custom, False)
        for title, mode, plot, hint in (
                ('Flux parameterization', self.parameter_mode, self.left,
                 'Click to select. In custom mode, click to add or right-click to remove.'),
                ('Initial heat flux', self.initial_mode, self.right,
                 'In manual mode, drag a knot vertically to set its flux.')):
            panel = QtWidgets.QVBoxLayout()
            panels.addLayout(panel, 1)

            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(title))
            row.addWidget(mode, 1)
            if plot is self.right:
                row.addWidget(self.constant, 1)
            panel.addLayout(row)
            label = QtWidgets.QLabel(hint)
            label.setWordWrap(True)
            self.hints[plot] = label
            panel.addWidget(label)
            panel.addWidget(plot, 1)
            coordinates = QtWidgets.QWidget()
            policy = coordinates.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            coordinates.setSizePolicy(policy)
            fields = QtWidgets.QFormLayout(coordinates)
            fields.setContentsMargins(0, 0, 0, 0)
            fields.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
            flux, age = CoordinateField(), CoordinateField()
            flux.setRange(-1e100, 1e100)
            age.setRange(ages[-1], ages[0])
            fields.addRow('Flux (mW/m²)', flux)
            fields.addRow('Age (Ma)', age)
            flux.valueChanged.connect(lambda value, p=plot: self.edit_coordinate(p, False, value))
            age.valueChanged.connect(lambda value, p=plot: self.edit_coordinate(p, True, value))
            self.fields[plot] = flux, age
            self.coordinates[plot] = coordinates
            panel.addWidget(coordinates)
            if plot is self.right:
                self.right_spacer = QtWidgets.QWidget()
                panel.addWidget(self.right_spacer, 1)
        self.message = QtWidgets.QLabel()
        layout.addWidget(self.message)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        for button in self.buttons.buttons():
            button.setAutoDefault(False)
            button.setDefault(False)
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.left.selected.connect(self.select_node)
        self.right.selected.connect(self.select_node)
        self.nodes.currentRowChanged.connect(self.select_node)
        self.left.changed.connect(self.update_right)
        self.right.changed.connect(self.right_edited)
        self.parameter_mode.currentIndexChanged.connect(self.update_left)
        self.initial_mode.currentIndexChanged.connect(self.update_right)
        self.constant.textChanged.connect(self.update_right)
        self.update_left()

    def update_left(self):
        custom = bool(self.parameter_mode.currentIndex())
        knots = self.custom if custom else tuple((age, 75.) for age in self.ages)
        self.left.ages, self.left.flux = np.array(knots).T.copy()
        self.left.edit_values = self.left.edit_ages = custom
        self.left.select(-1)
        self.left.redraw()

    def update_right(self):
        custom = bool(self.parameter_mode.currentIndex())
        ages = self.left.ages
        if custom:
            self.custom = tuple(zip(ages.tolist(), self.left.flux.tolist()))
        manual_mode = bool(self.initial_mode.currentIndex())
        self.constant.setVisible(not manual_mode)
        self.right.setVisible(manual_mode)
        self.right_spacer.setVisible(not manual_mode)
        self.hints[self.right].setVisible(manual_mode)
        self.hints[self.left].setVisible(custom)
        self.right.edit_values = manual_mode
        self.right.ages = ages.copy()
        saved = self.manual.get(custom)
        if saved:
            old_ages, old_flux = np.asarray(saved).T
            if len(ages) == len(old_ages):
                manual_flux = old_flux
            else:
                manual_flux = np.interp(ages, old_ages[::-1], old_flux[::-1])
            # Keep the manual draft on the current knots even while Constant is shown.
            self.manual[custom] = tuple(zip(ages.tolist(), manual_flux.tolist()))
        else:
            manual_flux = self.left.flux
        if manual_mode:
            self.right.flux = manual_flux.copy()
        else:
            try:
                value = float(self.constant.text())
            except ValueError:
                value = float('nan')
            self.right.flux = np.full(len(ages), value)
        if manual_mode:
            with QtCore.QSignalBlocker(self.right):
                self.right.redraw()
        if self.nodes.count() != len(ages):
            with QtCore.QSignalBlocker(self.nodes):
                self.nodes.clear()
                self.nodes.addItems(['Left boundary', *(f'Knot {i}' for i in range(1, len(ages)-1)), 'Right boundary'])
        self.select_node(self.left.selected_index)
        self.validate()

    def select_node(self, index):
        with QtCore.QSignalBlocker(self.nodes):
            self.nodes.setCurrentRow(index)
        for plot in (self.left, self.right):
            plot.highlight(index)
            selected = 0 <= index < len(plot.ages)
            self.coordinates[plot].setVisible(selected and (plot is self.left or plot.edit_values))
            if selected:
                flux, age = self.fields[plot]
                flux.setReadOnly(not plot.edit_values)
                age.setReadOnly(not (plot.edit_ages and 0 < index < len(plot.ages)-1))
                for field, value in ((age, plot.ages[index]), (flux, plot.flux[index])):
                    if np.isfinite(value):
                        with QtCore.QSignalBlocker(field):
                            field.setValue(value)

    def edit_coordinate(self, plot, is_age, value):
        index = plot.selected_index
        if index < 0 or not plot.edit_values:
            return
        if is_age:
            ages = self.left.ages
            if not plot.edit_ages or not 0 < index < len(ages)-1:
                return
            if not ages[index-1] > value > ages[index+1]:
                self.select_node(index)
                self.message.setText('Age must lie strictly between the adjacent knots.')
                return
            ages[index] = value
            self.left.redraw()
        else:
            plot.flux[index] = value
            plot.redraw()

    @staticmethod
    def curve(plot):
        return tuple(zip(plot.ages.tolist(), plot.flux.tolist()))

    def right_edited(self):
        self.manual[bool(self.parameter_mode.currentIndex())] = self.curve(self.right)
        self.select_node(self.right.selected_index)
        self.validate()

    def validate(self):
        try:
            validate_knots(self.right.ages, self.right.flux)
            error = ''
        except ValueError as exc:
            error = str(exc)
        self.message.setText(error or f'{len(self.right.ages)} knots')
        self.buttons.button(QtWidgets.QDialogButtonBox.Save).setEnabled(not error)
        return not error

    def accept(self):
        if self.validate():
            super().accept()

    def settings(self):
        return FluxSettings(
            constant=self.constant.text(),
            custom_mode=bool(self.parameter_mode.currentIndex()),
            manual_mode=bool(self.initial_mode.currentIndex()),
            custom=self.custom,
            manual=self.manual,
        )

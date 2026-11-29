"""Interactive editor for the inverse solver's piecewise-linear heat flux."""
import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from inverse_pipeline import validate_knots


class FluxPlot(pg.PlotWidget):
    changed = QtCore.pyqtSignal()

    def __init__(self, knots, edit_ages):
        super().__init__()
        self.ages, self.flux = np.array(knots, dtype=float).T.copy()
        self.edit_ages = edit_ages
        self.drag_index = None
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.getViewBox().invertX()
        self.setLabel('bottom', 'Age (Ma)')
        self.setLabel('left', 'Basal heat flux (mW/m²)')
        self.setRange(xRange=(self.ages[-1], self.ages[0]), yRange=(50, 100), padding=.05)
        self.curve = self.plot(pen='#bbbbbb', symbol='o', symbolSize=9,
                               symbolPen=None, symbolBrush='#65cc89')
        self.redraw()

    def redraw(self):
        self.curve.setData(self.ages, self.flux)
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
                self.redraw()
        elif event.button() == QtCore.Qt.LeftButton:
            if hit:
                self.drag_index = index
            elif self.edit_ages and self.ages[-1] < point.x() < self.ages[0]:
                index = np.searchsorted(-self.ages, -point.x())
                if self.ages[index] != point.x():
                    self.ages = np.insert(self.ages, index, point.x())
                    self.flux = np.insert(self.flux, index, point.y())
                    self.drag_index = index
                    self.redraw()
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


class FluxDialog(QtWidgets.QDialog):
    def __init__(self, knots, edit_ages, parent):
        super().__init__(parent)
        self.setWindowTitle('Flux parameterization' if edit_ages else 'Initial heat flux')
        self.resize(720, 440)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(
            'Click to add a knot, drag to move it, right-click to remove it. Endpoint ages are fixed.'
            if edit_ages else 'Drag knots vertically to set the initial heat flux.'))
        self.plot = FluxPlot(knots, edit_ages)
        layout.addWidget(self.plot)
        self.message = QtWidgets.QLabel()
        layout.addWidget(self.message)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.plot.changed.connect(self.validate)
        self.validate()

    def validate(self):
        try:
            validate_knots(self.plot.ages, self.plot.flux)
            error = ''
        except ValueError as exc:
            error = str(exc)
        self.message.setText(error or f'{len(self.plot.ages)} knots')
        self.buttons.button(QtWidgets.QDialogButtonBox.Save).setEnabled(not error)

    def knots(self):
        return tuple(zip(self.plot.ages.tolist(), self.plot.flux.tolist()))

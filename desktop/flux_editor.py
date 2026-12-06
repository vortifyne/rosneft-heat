"""Edit initial flux values on the fixed configuration ages from Depth.xlsx."""
import numpy as np
from PyQt5 import QtCore, QtWidgets

from inverse_pipeline import check_nodes, finite_number
from plot_theme import pg


class FluxEditor(QtWidgets.QDialog):
    def __init__(self, ages, bounds, initial, nodes, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Initial flux nodes')
        self.resize(800, 480)
        self._ages = ages
        self._bounds = bounds
        self._nodes = dict(nodes)
        self._selected = None
        self._drag_offset = None
        self._plot = pg.PlotWidget()
        self._plot.setMinimumHeight(180)
        self._plot.setLabel('bottom', 'Age', units='Ma')
        self._plot.setLabel('left', 'Basal heat flux, mW/m²')
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.setMenuEnabled(False)
        self._plot.getPlotItem().hideButtons()
        self._plot.invertX()
        self._plot.setRange(xRange=(ages[-1], ages[0]), yRange=bounds, padding=0.05)
        pen = pg.mkPen('#808080', style=QtCore.Qt.DashLine)
        visible_flux = self._plot.getViewBox().viewRange()[1]
        guides = pg.PlotCurveItem(np.repeat(ages, 2), np.tile(visible_flux, len(ages)),
                                  pen=pen, connect='pairs')
        self._plot.addItem(guides, ignoreBounds=True)
        self._line = self._plot.plot(pen='#7aa2ff', symbol='o', symbolBrush='#7aa2ff', symbolSize=8)
        self._marker = self._plot.plot(pen=None, symbol='o', symbolSize=12,
                                      symbolBrush='#f6bc53', symbolPen=None)
        self._plot.scene().sigMouseClicked.connect(self._click)
        self._plot.viewport().installEventFilter(self)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel('Click a dashed line to add a node. Drag a node up or down to change its flux.'))
        layout.addWidget(self._plot, 1)
        fields = QtWidgets.QHBoxLayout()
        fields.addWidget(QtWidgets.QLabel('Flux, mW/m²'))
        self._flux = QtWidgets.QLineEdit()
        self._flux.editingFinished.connect(self._edit_flux)
        fields.addWidget(self._flux, 1)
        self._remove = QtWidgets.QPushButton('Remove node')
        self._remove.clicked.connect(self._remove_node)
        fields.addWidget(self._remove)
        layout.addLayout(fields)
        self._message = QtWidgets.QLabel()
        self._message.setWordWrap(True)
        self._message.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        layout.addWidget(self._message)
        self._message.ensurePolished()
        self._message.setFixedHeight(2 * self._message.fontMetrics().lineSpacing())
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if not nodes:
            average, drop = initial
            self._nodes = {ages[0]: average + drop / 2, ages[-1]: average - drop / 2}
        self._select(ages[0])

    def nodes(self):
        return tuple(sorted(self._nodes.items(), reverse=True))

    def _select(self, age):
        self._selected = age
        self._flux.setText(f'{self._nodes[age]:.4f}')
        self._remove.setEnabled(age not in (self._ages[0], self._ages[-1]))
        self._update()

    def _update(self):
        nodes = self.nodes()
        ages, values = zip(*nodes)
        self._line.setData(np.asarray(ages), np.asarray(values))
        self._marker.setData([self._selected], [self._nodes[self._selected]])
        try:
            check_nodes(self._ages, nodes, *self._bounds)
        except ValueError as error:
            self._message.setText(str(error))
        else:
            self._message.clear()

    def eventFilter(self, watched, event):
        if watched is not self._plot.viewport():
            return super().eventFilter(watched, event)
        kind = event.type()
        view = self._plot.getViewBox()
        if kind == QtCore.QEvent.MouseButtonPress and event.button() == QtCore.Qt.LeftButton:
            position = self._plot.mapToScene(event.pos())
            if view.sceneBoundingRect().contains(position):
                transform = self._plot.viewportTransform()

                def distance(node):
                    point = view.mapViewToScene(QtCore.QPointF(*node))
                    return (transform.map(point) - event.localPos()).manhattanLength()

                node = min(self._nodes.items(), key=distance)
                if distance(node) <= 10:
                    self._plot.setFocus(QtCore.Qt.MouseFocusReason)
                    self._select(node[0])
                    self._drag_offset = self._nodes[node[0]] - view.mapSceneToView(position).y()
                    return True
        elif self._drag_offset is not None:
            if kind == QtCore.QEvent.MouseMove and event.buttons() & QtCore.Qt.LeftButton:
                scene = self._plot.mapToScene(event.pos())
                flux = view.mapSceneToView(scene).y() + self._drag_offset
                lower, upper = self._bounds
                flux = min(upper, max(lower, flux))
                if flux != self._nodes[self._selected]:
                    self._nodes[self._selected] = flux
                    self._flux.setText(f'{flux:.4f}')
                    self._update()
                return True
            if kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
                self._drag_offset = None
                return True
        return super().eventFilter(watched, event)

    def _click(self, event):
        view = self._plot.getViewBox()
        position = event.scenePos()
        if event.button() != QtCore.Qt.LeftButton or not view.sceneBoundingRect().contains(position):
            return
        transform = self._plot.viewportTransform()
        x_px = transform.map(position).x()

        def distance(age):
            scene = view.mapViewToScene(QtCore.QPointF(age, 0))
            return abs(transform.map(scene).x() - x_px)

        age = min(self._ages, key=distance)
        if distance(age) > 7:
            return
        if age not in self._nodes:
            flux = view.mapSceneToView(position).y()
            low, high = self._bounds
            self._nodes[age] = min(high, max(low, flux))
        self._select(age)

    def _edit_flux(self):
        value = self._flux.text()
        try:
            flux = finite_number('Flux', value)
        except ValueError as error:
            self._message.setText(str(error))
            return False
        if value != f'{self._nodes[self._selected]:.4f}':
            self._nodes[self._selected] = flux
            self._flux.setText(f'{flux:.4f}')
        self._update()
        return True

    def _remove_node(self):
        if self._remove.isEnabled():
            del self._nodes[self._selected]
            self._select(self._ages[0])

    def _accept(self):
        if not self._edit_flux():
            return
        try:
            check_nodes(self._ages, self.nodes(), *self._bounds)
        except ValueError as error:
            self._message.setText(str(error))
        else:
            self.accept()

"""Edit the inverse solver's heat-flux curve for the selected dataset."""
from PyQt5 import QtCore, QtWidgets

from background_task import Task
from flux_parameters import FluxSettings


class ParameterizationButton(QtWidgets.QPushButton):
    availability_changed = QtCore.pyqtSignal()
    failed = QtCore.pyqtSignal(str)
    _label = 'Edit parameterization…'

    def __init__(self, constant, page):
        super().__init__(self._label, page)
        self._page = page
        self._default = constant
        self._source = None
        self._task = None
        self.ages = ()
        self.settings = FluxSettings(constant)
        self.clicked.connect(self._edit)

    @property
    def loading(self):
        return self._task is not None

    def set_source(self, source):
        if source != self._source:
            self.cancel()
            self._source = source
            self.ages = ()
            self.settings = FluxSettings(self._default)

    def cancel(self):
        if self._task:
            self._task.cancel()
            self._task = None
            self.setText(self._label)
            self.availability_changed.emit()

    def initial_knots(self):
        return self.settings.initial_knots(self.ages)

    def _edit(self):
        if self.ages:
            self._show_dialog()
            return

        if self.loading or self._source is None:
            return

        path = self._source / 'Depth.xlsx'

        def read(_emit, cancelled):
            from viewer_data import configuration_ages
            return configuration_ages(path, cancelled)

        task = self._task = Task(read)
        self.setText('Reading ages…')
        self.availability_changed.emit()

        def finished(ages=None, error=None):
            if self._task is not task:
                return

            self._task = None
            self.setText(self._label)
            self.availability_changed.emit()

            if error is not None:
                self.failed.emit(str(error))
            else:
                self.ages = ages

                if self._page.isVisible():
                    self._show_dialog()

        task.start(finished, lambda error: finished(error=error))

    def _show_dialog(self):
        from flux_editor import FluxDialog
        dialog = FluxDialog(self.ages, self.settings, self._page)

        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self.settings = dialog.settings()

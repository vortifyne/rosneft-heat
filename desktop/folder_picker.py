"""Connect the desktop folder chooser to Qt without blocking its event loop."""
import asyncio

from PyQt5 import QtCore

from background_task import Task
from directory_picker import portal_directory


class FolderPicker(QtCore.QObject):
    selected = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(object)
    finished = QtCore.pyqtSignal()

    def __init__(self, page):
        super().__init__(page)
        self._task = None

    @property
    def active(self):
        return self._task is not None

    def open(self, title, directory):
        if self.active:
            return

        parent_id = f'x11:{int(self.parent().window().winId()):x}'

        def choose(_emit, cancelled):
            return asyncio.run(portal_directory(parent_id, title, str(directory), cancelled))

        self._task = Task(choose)
        self._task.start(self._selected, self._failed)

    def cancel(self):
        if self._task:
            self._task.cancel()

    def _selected(self, path):
        self._task = None
        self.finished.emit()

        if path:
            self.selected.emit(path)

    def _failed(self, error):
        self._task = None
        self.finished.emit()
        self.failed.emit(error)

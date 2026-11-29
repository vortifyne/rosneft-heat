"""Load and cache workbook data for an embedded basin viewer"""
from collections import OrderedDict
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from background_task import Task


class ViewerHost(QtWidgets.QWidget):
    cache = OrderedDict()
    loaded = QtCore.pyqtSignal()

    def __init__(self, log=lambda _: None):
        super().__init__()
        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.viewer = None
        self.directory = None
        self.task = None
        self.generation = 0
        self.log = log

    def clear(self):
        while self.layout.count():
            widget = self.layout.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        self.viewer = None

    def cancel(self):
        if self.task:
            self.task.cancel()

    def show_error(self, error):
        self.clear()
        self.layout.addWidget(QtWidgets.QLabel(str(error)))

    def load(self, directory, preferred=None):
        directory = Path(directory).resolve()
        files = []
        for path in sorted(directory.glob('*.xlsx')):
            if not path.name.startswith('~$'):
                stat = path.stat()
                files.append((path.name, stat.st_size, stat.st_mtime_ns))
        signature = str(directory), tuple(files)
        if self.directory == signature and (self.viewer is not None or self.task is not None):
            return
        self.cancel()
        self.generation += 1
        generation = self.generation
        self.directory = signature
        self.clear()
        loading = QtWidgets.QLabel('Loading…')
        loading.setAlignment(QtCore.Qt.AlignCenter)
        self.layout.addWidget(loading)

        def finish(result):
            if generation != self.generation:
                return
            self.task = None
            self.clear()
            try:
                from organizer_viewer import BasinViewer
                data, _ = result
                self.viewer = BasinViewer(directory=directory, loaded=data, parent=self,
                                          preferred=preferred)
                self.layout.addWidget(self.viewer)
                self.cache[signature] = result
                self.cache.move_to_end(signature)
                while len(self.cache) > 3 or sum(size for _, size in self.cache.values()) > 256 * 1024**2:
                    self.cache.popitem(last=False)
                self.loaded.emit()
            except Exception as error:
                failure(error)

        def failure(error):
            if generation != self.generation:
                return

            self.task = None
            self.clear()
            text = QtWidgets.QLabel(str(error))
            text.setWordWrap(True)
            text.setAlignment(QtCore.Qt.AlignCenter)
            self.layout.addWidget(text)
            self.log(str(error))

        if signature in self.cache:
            finish(self.cache[signature])
            return
        def work(emit, cancelled):
            from viewer_data import load_directory
            from organizer_viewer import PropData
            data = load_directory(directory, emit, cancelled, prepare=PropData)
            return data, sum(prop.nbytes for prop in data[0].values())
        self.task = Task(work)
        self.task.start(finish, failure, self.log)

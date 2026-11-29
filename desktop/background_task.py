"""Run work on the Qt thread pool and deliver results to the UI."""
import threading

from PyQt5 import QtCore


class _TaskSignals(QtCore.QObject):
    result = QtCore.pyqtSignal(object)
    error = QtCore.pyqtSignal(object)
    log = QtCore.pyqtSignal(str)


class Task(QtCore.QRunnable):
    def __init__(self, function):
        super().__init__()
        self._signals = _TaskSignals()
        self._function = function
        self._cancelled = threading.Event()

    def start(self, on_result, on_error, on_log=None):
        self._signals.result.connect(on_result)
        self._signals.error.connect(on_error)

        if on_log is not None:
            self._signals.log.connect(on_log)

        QtCore.QThreadPool.globalInstance().start(self)

    def cancel(self):
        self._cancelled.set()

    def run(self):
        try:
            result = self._function(self._signals.log.emit, self._cancelled.is_set)
        except Exception as error:
            self._signals.error.emit(error)
        else:
            self._signals.result.emit(result)

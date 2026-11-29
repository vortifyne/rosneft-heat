"""Benchmark a desktop checkout on real XLSX directories.

QT_QPA_PLATFORM=offscreen python benchmarks/viewer.py --desktop /path/to/desktop DATA [DATA ...]
Each output line contains timings for one dataset and checksums for comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep

import numpy as np
from PyQt5 import QtCore, QtWidgets


def checksum(value):
    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, (tuple, list)):
            for child in item:
                update(child)
        elif isinstance(item, np.ndarray):
            digest.update(str((item.shape, item.dtype)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, bytes):
            digest.update(item)
        else:
            digest.update(repr(item).encode())

    update(value)
    return digest.hexdigest()


def measure(operation):
    operation()  # Warm data and plotting-library caches.
    samples = []
    for _ in range(5):
        start = perf_counter()
        result = operation()
        samples.append(perf_counter() - start)
    return median(samples), checksum(result)


def cursor_sweep(viewer, app):
    """Move the crosshair on the youngest frame and dispatch Qt paints at each stop."""
    if 'Temperature' in viewer.properties:
        viewer.prop_combo.setCurrentText('Temperature')
    viewer.time_index = len(viewer.current_times) - 1
    viewer._update_buttons()
    viewer._draw()
    deadline = perf_counter() + 60
    while viewer._job:
        if perf_counter() >= deadline:
            raise TimeoutError('Frame preparation')
        app.processEvents()
        sleep(.001)
    assert viewer._frame is not None
    app.processEvents()
    plot = viewer.plot_widget
    rect = plot.getViewBox().sceneBoundingRect()
    positions = [QtCore.QPointF(rect.left() + rect.width() * t,
                                rect.top() + rect.height() * t)
                 for t in np.linspace(.1, .9, 60)]

    def sweep():
        labels = []
        for position in positions:
            plot.scene().sigMouseMoved.emit(position)
            app.processEvents()
            labels.append(viewer.info_label.text())
        return labels

    return measure(sweep)


def benchmark(directory, app, cursor=False):
    from organizer_viewer import burial_field
    from ui import ViewerHost

    host = ViewerHost()
    host.resize(1080, 700)
    host.show()
    app.processEvents()
    start = perf_counter()
    host.load(directory)
    while host.task or (host.viewer and host.viewer._job):
        if perf_counter() - start > 300:
            raise TimeoutError(directory)
        app.processEvents()
        sleep(.001)
    viewer = host.viewer
    if viewer is None:
        raise RuntimeError(f'Could not open {directory}')
    app.processEvents()
    image = viewer.grab().toImage()
    elapsed = perf_counter() - start

    prop = viewer._get_pdata(viewer.properties[0])
    frame = prop.frame(prop.n_frames - 1)
    x_min, x_max = prop.x[frame.r0], prop.x[frame.r1 - 1]
    points = list(zip(np.linspace(x_min, x_max, 500).tolist(),
                      np.linspace(prop.z_min, prop.z_max, 500).tolist()))
    hover, hits = measure(lambda: [viewer._hover_hit(frame, x, z) for x, z in points])
    burial, field = measure(lambda: burial_field(prop, (x_min + x_max) / 2))
    result = dict(dataset=directory.name, first_frame_s=elapsed, picks_500_s=hover,
                  burial_field_s=burial, cache_bytes=int(host.cache[host.directory][-1]),
                  image_sha256=checksum(image.constBits().asstring(image.sizeInBytes())),
                  picks_sha256=hits, burial_sha256=field)
    if cursor:
        result['cursor_60_s'], result['labels_sha256'] = cursor_sweep(viewer, app)
    host.close()
    host.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    ViewerHost.cache.clear()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--desktop', type=Path, default=Path(__file__).resolve().parents[1] / 'desktop')
    parser.add_argument('--cursor', action='store_true', help='also benchmark Qt crosshair updates and paints')
    parser.add_argument('directories', nargs='+', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.desktop.resolve()))
    app = QtWidgets.QApplication([])
    for directory in args.directories:
        print(json.dumps(benchmark(directory, app, args.cursor)), flush=True)


if __name__ == '__main__':
    main()

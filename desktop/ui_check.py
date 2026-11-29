"""Exercise the unified Qt screens and the real organizer renderer under Xvfb."""
from pathlib import Path
import json
import time
from PyQt5 import QtCore, QtWidgets, QtTest


def attach(window, arguments):
    if arguments[:1] == ['--flux']:
        QtCore.QTimer.singleShot(0, lambda: check_flux_run(window, Path(arguments[1])))
        return
    output, forward_data, inverse_data, forward_result, inverse_result = map(Path,arguments[:5])
    output.mkdir(parents=True, exist_ok=True)
    report = {'status':'running'}
    started = time.monotonic()
    phase = ['home']
    logged_phase = [None]
    (output/'ui-check.json').write_text(json.dumps(report))
    import signal
    signal.signal(signal.SIGTERM, lambda *_: finish(RuntimeError('SIGTERM during '+phase[0])))
    page = [None]
    def save(name):
        QtWidgets.QApplication.processEvents()
        window.grab().save(str(output / name))
    def finish(error=None):
        report.update(status='failed' if error else 'passed',elapsed_s=time.monotonic()-started)
        if error:report['error']=repr(error)
        (output/'ui-check.json').write_text(json.dumps(report,indent=2))
        timer.stop()
        for p in window.pages.values():
            if hasattr(p,'stop'):p.stop()
        QtWidgets.QApplication.exit(1 if error else 0)
    def tick():
        try:
            if time.monotonic()-started>600:raise RuntimeError('UI check timed out: '+phase[0])
            state=phase[0]
            if logged_phase[0] != state:
                print(f'UI phase {state}; elapsed {time.monotonic()-started:.1f}s', flush=True)
                logged_phase[0]=state
            if state=='home':
                save('home.png');window.open_page('forward');page[0]=window.pages['forward']
                assert window.title_bar.brand.text() == 'Forward solver'
                page[0].add_directory(inverse_data)
                page[0].add_directory(forward_data)
                assert page[0].source_choice.count() == 2
                page[0].source_choice.setCurrentIndex(0)
                assert page[0].active == inverse_data.resolve()
                page[0].source_choice.setCurrentIndex(1)
                assert page[0].tree.currentItem() is page[0].sources[forward_data.resolve()]
                page[0].run_name.setText('forward-ui-' + str(time.time_ns()))
                item=page[0].tree.currentItem()
                assert item.childCount()==6 and not item.isExpanded()
                rect=page[0].tree.visualItemRect(item)
                QtTest.QTest.mouseClick(page[0].tree.viewport(),QtCore.Qt.LeftButton,pos=rect.center())
                assert item.isExpanded()
                assert len(page[0].editors)==12
                save('forward-main.png')
                if '--portal' in arguments:
                    page[0].pick_button.click()
                    def accept_portal():
                        import subprocess
                        subprocess.run(['xdotool','search','--onlyvisible','--name','Pick a folder with data',
                                        'windowfocus','key','Return'],check=True,timeout=5)
                    QtCore.QTimer.singleShot(1800, accept_portal)
                    phase[0]='portal'
                else:
                    page[0].start_button.click();assert page[0].running and not page[0].table.isEnabled()
                    QtCore.QTimer.singleShot(800,page[0].stop_button.click)
                    phase[0]='forward-stop'
            elif state=='portal':
                if page[0].picker.active:return
                assert page[0].active == forward_data.resolve()
                report['native_portal_checked']=True
                page[0].start_button.click();assert page[0].running
                QtCore.QTimer.singleShot(800,page[0].stop_button.click)
                phase[0]='forward-stop'
            elif state=='forward-stop':
                if page[0].running:return
                assert json.loads((page[0].runner.directory/'status.json').read_text())['status']=='cancelled'
                report['forward_stop_checked']=True
                assert page[0].runner.directory.name == f'{forward_data.name}_run-{page[0].run_name.text()}'
                page[0].add_result(forward_result)
                page[0].tabs.setCurrentIndex(1);phase[0]='forward-view'
            elif state=='forward-view':
                if page[0].viewer.task is not None:return
                viewer=page[0].viewer.viewer
                assert viewer is not None, page[0].log.toPlainText()
                assert 'Temperature' in viewer.properties
                if viewer._job is not None:return
                previous = viewer._frame
                assert previous is not None
                viewer.time_index=len(viewer.current_times)-1;viewer._update_buttons();viewer._draw()
                if viewer._job is not None:
                    assert viewer._frame is previous and viewer.frame_status.text()
                    assert not viewer.plot_widget.isAncestorOf(viewer.frame_status)
                viewer.profile_mode.setCurrentIndex(1)
                phase[0]='forward-frame'
            elif state=='forward-frame':
                viewer=page[0].viewer.viewer
                if viewer._job is not None:return
                assert viewer._frame is viewer._get_pdata('Temperature').frame(viewer.time_index)
                assert len(viewer.plot_widget.items())>0
                save('forward-visualize.png')
                report['forward_viewer_properties']=viewer.properties
                window.title_bar.back.click();assert window.stack.currentWidget() is window.home
                window.open_page('inverse');page[0]=window.pages['inverse']
                page[0].add_directory(inverse_data)
                assert page[0].tree.topLevelItem(0).childCount()>=7
                assert len(page[0].values())==len(page[0].engine.EDITABLE)
                save('inverse-main.png')
                page[0].start_button.click();assert page[0].running
                QtCore.QTimer.singleShot(800,page[0].stop_button.click)
                phase[0]='inverse-stop'
            elif state=='inverse-stop':
                if page[0].running:return
                assert json.loads((page[0].runner.directory/'status.json').read_text())['status']=='cancelled'
                report['inverse_stop_checked']=True
                page[0].add_result(inverse_result)
                page[0].tabs.setCurrentIndex(1);phase[0]='inverse-view'
            elif state=='inverse-view':
                if page[0].viewer.task is not None:return
                viewer=page[0].viewer.viewer;assert viewer is not None
                for prop in ('Temperature','Sweeney_Burnham_1990_EASY_Ro','Heat_Flow_Basal'):
                    assert prop in viewer.properties
                viewer.time_index=len(viewer.current_times)-1;viewer._update_buttons();viewer._draw()
                viewer.prop_combo.setCurrentIndex(viewer.properties.index('Heat_Flow_Basal'))
                viewer.btn_prev.click()
                viewer.prop_combo.setCurrentIndex(viewer.properties.index('Temperature'))
                viewer.btn_next.click()
                phase[0]='inverse-frame'
            elif state=='inverse-frame':
                viewer=page[0].viewer.viewer
                if viewer._job is not None:return
                assert viewer._frame is viewer._get_pdata('Temperature').frame(len(viewer.current_times)-1)
                assert not viewer.frame_status.text()
                save('inverse-viewer.png')
                assert page[0].flux.initial_knots() is None
                window.title_bar.back.click();window.open_page('viewer');page[0]=window.pages['viewer']
                assert window.title_bar.brand.text() == 'Visualization'
                assert page[0].choice.count() == 2
                page[0].choice.setCurrentIndex(page[0].choice.findData(str(forward_result)))
                phase[0]='standalone'
            elif state=='standalone':
                if page[0].viewer.task is not None:return
                assert page[0].viewer.viewer is not None
                save('visualize-data.png')
                report['organizer_renderer_embedded']=True
                report['tree_input_files_checked']=True
                finish()
        except Exception as error:finish(error)
    timer=QtCore.QTimer(window);timer.timeout.connect(tick);timer.start(150)

def check_flux_run(window, source):
    """Exercise the combined knot editor and run the packaged inverse solver."""
    from PyQt5 import QtGui
    import csv

    app = QtWidgets.QApplication.instance()
    try:
        window.open_page('inverse')
        page = window.pages['inverse']
        page.add_directory(source)
        assert page.flux.initial_knots() is None
        def wait_for(predicate, timeout):
            deadline = time.monotonic() + timeout
            while not predicate():
                if time.monotonic() >= deadline:
                    raise TimeoutError(page.log.toPlainText())
                QtTest.QTest.qWait(20)

        errors = []
        def edit():
            dialog = app.activeModalWidget()
            try:
                from flux_editor import FluxPlot
                assert dialog.findChildren(FluxPlot) == [dialog.plot]
                assert dialog.constant.isVisible()
                assert dialog.nodes.count() == len(page.flux.ages)
                dialog.nodes.setCurrentRow(0)
                assert dialog.flux_field.isReadOnly() and dialog.age_field.isReadOnly()
                dialog.initial_mode.setCurrentIndex(1)
                assert dialog.age_field.isReadOnly() and not dialog.flux_field.isReadOnly()
                size = dialog.splitter.sizes()[0]
                dialog.splitter.moveSplitter(size + 30, 1)
                assert dialog.splitter.sizes()[0] > size
                plot = dialog.plot
                def position(age, flux):
                    return plot.mapFromScene(plot.getViewBox().mapViewToScene(QtCore.QPointF(age, flux)))
                def drag(i, age, flux):
                    start = position(plot.ages[i], plot.flux[i])
                    end = position(age, flux)
                    QtTest.QTest.mousePress(plot.viewport(), QtCore.Qt.LeftButton, pos=start)
                    app.sendEvent(plot.viewport(), QtGui.QMouseEvent(
                        QtCore.QEvent.MouseMove, QtCore.QPointF(end), QtCore.Qt.NoButton,
                        QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
                    QtTest.QTest.mouseRelease(plot.viewport(), QtCore.Qt.LeftButton, pos=end)
                oldest, youngest = page.flux.ages[0], page.flux.ages[-1]
                age = round(youngest + .573 * (oldest - youngest), 6)
                button = dialog.buttons.button(QtWidgets.QDialogButtonBox.Save)
                assert button.isEnabled()  # Equal adjacent fluxes are valid
                original_ages = plot.ages.copy()
                drag(0, youngest, 90)
                assert (plot.ages == original_ages).all() and plot.flux[0] > 85
                dialog.initial_mode.setCurrentIndex(0)
                dialog.constant.setText('80')
                dialog.parameter_mode.setCurrentIndex(1)
                QtTest.QTest.mouseClick(plot.viewport(), QtCore.Qt.LeftButton, pos=position(age, 75))
                assert len(plot.ages) == dialog.nodes.count() == 3
                assert dialog.nodes.currentRow() == plot.selected_index == 1
                drag(1, age * .9, 61)
                assert abs(plot.ages[1] - age * .9) < 2 and (plot.flux == 80).all()
                assert not dialog.age_field.isReadOnly() and dialog.flux_field.isReadOnly()
                dialog.initial_mode.setCurrentIndex(1)
                drag(0, youngest, 90)
                drag(-1, oldest, 61)
                assert (plot.ages[0], plot.ages[-1]) == (oldest, youngest)
                drag(1, age, 98)
                assert not button.isEnabled()
                dialog.accept()
                assert dialog.isVisible()
                drag(1, age, 72)
                assert abs(plot.ages[1] - age) < 2 and abs(plot.flux[1] - 72) < 1
                assert button.isEnabled()
                def enter(field, value):
                    app.processEvents()
                    dialog.activateWindow()
                    field.setFocus()
                    app.processEvents()
                    field.selectAll()
                    QtTest.QTest.keyClicks(field, str(value))
                    QtTest.QTest.keyClick(field, QtCore.Qt.Key_Return)

                exact_age = round(age + .0123, 4)
                enter(dialog.age_field, exact_age)
                enter(dialog.flux_field, 72.3456)
                assert plot.ages[1] == exact_age and plot.flux[1] == 72.3456
                enter(dialog.age_field, oldest)
                assert plot.ages[1] == exact_age
                dialog.initial_mode.setCurrentIndex(0)
                assert (plot.flux == 80).all()
                dialog.initial_mode.setCurrentIndex(1)
                assert plot.flux[1] == 72.3456
                button.click()
            except Exception as error:
                errors.append(error)
                dialog.reject()
        timer = QtCore.QTimer()
        def on_dialog():
            if app.activeModalWidget() is not None:
                timer.stop()
                edit()
        timer.timeout.connect(on_dialog)
        timer.start(50)
        page.flux.click()
        wait_for(lambda: errors or page.flux.initial_knots() is not None, 60)
        if errors:
            raise errors[0]

        knots = page.flux.initial_knots()
        assert knots[1][0] not in page.flux.ages
        for key, value in {'dx':'1000', 'dz':'200', 'dt-ma':'5', 'maxiter':'1', 'maxfev':'2'}.items():
            page.editors[key].setText(value)
        page.start_button.click()
        assert page.running
        wait_for(lambda: not page.running, 600)
        run = page.runner.directory
        assert json.loads((run/'status.json').read_text())['status'] == 'success', page.log.toPlainText()
        with (run/'parameters.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert [float(row['age_ma']) for row in rows] == [age for age, _ in knots]
        print(f'Flux UI check passed: {run}', flush=True)
        app.exit(0)
    except Exception:
        import traceback
        traceback.print_exc()
        app.exit(1)

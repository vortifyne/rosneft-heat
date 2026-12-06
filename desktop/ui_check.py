"""Exercise the unified Qt screens and the real organizer renderer under Xvfb."""
from pathlib import Path
import json
import time
from PyQt5 import QtCore, QtWidgets, QtTest


def attach(window, arguments):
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
                assert 'min-cell-height' in page[0].editors and 'linear-method' not in page[0].editors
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
                if page[0].picker_task is not None:return
                assert page[0].active == forward_data.resolve()
                report['native_portal_checked']=True
                page[0].start_button.click();assert page[0].running
                QtCore.QTimer.singleShot(800,page[0].stop_button.click)
                phase[0]='forward-stop'
            elif state=='forward-stop':
                if page[0].running:return
                assert json.loads((page[0].runner.directory/'internal/status.json').read_text())['status']=='cancelled'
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
                assert viewer._frame is not None
                viewer.time_index=len(viewer.current_times)-1;viewer._update_buttons();viewer._draw()
                viewer.profile_mode.setCurrentIndex(1)
                phase[0]='forward-frame'
            elif state=='forward-frame':
                viewer=page[0].viewer.viewer
                if viewer._job is not None:return
                assert viewer._frame is viewer._get_pdata('Temperature').frame(viewer.time_index)
                assert len(viewer.plot_widget.items())>0
                save('forward-visualize.png')
                report['forward_viewer_properties']=viewer.properties
                window.remove_source(forward_data.resolve())
                page[0].flush_log()
                assert f'Unloaded folder: {forward_data.resolve()}' in page[0].log.toPlainText().splitlines()
                assert page[0].source_choice.findData(str(forward_data.resolve())) == -1
                report['unload_log_checked']=True
                window.title_bar.back.click();assert window.stack.currentWidget() is window.home
                window.open_page('inverse');page[0]=window.pages['inverse']
                page[0].add_directory(inverse_data)
                assert page[0].tree.topLevelItem(0).childCount()>=7
                assert page[0].editors['regularization'].text() == '0'
                assert page[0].table.isRowHidden(page[0].parameter_rows['guess1d-well'])
                page[0].editors['flux-init-guess1d'].setCurrentText('on')
                assert not page[0].table.isRowHidden(page[0].parameter_rows['guess1d-well'])
                page[0].editors['flux-init-guess1d'].setCurrentText('off')
                save('inverse-main.png')
                page[0].start_button.click();assert page[0].running
                QtCore.QTimer.singleShot(800,page[0].stop_button.click)
                phase[0]='inverse-stop'
            elif state=='inverse-stop':
                if page[0].running:return
                assert json.loads((page[0].runner.directory/'internal/status.json').read_text())['status']=='cancelled'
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
                assert viewer._loading_overlay.isHidden()
                save('inverse-simple.png')
                page[0].views.setCurrentIndex(1)
                phase[0]='inverse-graphs'
            elif state=='inverse-graphs':
                if page[0].history.loading:return
                plots=page[0].history.plots
                assert plots.stack.currentIndex()==1, plots.message.text()
                save('inverse-flux.png')
                if plots.profile.count() > 1:
                    import numpy as np
                    from inverse_results import InverseHistory
                    history=InverseHistory(inverse_result)
                    plots.profile.setCurrentIndex(1)
                    profile=plots.profile.currentData()
                    plotted=plots.stack.currentWidget().figure.axes[0].lines[-1].get_ydata()
                    np.testing.assert_array_equal(plotted, history.flux[profile])
                    assert f'Iteration {int(history.progress.loc[int(profile[5:]), "iteration"])}' in plots.metrics.text()
                    plots.profile.setCurrentIndex(0)
                plots.next.click()
                assert plots.stack.currentIndex()==2
                save('inverse-wells.png')
                plots.next.click()
                assert plots.stack.currentIndex()==3
                if plots.profile.count() > 1:
                    final=history.wells('final')
                    first=final[final.kind=='temperature'].sort_values(['well', 'z'])
                    well=first.iloc[0].well
                    points=first[first.well==well]
                    axis=plots.stack.currentWidget().figure.axes[0]
                    initial_line=next(line for line in axis.lines if line.get_label()=='Initial q(t)')
                    final_line=axis.lines[-2]
                    np.testing.assert_allclose(final_line.get_xdata(), points.observed-points.calculated)
                    assert plots.show_initial.text()=='Show initial residual'
                    assert plots.show_initial.isVisible() and plots.show_initial.isChecked()
                    initial=history.wells('initial')
                    points=initial[(initial.kind=='temperature') & (initial.well==well)].sort_values('z')
                    np.testing.assert_allclose(initial_line.get_xdata(), points.observed-points.calculated)
                    assert initial_line.get_visible() and final_line.get_visible()
                    assert axis.get_xlim()[0] <= min(initial_line.get_xdata())
                    assert axis.get_xlim()[1] >= max(initial_line.get_xdata())
                    comparison_limits=axis.get_xlim()
                    save('inverse-residuals-comparison.png')
                    plots.show_initial.click()
                    assert not initial_line.get_visible() and final_line.get_visible()
                    final_limits=axis.get_xlim()
                    plots.show_initial.click()
                    assert initial_line.get_visible() and axis.get_xlim()==comparison_limits
                    plots.show_initial.click()
                    assert not initial_line.get_visible() and axis.get_xlim()==final_limits
                    assert plots.stack.currentWidget().figure.axes[0] is axis
                    report['initial_residuals_toggle_checked']=True
                save('inverse-residuals.png')
                plots.next.click()
                assert plots.stack.currentIndex()==4 and plots.show_initial.isHidden()
                save('inverse-wells-ro.png')
                if plots.profile.count() > 1:
                    reflectance=history.wells('final')
                    reflectance=reflectance[reflectance.kind=='reflectance'].sort_values(['well', 'z'])
                    points=reflectance[reflectance.well==reflectance.iloc[0].well]
                    axis=plots.stack.currentWidget().figure.axes[0]
                    np.testing.assert_allclose(axis.lines[-2].get_xdata(), points.calculated)
                plots.next.click()
                assert plots.stack.currentIndex()==5 and not plots.next.isEnabled()
                if plots.profile.count() > 1:
                    axis=plots.stack.currentWidget().figure.axes[0]
                    np.testing.assert_allclose(axis.lines[-2].get_xdata(), points.observed-points.calculated)
                    assert plots.show_initial.isVisible() and not plots.show_initial.isChecked()
                    plots.show_initial.click()
                    initial=history.wells('initial')
                    start=initial[(initial.kind=='reflectance') & (initial.well==points.iloc[0].well)].sort_values('z')
                    np.testing.assert_allclose(axis.lines[-1].get_xdata(), start.observed-start.calculated)
                    assert axis.lines[-1].get_visible()
                    canvas=plots.stack.currentWidget()
                    QtWidgets.QApplication.processEvents()
                    geometry=canvas.geometry()
                    position=axis.get_position().bounds
                    ticks=axis.get_xticks()
                    limits=axis.get_xlim()
                    plots.profile.setCurrentIndex(1)
                    QtWidgets.QApplication.processEvents()
                    axis=canvas.figure.axes[0]
                    assert canvas.geometry()==geometry and axis.get_position().bounds==position
                    assert axis.get_xlim()==limits
                    np.testing.assert_array_equal(axis.get_xticks(), ticks)
                    plots.profile.setCurrentIndex(0)
                    report['stable_plot_geometry_checked']=True
                save('inverse-residuals-ro.png')
                plots.previous.click()
                assert plots.stack.currentIndex()==4 and plots.show_initial.isHidden()
                window.showFullScreen()
                QtWidgets.QApplication.processEvents()
                assert window.isFullScreen() and window.mask().isEmpty() and window.stack.mask().isEmpty()
                assert window.stack.currentWidget() is page[0] and plots.stack.currentIndex()==4
                window.showNormal()
                QtWidgets.QApplication.processEvents()
                assert not window.isFullScreen() and window.stack.currentWidget() is page[0]
                report['fullscreen_transition_checked']=True
                report['inverse_graphs_checked']=True
                page[0].views.setCurrentIndex(0)
                window.title_bar.back.click();window.open_page('viewer');page[0]=window.pages['viewer']
                assert window.title_bar.brand.text() == 'Visualization'
                assert page[0].choice.count() == 2
                page[0].choice.setCurrentIndex(page[0].choice.findData(str(inverse_result)))
                phase[0]='standalone'
            elif state=='standalone':
                if page[0].viewer.task is not None:return
                assert page[0].viewer.viewer is not None
                save('visualize-data.png')
                report['organizer_renderer_embedded']=True
                assert page[0].views.isTabVisible(1)
                page[0].views.setCurrentIndex(1)
                phase[0]='standalone-graphs'
            elif state=='standalone-graphs':
                if page[0].history.loading:return
                plots=page[0].history.plots
                assert plots.stack.currentIndex()==1, plots.message.text()
                canvas_geometry=plots.stack.currentWidget().geometry()
                for index in range(2, 6):
                    plots.next.click()
                    assert plots.stack.currentIndex()==index
                    QtWidgets.QApplication.processEvents()
                    assert plots.stack.currentWidget().geometry()==canvas_geometry
                assert not plots.next.isEnabled()
                save('standalone-residuals-ro.png')
                page[0].choice.setCurrentIndex(page[0].choice.findData(str(forward_result)))
                assert page[0].views.currentIndex()==0 and not page[0].views.isTabVisible(1)
                assert plots.stack.currentIndex()==0
                page[0].choice.add_folder(inverse_result / 'final_solution')
                assert page[0].views.isTabVisible(1)
                page[0].views.setCurrentIndex(1)
                phase[0]='standalone-child'
            elif state=='standalone-child':
                if page[0].history.loading:return
                assert page[0].history.plots.stack.currentIndex()==1
                report['standalone_inverse_graphs_checked']=True
                report['tree_input_files_checked']=True
                finish()
        except Exception as error:finish(error)
    timer=QtCore.QTimer(window);timer.timeout.connect(tick);timer.start(150)

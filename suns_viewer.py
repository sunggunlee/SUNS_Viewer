"""Read-only SUNS recording viewer. Run with suns-viewer [recording.h5]."""
from pathlib import Path
import sys
import tempfile

import numpy as np
from PyQt5.QtCore import Qt, QTimer, QSignalBlocker, QUrl, QElapsedTimer
from PyQt5.QtWidgets import (QApplication, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
                             QPushButton, QComboBox, QSlider, QSpinBox, QFileDialog,
                             QMessageBox, QShortcut, QMenu, QSizePolicy)
from PyQt5.QtGui import QDesktopServices, QKeySequence

from suns_recording import Recording, CHECKS, DATA, digest
from suns_resources import EXAMPLE
from suns_detection import Setup, run_detection
from suns_panels import MoviePanel, SignalPanel, outlines


STYLE = """
QWidget {background: #0f1b28; color: #e6f0f6; font: 10pt "Segoe UI";}
QLabel#brand {font-size: 18pt; font-weight: bold; color: #67e0d8;}
QLabel#title {font-size: 11pt; font-weight: bold;}
QLabel#quiet {color: #abc0cf;}
QLabel#hint {font-weight: 600; color: #bcece8; padding: 3px 0;}
QMenu {border:1px solid #476477;padding:4px;}
QMenu::item {padding:7px 20px;}
QMenu::item:selected {background:#315070;}
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {background: #213446; border: 1px solid #354c60;
    border-radius: 5px; padding: 5px 10px; min-height: 19px;}
QPushButton:hover, QComboBox:hover, QSpinBox:hover {border-color: #73d9d5;}
QPushButton#primary {background:#69ddd2; border:none; color:#0f2630; font-weight:bold;}
QPushButton:disabled, QSpinBox:disabled, QComboBox:disabled {color: #8294a1; background:#233240;}
QSlider::groove:horizontal {height: 4px; background:#365164; border-radius:2px;}
QSlider::sub-page:horizontal {background:#67e0d8;}
QSlider::handle:horizontal {background:#e8fffc; width:14px; margin:-5px 0; border-radius:7px;}
"""


def row(layout, *items):
    line = QHBoxLayout()
    line.setSpacing(10)
    for item in items:
        if item is None:
            line.addStretch()
        elif isinstance(item, str):
            line.addWidget(QLabel(item))
        else:
            line.addWidget(item, 1 if isinstance(item, (MoviePanel, QSlider)) else 0)
    layout.addLayout(line)
    return line


def label(text, style="quiet"):
    obj = QLabel(text)
    obj.setObjectName(style)
    return obj


def button(text, action):
    obj = QPushButton(text)
    obj.clicked.connect(action)
    return obj


class Viewer(QWidget):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("SUNS Viewer  |  Calcium imaging")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1580, max(950, int(screen.width() * .84)), screen.width() - 28),
                    min(1120, max(630, int(screen.height() * .90)), screen.height() - 48))
        self.setStyleSheet(STYLE)
        self.record = None
        self.sessions = {}
        self.last_output = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.advance)
        self.elapsed = QElapsedTimer()
        self.trace_timer = QTimer(self)
        self.trace_timer.setInterval(1)
        self.trace_timer.timeout.connect(self.read_trace)
        self.pending_trace = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 14, 22, 16)
        layout.setSpacing(11)
        self.movies = QComboBox()
        self.movies.setMinimumWidth(175)
        self.movies.setMaximumWidth(300)
        self.movies.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.movies.setMinimumContentsLength(15)
        if EXAMPLE.is_file():
            self.movies.addItem("Demo  ·  YST 22", str(EXAMPLE))
        for name in reversed(CHECKS):
            demo = DATA / f"{name}.h5"
            if demo.is_file():
                self.movies.addItem(name, str(demo))
        self.movies.activated.connect(lambda index: self.open(self.movies.itemData(index)))
        self.import_button = button("Load masks…", self.browse_masks)
        self.import_button.setEnabled(False)
        self.detect_button = button("Detect neurons…", self.detect)
        self.detect_button.setObjectName("primary")
        self.detect_button.setEnabled(False)
        self.tools = QPushButton("Tools")
        menu = QMenu(self.tools)
        self.tools.setMenu(menu)
        self.tools.setEnabled(False)
        for title, name in [("Motion correction…", "correct_motion"),
                            ("Edit masks…", "edit_masks"), ("Compare masks…", "compare_masks"),
                            ("Process a batch…", "batch"), ("Unmix traces with TUnCaT…", "unmix"),
                            ("Export overlay video…", "export_video")]:
            menu.addAction(title, lambda checked=False, n=name: self.tool(n))
        row(layout, label("SUNS", "brand"), None, self.movies,
            button("Open movie…", self.browse), self.import_button, self.tools, self.detect_button)

        self.layers = QComboBox()
        self.layers.setMinimumWidth(220)
        self.layers.currentIndexChanged.connect(self.change_layer)
        self.legend = QLabel()
        self.details = label("")
        self.contrast = QComboBox()
        for title, factor in [("High", 0.7), ("Normal", 1.0), ("Low", 1.7), ("Very low", 3.0)]:
            self.contrast.addItem(title, factor)
        self.contrast.setCurrentIndex(1)
        self.contrast.setToolTip("Lower contrast to see detail in bright cells. Display only.")
        self.contrast.currentIndexChanged.connect(self.render)
        self.contrast.setEnabled(False)
        row(layout, "Masks", self.layers, self.legend, None, "Contrast", self.contrast, self.details)
        self.raw, self.filtered = MoviePanel(), MoviePanel()
        self.raw_title = label("Raw fluorescence", "title")
        self.net_title = label("Filtered signal", "title")
        panels = QHBoxLayout()
        panels.setSpacing(14)
        for title, panel in ((self.raw_title, self.raw), (self.net_title, self.filtered)):
            group = QVBoxLayout()
            group.setSpacing(6)
            group.addWidget(title)
            group.addWidget(panel, 1)
            panels.addLayout(group, 1)
            panel.picked.connect(self.pick)
        layout.addLayout(panels, 4)
        self.play = button("Play", self.toggle)
        self.play.setObjectName("primary")
        self.play.ensurePolished()
        self.play.setFixedWidth(max(108, self.play.fontMetrics().horizontalAdvance("Pause") + 50))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.render)
        self.slider.sliderMoved.connect(self.rebase)
        self.slider.actionTriggered.connect(lambda action: self.rebase(self.slider.sliderPosition()))
        self.counter = QLabel()
        self.counter.setMinimumWidth(130)
        self.rate = QComboBox()
        for fps in (5, 10, 20, 40):
            self.rate.addItem(f"{fps} fps", fps)
        self.rate.setToolTip("Playback speed only. Changing FPS also works during playback.")
        self.rate.setCurrentIndex(1)
        self.rate.currentIndexChanged.connect(self.set_rate)
        self.set_rate()
        row(layout, self.play, self.slider, self.counter, self.rate)
        self.neuron = QSpinBox()
        self.neuron.setMinimum(1)
        self.neuron.setMinimumWidth(83)
        self.neuron.valueChanged.connect(self.select)
        self.source = label("", "title")
        self.trace_mode = QComboBox()
        self.trace_mode.addItems(["Mean", "ΔF/F", "TUnCaT"])
        self.trace_mode.setToolTip("ΔF/F uses the 20th percentile of the raw mean trace as baseline.")
        self.trace_mode.currentIndexChanged.connect(self.select)
        self.value = label("")
        self.peak = button("Jump to peak", self.jump)
        self.export_button = button("Save trace…", self.export_trace)
        self.export_button.setEnabled(False)
        row(layout, "Neuron", self.neuron, "Trace", self.trace_mode, self.source, None, self.value, self.peak, self.export_button)
        self.plot = SignalPanel()
        self.plot.seek.connect(self.seek)
        layout.addWidget(self.plot, 2)
        self.status = label("Open an HDF5 movie or grayscale TIFF stack.", "hint")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status.setMinimumHeight(self.status.fontMetrics().height() + 8)
        self.results_button = button("Show results", self.show_results)
        self.results_button.hide()
        footer = row(layout, self.status, self.results_button)
        footer.setStretch(0, 1)
        for key, action in [("Space", self.toggle), ("Right", lambda: self.step(1)),
                            ("Left", lambda: self.step(-1)), ("Ctrl+O", self.browse)]:
            QShortcut(QKeySequence(key), self, activated=action)
        for widget in (self.play, self.slider, self.neuron, self.peak, self.layers):
            widget.setEnabled(False)
        self.movies.setEnabled(bool(self.movies.count()))
        initial = Path(path) if path else self.movies.currentData()
        if initial:
            self.open(initial)

    def example(self):
        self.open(EXAMPLE)

    def tool(self, name):
        self.pause()
        try:
            import suns_tools
            getattr(suns_tools, name)(self)
        except Exception as exc:
            QMessageBox.warning(self, "SUNS Viewer", str(exc))

    def notice(self, message):
        self.message = message
        self.status.setToolTip(message)
        self.status.setText(self.status.fontMetrics().elidedText(message, Qt.ElideRight, self.status.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "message"):
            QTimer.singleShot(0, lambda: self.notice(self.message))

    def detect(self):
        self.pause()
        dialog = Setup(self, self.record)
        if not dialog.exec_():
            return
        try:
            output = run_detection(self, self.record, dialog.options)
            if output is None:
                self.notice("Detection cancelled.")
                return
            self.last_output = output
            self.results_button.show()
            self.results_button.setToolTip(str(output))
            self.populate_layers(self.record.latest)
            self.notice(f"{len(self.masks)} candidate cells. Masks and settings saved. Check the outlines before analysis.")
        except Exception as exc:
            QMessageBox.warning(self, "Detection failed", str(exc))

    def show_results(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_output)))

    def export_trace(self):
        self.pause()
        default = f"{self.record.path.stem}_{self.layer}_{self.neuron.value()}.csv"
        name, _ = QFileDialog.getSaveFileName(self, "Save selected trace", default, "CSV (*.csv)")
        if name:
            try:
                np.savetxt(name, np.column_stack((np.arange(1, self.record.count+1), self.plot.values)),
                           fmt=["%d", "%.10g"], delimiter=",", header="Frame," + self.source.text(),
                           comments="", encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "Cannot save trace", str(exc))

    def browse(self):
        self.pause()
        name, _ = QFileDialog.getOpenFileName(self, "Open a calcium movie",
                                              str(DATA if DATA.is_dir() else Path.home()),
                                              "Calcium movies (*.h5 *.hdf5 *.tif *.tiff)")
        if name:
            self.open(Path(name))

    def browse_masks(self):
        self.pause()
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose the SUNS output for this movie", str(self.record.path.parent),
            "SUNS masks (Output_Masks_*.mat)")
        if not path:
            return
        try:
            self.record.import_masks(path)
        except Exception as err:
            QMessageBox.warning(self, "Cannot load masks", str(err))
            return
        self.populate_layers("Imported")
        self.notice("Imported masks  ·  Check that the outlines match your movie.")

    def open(self, path):
        self.pause()
        path = Path(path).resolve()
        try:
            new = Recording(path)
        except Exception as err:
            self.movies.setCurrentIndex(self.movies.findData(str(self.record.path)) if self.record else -1)
            QMessageBox.warning(self, "Cannot open movie", str(err))
            return
        self.trace_timer.stop()
        self.pending_trace = None
        if self.record:
            prev = self.record
            self.sessions[prev.path] = (prev.identity, prev.mask_files, self.layer, self.last_output)
            prev.close()
        self.record = new
        selected = last_output = None
        if path in self.sessions:
            identity, files, selected, last_output = self.sessions[path]
            if new.identity != identity:
                selected = last_output = None
                new.warnings.append("Movie changed. Previous mask selections were cleared.")
            else:
                for layer, (file, checksum) in files.items():
                    try:
                        if digest(file) != checksum:
                            raise ValueError("Mask file changed")
                        new.import_masks(file, layer)
                    except (OSError, ValueError, KeyError):
                        new.warnings.append(f"Could not restore {layer}. Load masks again.")
                if selected not in new.layers:
                    selected = None
        with QSignalBlocker(self.contrast):
            self.contrast.setCurrentIndex(1)
            self.contrast.setEnabled(True)
        self.tools.setEnabled(True)
        self.detect_button.setEnabled(new.raw.name == "/mov")
        self.detect_button.setToolTip("Run local SUNS" if new.raw.name == "/mov"
                                      else "Select a raw movie to detect neurons.")
        self.last_output = last_output
        self.results_button.setVisible(last_output is not None)
        self.results_button.setToolTip(str(last_output or ""))
        index = self.movies.findData(str(new.path))
        if index < 0:
            self.movies.addItem(new.path.name, str(new.path))
            self.movies.setItemData(self.movies.count()-1, str(new.path), Qt.ToolTipRole)
            index = self.movies.count() - 1
        self.movies.setCurrentIndex(index)
        self.movies.setToolTip(str(new.path))
        self.movies.setEnabled(True)
        self.details.setText(f"{new.width} × {new.height} px    /    {new.count:,} frames")
        self.raw_title.setText("Raw fluorescence" if new.raw.name == "/mov" else "Network input")
        paired = new.filtered is not None
        self.net_title.setVisible(paired)
        self.filtered.setVisible(paired)
        self.play.setEnabled(True)
        self.import_button.setEnabled(True)
        self.slider.setEnabled(True)
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, new.count - 1)
            self.slider.setValue(0)
        self.populate_layers(selected)

    def hint(self):
        tip = "Click a neuron or the trace to explore.     Space plays or pauses.     ←  → step one frame."
        if self.masks is None:
            tip = "Space plays or pauses.     ←  → step one frame.     Load masks or detect neurons to see traces."
        if self.record.excerpt:
            tip = "Real YST demo  ·  16 s      Click a neuron or trace.      Space plays or pauses.      ←  → step one frame."
        if self.layer == "Reference" and self.record.excerpt:
            tip = "Manual labels span the full 5-minute recording. Only some cells are active in this 16-second clip."
        if self.record.warnings:
            tip = "  •  ".join(self.record.warnings)
        self.notice(tip)

    def populate_layers(self, selected=None):
        with QSignalBlocker(self.layers):
            self.layers.clear()
            for key, masks in self.record.layers.items():
                title = {"SUNS": "SUNS prediction", "SUNS online": "SUNS online",
                         "SUNS CV3": "SUNS CV3 prediction", "Reference": "Manual reference"}.get(key, key)
                self.layers.addItem(f"{title}  ({len(masks)})", key)
            self.layers.addItem("Off", None)
            if selected:
                self.layers.setCurrentIndex(self.layers.findData(selected))
        self.layers.setEnabled(bool(self.record.layers))
        self.change_layer()

    def change_layer(self):
        self.layer = self.layers.currentData()
        self.masks = self.record.layers.get(self.layer)
        paths = outlines(self.masks) if self.layer else []
        for panel in (self.raw, self.filtered):
            panel.paths = paths
            panel.setCursor(Qt.CrossCursor if paths else Qt.ArrowCursor)
        self.neuron.setEnabled(bool(paths))
        has_unmixed = (self.layer == "SUNS" and self.record.unmixed is not None) or self.layer in getattr(self.record, "unmixed_layers", {})
        with QSignalBlocker(self.trace_mode):
            self.trace_mode.setEnabled(bool(paths))
            self.trace_mode.model().item(2).setEnabled(has_unmixed)
            self.trace_mode.setCurrentIndex(2 if has_unmixed else 0)
        self.peak.setEnabled(bool(paths))
        self.export_button.setEnabled(bool(paths))
        self.preview_data, self.active_frames = self.record.display_data(self.layer)
        self.net_title.setVisible(self.preview_data is not None)
        self.filtered.setVisible(self.preview_data is not None)
        with QSignalBlocker(self.neuron):
            self.neuron.setRange(1, max(1, len(paths)))
            self.neuron.setValue(1)
        legend = '<span style="color:#61e2de">● Outlines</span>　'
        if self.active_frames is not None:
            legend += '<span style="color:#ff8292">● Active</span>　'
        legend += '<span style="color:#ffcc59">● Selected</span>'
        self.legend.setText(legend if paths else "")
        self.select()
        self.hint()

    def pick(self, x, y):
        if self.masks is not None:
            hits = np.flatnonzero(self.masks[:, x, y]) + 1
            if hits.size:
                later = hits[hits > self.neuron.value()]
                self.neuron.setValue(int(later[0] if later.size else hits[0]))

    def select(self):
        index = self.neuron.value() - 1
        self.raw.selected = self.filtered.selected = index
        self.trace_timer.stop()
        self.pending_trace = None
        self.plot.values = None
        self.source.clear()
        self.export_button.setEnabled(False)
        self.peak.setEnabled(False)
        if self.layer:
            self.pending_trace = self.record.trace_chunks(self.layer, index, self.trace_mode.currentIndex() == 2)
            self.source.setText("Loading trace…")
            self.read_trace()
        self.render()

    def read_trace(self):
        if self.pending_trace is None:
            return
        budget = QElapsedTimer()
        budget.start()
        try:
            while True:
                next(self.pending_trace)
                if budget.elapsed() >= 5 and (self.timer.isActive() or self.record.count > 5000):
                    self.trace_timer.start()
                    return
        except StopIteration as done:
            title, values = done.value
        except (OSError, ValueError) as exc:
            self.trace_timer.stop()
            self.pending_trace = None
            self.notice(f"Could not read trace. {exc}")
            self.source.clear()
            return
        self.trace_timer.stop()
        self.pending_trace = None
        if self.trace_mode.currentIndex() == 1:
            baseline = np.percentile(values, 20)
            if not np.isfinite(baseline) or baseline <= 0 or self.record.raw.name != "/mov":
                QMessageBox.warning(self, "ΔF/F", "A raw trace with a positive baseline is required.")
                self.trace_mode.setCurrentIndex(0)
                return
            values = (values - baseline) / baseline
            title = "ΔF/F  ·  baseline P20"
        self.plot.values = values
        self.source.setText(title)
        self.peak.setEnabled(True)
        self.export_button.setEnabled(True)
        self.plot.update()
        self.value.setText(f"Value  {values[self.slider.value()]:,.2f}")

    def render(self):
        i = self.slider.value()
        r = self.record
        active = None
        if self.active_frames is not None and i < len(self.active_frames):
            active = self.active_frames[i]
        factor = self.contrast.currentData()
        low, high = r.levels
        self.raw.display(r.raw[i], (low, low + (high - low) * factor), active=active)
        if self.preview_data is not None:
            window = r.count - len(self.preview_data) + 1
            if i < len(self.preview_data):
                self.net_title.setText(f"Filtered signal   ·   frames {i+1:,}–{i+window:,}")
                self.filtered.display(self.preview_data[i], (-2, -2 + 10 * factor), active=active)
            else:
                self.net_title.setText("Filtered signal")
                self.filtered.display(None, None, f"Fewer than {window} raw frames remain in this window.")
        self.counter.setText(f"Frame {i+1:,} / {r.count:,}")
        self.plot.frame = i
        self.plot.update()
        self.value.setText(f"Value  {self.plot.values[i]:,.2f}" if self.plot.values is not None else "")

    def set_rate(self):
        self.fps = self.rate.currentData()
        self.timer.setInterval(1000 // self.fps)
        self.rebase(self.slider.value())

    def seek(self, frame):
        self.slider.setValue(frame)
        self.rebase(self.slider.value())

    def rebase(self, frame):
        self.initial_frame = frame
        self.elapsed.start()

    def jump(self):
        self.pause()
        self.slider.setValue(int(np.argmax(self.plot.values)))

    def pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self.record:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.rebase(self.slider.value())
            self.timer.start()
            self.play.setText("Pause")

    def step(self, delta):
        if self.record:
            self.pause()
            self.slider.setValue(self.slider.value() + delta)

    def advance(self):
        # Playback follows elapsed time even if decoding or painting misses a timer tick.
        target = self.initial_frame + (self.elapsed.elapsed() * self.fps + 500) // 1000
        self.slider.setValue(min(self.slider.maximum(), target))
        if self.slider.value() == self.slider.maximum():
            self.pause()

    def closeEvent(self, event):
        self.pause()
        self.trace_timer.stop()
        self.pending_trace = None
        if self.record:
            self.record.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    if sys.argv[1:] == ["--check-engine"]:
        from suns_detection import defaults
        window = Viewer(EXAMPLE)
        try:
            with tempfile.TemporaryDirectory(prefix="suns-check-") as folder:
                opts = dict(defaults(), cv=3, hz=10.0, pixel=1.047, results=folder)
                if not run_detection(window, window.record, opts):
                    return 1
                r = window.record
                return int(not (np.array_equal(r.layers[r.latest], r.layers["SUNS CV3"])
                                and np.array_equal(r.activity, r.detected_activity)))
        except Exception as error:
            print(str(error))
            return 2
        finally:
            window.close()
    if sys.argv[1:] == ["--check"]:
        window = Viewer()
        if window.record is None:
            print("Viewer started. No local demos available.")
        else:
            print(f"Loaded {window.record.path.name} with {window.record.count} frames.")
            print("Layers:", ", ".join(window.record.layers) or "none")
            for warning in window.record.warnings:
                print(warning)
        window.close()
        return 0
    window = Viewer(sys.argv[1] if len(sys.argv) > 1 else None)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

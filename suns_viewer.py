"""Read-only SUNS recording viewer. Run with suns-viewer [recording.h5]."""
from pathlib import Path
import sys

import numpy as np
from PyQt5.QtCore import Qt, QTimer, QSignalBlocker
from PyQt5.QtWidgets import (QApplication, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
                             QPushButton, QComboBox, QSlider, QSpinBox, QFileDialog,
                             QMessageBox, QShortcut)
from PyQt5.QtGui import QKeySequence

from suns_recording import Recording, CHECKS, DATA
from suns_panels import MoviePanel, SignalPanel, outlines


STYLE = """
QWidget {background: #0f1b28; color: #e6f0f6; font: 10pt "Segoe UI";}
QLabel#brand {font-size: 18pt; font-weight: bold; color: #67e0d8;}
QLabel#title {font-size: 11pt; font-weight: bold;}
QLabel#quiet {color: #abc0cf;}
QPushButton, QComboBox, QSpinBox {background: #213446; border: 1px solid #354c60;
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
        self.setWindowTitle("SUNS  |  Calcium imaging")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1080, screen.width() - 40), min(820, screen.height() - 64))
        self.setStyleSheet(STYLE)
        self.record = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 14, 22, 16)
        layout.setSpacing(11)
        self.movies = QComboBox()
        self.movies.setMinimumWidth(170)
        for name in reversed(CHECKS):
            demo = DATA / f"{name}.h5"
            if demo.is_file():
                self.movies.addItem(name, str(demo))
        self.movies.activated.connect(lambda index: self.open(self.movies.itemData(index)))
        self.import_button = button("Load masks…", self.browse_masks)
        self.import_button.setEnabled(False)
        row(layout, label("SUNS", "brand"), label("Calcium imaging"), None,
            self.movies, button("Open movie…", self.browse), self.import_button)

        self.layers = QComboBox()
        self.layers.currentIndexChanged.connect(self.change_layer)
        self.legend = QLabel()
        self.details = label("")
        row(layout, "Masks", self.layers, self.legend, None, self.details)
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
        self.play.setFixedWidth(82)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.render)
        self.counter = QLabel()
        self.counter.setMinimumWidth(130)
        self.rate = QComboBox()
        self.rate.addItems(["5 fps", "10 fps", "20 fps", "40 fps"])
        self.rate.setCurrentIndex(1)
        self.rate.currentIndexChanged.connect(self.set_rate)
        self.set_rate()
        row(layout, self.play, self.slider, self.counter, self.rate)
        self.neuron = QSpinBox()
        self.neuron.setMinimum(1)
        self.neuron.setMinimumWidth(83)
        self.neuron.valueChanged.connect(self.select)
        self.source = label("", "title")
        self.value = label("")
        self.peak = button("Jump to peak", self.jump)
        row(layout, "Neuron", self.neuron, self.source, None, self.value, self.peak)
        self.plot = SignalPanel()
        self.plot.seek.connect(self.slider.setValue)
        layout.addWidget(self.plot, 1)
        self.status = label("Choose an HDF5 movie or a grayscale TIFF stack to begin.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        for key, action in [("Space", self.toggle), ("Right", lambda: self.step(1)),
                            ("Left", lambda: self.step(-1)), ("Ctrl+O", self.browse)]:
            QShortcut(QKeySequence(key), self, activated=action)
        for widget in (self.play, self.slider, self.neuron, self.peak, self.layers):
            widget.setEnabled(False)
        self.movies.setEnabled(bool(self.movies.count()))
        initial = Path(path) if path else self.movies.currentData()
        if initial:
            self.open(initial)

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
        self.status.setText("Imported masks use pixel means. Check that the outlines match your movie.")

    def open(self, path):
        self.pause()
        path = Path(path)
        try:
            new = Recording(path)
        except Exception as err:
            self.movies.setCurrentIndex(self.movies.findData(str(self.record.path)) if self.record else -1)
            QMessageBox.warning(self, "Cannot open movie", str(err))
            return
        if self.record:
            self.record.close()
        self.record = new
        index = self.movies.findData(str(new.path))
        if index < 0:
            self.movies.addItem(new.path.name, str(new.path))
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
        self.populate_layers()
        hint = "Click a neuron or the trace to explore.   Space plays or pauses.   Arrow keys step one frame."
        if not new.layers:
            hint = "Movie only.   Space plays or pauses.   Arrow keys step one frame."
        self.status.setText("  •  ".join(new.warnings) or hint)

    def populate_layers(self, selected=None):
        with QSignalBlocker(self.layers):
            self.layers.clear()
            for key, masks in self.record.layers.items():
                self.layers.addItem(f"{key}  ({len(masks)})", key)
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
        self.peak.setEnabled(bool(paths))
        with QSignalBlocker(self.neuron):
            self.neuron.setRange(1, max(1, len(paths)))
            self.neuron.setValue(1)
        legend = '<span style="color:#61e2de">● Outlines</span>　'
        if self.layer and self.layer == self.record.prediction:
            legend += '<span style="color:#ff8292">● Active</span>　'
        legend += '<span style="color:#ffcc59">● Selected</span>'
        self.legend.setText(legend if paths else "")
        self.select()

    def pick(self, x, y):
        if self.masks is not None:
            hits = np.flatnonzero(self.masks[:, x, y]) + 1
            if hits.size:
                later = hits[hits > self.neuron.value()]
                self.neuron.setValue(int(later[0] if later.size else hits[0]))

    def select(self):
        index = self.neuron.value() - 1
        self.raw.selected = self.filtered.selected = index
        if self.layer:
            title, self.plot.values = self.record.signal(self.layer, index)
            self.source.setText(title)
        else:
            self.plot.values = None
            self.source.clear()
        self.render()

    def render(self):
        i = self.slider.value()
        r = self.record
        active = None
        if self.layer and self.layer == r.prediction and i < len(r.activity):
            active = r.activity[i]
        self.raw.display(r.raw[i], r.levels, active=active)
        if r.filtered is not None:
            if i < len(r.filtered):
                self.net_title.setText(f"Filtered signal   ·   frames {i+1:,}–{i+12:,}")
                self.filtered.display(r.filtered[i], (-2, 8), active=active)
            else:
                self.net_title.setText("Filtered signal")
                self.filtered.display(None, None, "Fewer than 12 raw frames remain in this window.")
        self.counter.setText(f"Frame {i+1:,} / {r.count:,}")
        self.plot.frame = i
        self.plot.update()
        self.value.setText(f"Value  {self.plot.values[i]:,.2f}" if self.plot.values is not None else "")

    def set_rate(self):
        self.timer.setInterval(1000 // int(self.rate.currentText().split()[0]))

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
            self.timer.start()
            self.play.setText("Pause")

    def step(self, delta):
        if self.record:
            self.pause()
            self.slider.setValue(self.slider.value() + delta)

    def advance(self):
        self.slider.setValue(self.slider.value() + 1)
        if self.slider.value() == self.slider.maximum():
            self.pause()

    def closeEvent(self, event):
        self.pause()
        if self.record:
            self.record.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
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

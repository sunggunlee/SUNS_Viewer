"""Optional SUNS setup and background processing for the desktop viewer."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from datetime import datetime

from PyQt5.QtCore import QProcess, QProcessEnvironment, QSettings, QStandardPaths, Qt
from PyQt5.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                             QProgressDialog, QPushButton)

from suns_worker import model_files, model_name


def defaults():
    home = Path.home()
    name = "Shallow-UNet-Neuron-Segmentation_SUNS"
    bases = [home / name, Path(__file__).resolve().parent.parent / name]
    root = next((p for p in bases if (p / "suns").is_dir()), bases[0])
    exe = "python.exe" if os.name == "nt" else "bin/python"
    candidates = [home / base / "envs/suns" / exe for base in ("anaconda3", "miniconda3", ".conda")]
    python = next((p for p in candidates if p.is_file()), candidates[0])
    docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
    return {"root": str(os.getenv("SUNS_ROOT", root)),
            "python": str(os.getenv("SUNS_PYTHON", python)),
            "results": str(Path(docs) / "SUNS Results")}


def validate(record, options):
    if record.raw.name != "/mov":
        raise ValueError("Select a raw mov dataset or grayscale TIFF.")
    if record.count < max(2, round(1.2 * options["hz"])) + 3:
        raise ValueError("This recording is too short for the selected acquisition rate.")
    root = Path(options["root"])
    if options["cv"] == -1:
        if not options.get("weights") or not options.get("params") or not options.get("model_pixel"):
            raise ValueError("Choose the trained weights, their parameter MAT file and the model pixel size.")
    for path in (Path(options["python"]), root / "suns/Network/shallow_unet.py",
                 *model_files(root, options["cv"], options)):
        if not path.is_file():
            raise ValueError(f"Missing file\n{path}\n\nChoose the SUNS repository and its Python interpreter.")
    # The original batch pipeline keeps both full stacks in memory.
    voxels = record.count * ((record.width + 7) // 8 * 8) * ((record.height + 7) // 8 * 8)
    need = 14 * voxels + 256 * 1024**2
    import psutil
    if need > psutil.virtual_memory().available:
        raise ValueError(f"This run may need {need / 1024**3:.1f} GiB of free memory. "
                         "Close other programs or try a shorter clip.")
    if 4 * voxels > shutil.disk_usage(tempfile.gettempdir()).free:
        raise ValueError("Insufficient space for the temporary filtered movie.")


class Setup(QDialog):
    def __init__(self, parent, record):
        super().__init__(parent)
        self.setWindowTitle("Detect neurons with SUNS")
        available = self.screen().availableGeometry()
        width = min(900, max(780, int(available.width() * .58)), available.width() - 40)
        self.setMinimumWidth(width)
        self.resize(width, min(605, available.height() - 48))
        self.record = record
        self.settings = QSettings("SUNS Viewer", "Detection")
        layout = QFormLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setHorizontalSpacing(20)
        layout.setVerticalSpacing(10)
        layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        intro = QLabel("Choose a model for this motion-corrected, single-plane movie. "
                       "Detection runs locally on the CPU.")
        intro.setWordWrap(True)
        layout.addRow(intro)
        self.model = QComboBox()
        self.model.addItem("CV10  ·  SUNS pretrained", 10)
        self.model.setToolTip("Weights describe what the network learned. Each model uses matching detection parameters.")
        layout.addRow("Model", self.model)
        self.hz = QDoubleSpinBox()
        self.hz.setRange(0.1, 500)
        self.hz.setValue(record.rate_hz or 10)
        self.hz.setSuffix(" Hz")
        self.pixel = QDoubleSpinBox()
        self.pixel.setDecimals(3)
        self.pixel.setRange(0.01, 100)
        self.pixel.setValue(record.pixel_um or 0.785)
        self.pixel.setSuffix(" µm")
        layout.addRow("Acquisition rate", self.hz)
        layout.addRow("Pixel size", self.pixel)
        if record.demo:
            text = "YST settings  ·  10 Hz acquisition and 1.047 µm/pixel. Playback speed is independent."
        elif record.rate_hz and record.pixel_um:
            text = "Values read from the movie. Confirm the acquisition rate and pixel size."
        else:
            text = "Check both values against your microscope settings. Missing metadata uses example values."
        note = QLabel(text)
        note.setWordWrap(True)
        layout.addRow(note)
        self.paths = {}
        self.custom = []
        for key, title in [("weights", "Weights  ·  .h5"), ("params", "Parameters  ·  .mat")]:
            field = self.paths[key] = QLineEdit(str(self.settings.value(key, "")))
            field.setPlaceholderText("Select a matching SUNS file")
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _, k=key: self.choose(k))
            row = QHBoxLayout()
            row.addWidget(field)
            row.addWidget(browse)
            label = QLabel(title)
            layout.addRow(label, row)
            self.custom.extend([label, field, browse])
        self.model_pixel = QDoubleSpinBox()
        self.model_pixel.setDecimals(3)
        self.model_pixel.setRange(0.01, 100)
        self.model_pixel.setValue(float(self.settings.value("model_pixel", 0.785)))
        self.model_pixel.setSuffix(" µm")
        label = QLabel("Model training pixel size")
        self.custom.extend([label, self.model_pixel])
        layout.addRow(label, self.model_pixel)
        self.model.currentIndexChanged.connect(self.update_fields)
        heading = QLabel("Detection setup  ·  Paths are remembered after the first run")
        heading.setObjectName("hint")
        layout.addRow(heading)
        for key, title in [("root", "SUNS repository"), ("python", "SUNS Python executable"), ("results", "Save results in")]:
            value = self.settings.value(key, defaults()[key])
            field = self.paths[key] = QLineEdit(str(value))
            field.setCursorPosition(0)
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _, k=key: self.choose(k))
            row = QHBoxLayout()
            row.addWidget(field)
            row.addWidget(browse)
            layout.addRow(title, row)
        self.paths["root"].textChanged.connect(self.refresh_models)
        self.refresh_models()
        note = QLabel("Choose the Python executable in your SUNS environment. The viewer and the saved demo "
                      "work without these paths. The 10 Hz filter is resampled for other rates.")
        note.setWordWrap(True)
        layout.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        run = buttons.button(QDialogButtonBox.Ok)
        run.setText("Run SUNS")
        run.setObjectName("primary")
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def refresh_models(self):
        root = Path(self.paths["root"].text())
        old = self.model.currentData() if self.model.count() > 1 else (3 if self.record.demo else 10)
        self.model.blockSignals(True)
        while self.model.count() > 1:
            self.model.removeItem(1)
        self.model.addItem("CV3  ·  YST example  ·  included", 3)
        for cv in range(3):
            if all(p.is_file() for p in model_files(root, cv)):
                self.model.addItem(f"CV{cv}  ·  Local YST", cv)
        self.model.addItem("Custom SUNS weights and parameters…", -1)
        self.model.setCurrentIndex(max(0, self.model.findData(old)))
        self.model.blockSignals(False)
        self.update_fields()

    def update_fields(self):
        custom = self.model.currentData() == -1
        for w in self.custom:
            w.setVisible(custom)
        available = self.screen().availableGeometry()
        self.resize(self.width(), min(735 if custom else 575, available.height() - 56))

    def choose(self, key):
        field = self.paths[key]
        if key in ("weights", "params"):
            pattern = "Weights (*.h5 *.hdf5)" if key == "weights" else "Parameters (*.mat)"
            choice = QFileDialog.getOpenFileName(self, "Select SUNS file", "", pattern)[0]
        elif key == "python":
            choice = QFileDialog.getOpenFileName(self, "Python in the SUNS environment")[0]
        else:
            choice = QFileDialog.getExistingDirectory(self, "Select folder", field.text())
        if choice:
            field.setText(choice)

    def confirm(self):
        required = ["root", "python", "results"]
        if self.model.currentData() == -1:
            required += ["weights", "params"]
        if any(not self.paths[key].text().strip() for key in required):
            QMessageBox.warning(self, "SUNS setup", "Choose the required setup and model paths.")
            return
        paths = {k: str(Path(self.paths[k].text().strip()).expanduser().resolve()) for k in required}
        if "weights" in paths:
            paths["model_pixel"] = self.model_pixel.value()
        self.options = dict(paths, hz=self.hz.value(), pixel=self.pixel.value(), cv=self.model.currentData())
        try:
            validate(self.record, self.options)
        except Exception as exc:
            QMessageBox.warning(self, "SUNS setup", str(exc))
            return
        for key, path in paths.items():
            self.settings.setValue(key, path)
        self.accept()


def run_detection(parent, record, options):
    """Return the result directory on success. Keep the preview only while the movie is open."""
    validate(record, options)
    source = record.path.resolve()
    base = Path(options["results"])
    base.mkdir(parents=True, exist_ok=True)
    prefix = source.stem[:48] + datetime.now().strftime("_%Y%m%d_%H%M%S_")
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    cache = tempfile.TemporaryDirectory(prefix="suns-preview-")
    preview = Path(cache.name) / "filtered.h5"
    config = Path(cache.name) / "job.json"
    config.write_text(json.dumps(dict(options, source=str(source), output=str(output),
                                      shape=record.raw.shape, preview=str(preview))), encoding="utf-8")
    try:
        if not execute(parent, options, config, "Detecting neurons"):
            return None
        mask_file = output / f"Output_Masks_{source.stem}.mat"
        record.import_masks(mask_file, "Detected " + model_name(options), preview)
        previous = getattr(record, "_preview_cache", None)
        record._preview_cache = cache
        if previous:
            previous.cleanup()
        return output
    finally:
        if getattr(record, "_preview_cache", None) is not cache:
            cache.cleanup()
        if not any(output.iterdir()):
            output.rmdir()


def execute(parent, options, config, title):
    process = QProcess(parent)
    process.setWorkingDirectory(str(config.parent))
    process.setProcessChannelMode(QProcess.MergedChannels)
    env = QProcessEnvironment.systemEnvironment()
    prefix = Path(options["python"]).parent
    if os.name == "nt":
        locations = [prefix, prefix / "Library/bin", prefix / "Scripts"]
        env.insert("PATH", os.pathsep.join(map(str, locations)) + os.pathsep + env.value("PATH"))
    for key, value in {"CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2",
                       "NUMBA_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1",
                       "OMP_NUM_THREADS": "2", "KERAS_BACKEND": "tensorflow"}.items():
        env.insert(key, value)
    if not env.contains("NUMBA_CACHE_DIR"):
        env.insert("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "suns-viewer-numba"))
    process.setProcessEnvironment(env)
    dialog = QProgressDialog("Starting SUNS. The first run may take a few minutes.", "Cancel", 0, 101, parent)
    dialog.setWindowModality(Qt.WindowModal)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(460)
    dialog.setMinimumDuration(0)
    dialog.setAutoClose(False)
    dialog.setValue(0)
    log = []

    def read():
        while process.canReadLine():
            line = bytes(process.readLine()).decode("utf-8", "replace").strip()
            if line.startswith("SUNS_PROGRESS "):
                percent, message = json.loads(line.split(" ", 1)[1])
                dialog.setLabelText(message)
                dialog.setValue(percent)
            else:
                log.append(line)

    process.readyReadStandardOutput.connect(read)
    process.finished.connect(lambda *_: dialog.accept())
    process.errorOccurred.connect(lambda *_: dialog.reject())
    dialog.canceled.connect(process.kill)
    try:
        worker = Path(__file__).resolve().with_name("suns_worker.py")
        # Windows child processes inherit PyInstaller's DLL lookup directory.
        # SUNS must use its own Python, NumPy and TensorFlow runtime libraries.
        frozen_windows = os.name == "nt" and getattr(sys, "frozen", False)
        if frozen_windows:
            import ctypes
            dll_dir = ctypes.WinDLL("kernel32", use_last_error=True).SetDllDirectoryW
            dll_dir.argtypes = [ctypes.c_wchar_p]
            if not dll_dir(None):
                raise ctypes.WinError(ctypes.get_last_error())
        try:
            process.start(options["python"], ["-I", "-B", "-u", str(worker), str(config)])
        finally:
            if frozen_windows:
                dll_dir(sys._MEIPASS)
        result = dialog.exec_()
        if process.state() != QProcess.NotRunning:
            process.kill()
            process.waitForFinished(5000)
        read()
        if dialog.wasCanceled():
            return False
        if not result or process.exitCode() or process.exitStatus() != QProcess.NormalExit:
            info = "\n".join(log[-12:]) or process.errorString()
            raise RuntimeError("SUNS did not finish. Check the selected environment.\n" + info)
        return True
    finally:
        process.deleteLater()
        dialog.deleteLater()

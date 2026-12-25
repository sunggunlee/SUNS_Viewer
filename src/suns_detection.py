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

from suns_resources import SUPPORT_PARENT
from suns_worker import model_files, model_name


def defaults():
    home = Path.home()
    name = "Shallow-UNet-Neuron-Segmentation_SUNS"
    bases = [home / name, SUPPORT_PARENT / name]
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


def setup_python(parent):
    """Use the viewer's Python for venv creation, never the frozen executable."""
    if not getattr(sys, "frozen", False) and sys.version_info[:2] == (3, 11):
        exe = Path(sys.executable)
        return str(exe.with_name("python.exe") if os.name == "nt" else exe)
    if os.name == "nt":
        import winreg
        key = r"Software\Python\PythonCore\3.11\InstallPath"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                exe = Path(winreg.QueryValue(hive, key)) / "python.exe"
                if exe.is_file():
                    return str(exe)
            except OSError:
                pass
    return QFileDialog.getOpenFileName(parent, "Select 64-bit Python 3.11 to create the SUNS environment")[0]


def install_engine(parent, python, base):
    """Keep a new environment only after both pretrained models pass inference."""
    from suns_install import PACKAGES
    base.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(base).free < 4 * 1024**3:
        raise RuntimeError("Free at least 4 GB for the SUNS installation.")
    folder = Path(tempfile.mkdtemp(prefix="cpu-", dir=base))
    src = folder / "SUNS"
    exe = folder / ("env/Scripts/python.exe" if os.name == "nt" else "env/bin/python")
    script = Path(__file__).with_name("suns_install.py")
    stages = [
        ("Creating a separate Python environment", python,
         [script, "create", folder / "env"]),
        ("Downloading SUNS and the CV10 model", exe, [script, "download", src]),
        ("Installing CPU packages (this can take several minutes)", exe,
         ["-m", "pip", "--isolated", "--disable-pip-version-check", "install",
          "--only-binary=:all:", "--no-input", "--no-cache-dir", "--no-compile", "--progress-bar", "off", *PACKAGES]),
        ("Checking CV3 and CV10 predictions", exe, [script, "check", src]),
    ]
    ready = False
    try:
        for i, (label, interpreter, args) in enumerate(stages, 1):
            if not execute(parent, {"python": str(interpreter)}, folder,
                           f"Install SUNS  ·  {i} of {len(stages)}", command=args, message=label):
                return None
        ready = True
        return {"root": str(src), "python": str(exe)}
    finally:
        if not ready:
            shutil.rmtree(folder, ignore_errors=True)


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
        intro = QLabel("Use a motion-corrected, single-plane movie. Detection runs locally on the CPU.")
        intro.setWordWrap(True)
        layout.addRow(intro)
        self.model = QComboBox()
        self.model.addItem("CV10  ·  Recommended for new movies", 10)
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
        heading = QLabel("Detection setup")
        heading.setObjectName("hint")
        self.managed = {k: str(self.settings.value("managed/" + k, "")) for k in ("root", "python")}
        root = Path(self.managed["root"])
        if not all(p.is_file() for p in (Path(self.managed["python"]), root / "suns/Network/shallow_unet.py",
                                         *model_files(root))):
            self.managed = {}
        self.install_button = QPushButton("Use installed SUNS" if self.managed else "Install SUNS…")
        self.install_button.clicked.connect(self.install)
        bar = QHBoxLayout()
        bar.addWidget(heading)
        bar.addStretch()
        bar.addWidget(self.install_button)
        layout.addRow(bar)
        for key, title in [("root", "SUNS repository"), ("python", "SUNS Python executable"), ("results", "Save results in")]:
            guess = defaults()[key]
            if key != "results" and not Path(guess).exists():
                guess = ""
            value = self.settings.value(key, guess)
            field = self.paths[key] = QLineEdit(str(value))
            field.setCursorPosition(0)
            field.setPlaceholderText("Install SUNS or browse for an existing setup")
            browse = QPushButton("Browse…")
            browse.clicked.connect(lambda _, k=key: self.choose(k))
            row = QHBoxLayout()
            row.addWidget(field)
            row.addWidget(browse)
            layout.addRow(title, row)
        self.paths["root"].textChanged.connect(self.refresh_models)
        self.refresh_models()
        self.hint = QLabel("Select the installed copy or browse for a different SUNS environment." if self.managed
                           else "Install SUNS to fill in both paths, or browse for an existing SUNS folder and its Python executable.")
        self.hint.setWordWrap(True)
        layout.addRow(self.hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        run = buttons.button(QDialogButtonBox.Ok)
        run.setText("Run SUNS")
        run.setDefault(True)
        run.setObjectName("primary")
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def install(self):
        if self.managed:
            self.use_installed()
            return
        base = Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)) / "SUNS Viewer"
        # TensorFlow wheels contain deeply nested headers on Windows.
        if os.name == "nt" and len(str(base)) > 64:
            choice = QFileDialog.getExistingDirectory(self, "Choose a short local folder for SUNS (64 characters or fewer)")
            if not choice:
                return
            base = Path(choice)
            if len(str(base)) > 64:
                QMessageBox.warning(self, "SUNS setup", "Choose a shorter path for the TensorFlow files.")
                return
        if QMessageBox.question(
                self, "Install SUNS for this account?",
                "Download SUNS from Bao et al. on GitHub and CPU packages from PyPI? "
                "Allow 4 GB of free space. The viewer will test CV3 and CV10, then select "
                "the new installation. Existing environments stay in place.\n\n" + str(base),
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        try:
            python = setup_python(self)
            if not python:
                return
            paths = install_engine(self, python, base)
            if not paths:
                return
        except Exception as exc:
            QMessageBox.warning(self, "SUNS installation failed", str(exc))
            return
        self.managed = paths
        self.install_button.setText("Use installed SUNS")
        for key, path in paths.items():
            self.settings.setValue("managed/" + key, path)
        self.use_installed()

    def use_installed(self):
        for key, path in self.managed.items():
            self.paths[key].setText(path)
            self.paths[key].setCursorPosition(0)
            self.settings.setValue(key, path)
        self.hint.setText("SUNS is ready. Confirm your model, acquisition settings and results folder, then click Run SUNS.")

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
        self.resize(self.width(), min(625 if custom else 505, available.height() - 56))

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
            QMessageBox.warning(self, "SUNS setup", "Install SUNS or choose an existing setup, then check the model and results paths.")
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


def execute(parent, options, config, title, command=None, message=None):
    process = QProcess(parent)
    process.setWorkingDirectory(str(config if command else config.parent))
    process.setProcessChannelMode(QProcess.MergedChannels)
    env = QProcessEnvironment.systemEnvironment()
    prefix = Path(options["python"]).parent
    if os.name == "nt":
        locations = [prefix, prefix / "Library/bin", prefix / "Scripts"]
        env.insert("PATH", os.pathsep.join(map(str, locations)) + os.pathsep + env.value("PATH"))
    for key, value in {"CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2",
                       "NUMBA_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1",
                       "TF_ENABLE_ONEDNN_OPTS": "0", "TF_NUM_INTRAOP_THREADS": "4",
                       "TF_NUM_INTEROP_THREADS": "1", "OMP_NUM_THREADS": "2", "KERAS_BACKEND": "tensorflow"}.items():
        env.insert(key, value)
    if not env.contains("NUMBA_CACHE_DIR"):
        env.insert("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "suns-viewer-numba"))
    process.setProcessEnvironment(env)
    dialog = QProgressDialog(message or "Starting SUNS. The first run may take a few minutes.",
                             "Cancel", 0, 0 if command else 101, parent)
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
                percent, status = json.loads(line.split(" ", 1)[1])
                dialog.setLabelText(status)
                dialog.setValue(percent)
            else:
                if message and line.startswith(("Getting SUNS", "Collecting ", "Installing collected")):
                    detail = "Unpacking packages…" if line.startswith("Installing") else line.split(" (from ")[0][:58]
                    dialog.setLabelText(message + "\n" + detail)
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
            args = command or [worker, config]
            process.start(options["python"], ["-I", "-B", "-u", *map(str, args)])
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
            if command:
                raise RuntimeError(f"{message} failed. Check internet access and 64-bit Python 3.11.\n{info[-1200:]}")
            raise RuntimeError("SUNS did not finish. Check the selected environment.\n" + info)
        return True
    finally:
        process.deleteLater()
        dialog.deleteLater()

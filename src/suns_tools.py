"""Optional analysis and export actions. Source movies and reference masks stay read-only."""
import json
from pathlib import Path
import tempfile
from contextlib import contextmanager

import h5py
import numpy as np
from scipy.io import savemat, loadmat
from PyQt5.QtCore import Qt, QSettings, QUrl, QPointF
from PyQt5.QtGui import QDesktopServices, QPainter, QPen, QColor, QImage, QPolygonF
from PyQt5.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QComboBox,
    QFileDialog, QInputDialog, QLabel, QMessageBox, QProgressDialog, QHBoxLayout,
    QVBoxLayout, QPushButton, QSpinBox, QSlider)
from suns_recording import Recording, digest
from suns_panels import MoviePanel, outlines
from suns_detection import Setup, defaults, execute, run_detection


def result_dir(w, task):
    fallback = defaults()["results"]
    folder = QFileDialog.getExistingDirectory(w, "Save " + task + " in",
              str(QSettings("SUNS Viewer", "Detection").value("results", fallback)))
    if folder:
        return Path(tempfile.mkdtemp(prefix=w.record.path.stem[:40]+"_"+task+"_", dir=folder))


def require_masks(w):
    if w.masks is None:
        raise ValueError("Select a mask layer first.")


def show_folder(w, folder):
    w.last_output = folder
    w.results_button.setToolTip(str(folder))
    w.results_button.show()


@contextmanager
def progress(w, text, count):
    bar = QProgressDialog(text, "Cancel", 0, count, w)
    bar.setWindowModality(Qt.WindowModal)
    bar.setMinimumWidth(440)
    bar.setMinimumDuration(0)
    bar.setAutoClose(False)

    def check(i):
        bar.setValue(i)
        QApplication.processEvents()
        if bar.wasCanceled():
            raise InterruptedError("Cancelled")

    try:
        yield check
    except InterruptedError:
        w.notice("Cancelled.")
    finally:
        bar.close()
        bar.deleteLater()


def scores(reference, predicted):
    """Optimal one-to-one pairing at IoU >= 0.5, using the SUNS distance rule."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import csr_matrix
    a = csr_matrix(reference.reshape(len(reference), -1), dtype=np.float64)
    b = csr_matrix(predicted.reshape(len(predicted), -1), dtype=np.float64)
    same = (a @ b.T).toarray()
    iou = same / (a.sum(axis=1).A + b.sum(axis=1).A.T - same)
    costs = np.where(iou >= .5, 1-iou, 2)
    n = int((costs[linear_sum_assignment(costs)] < 1).sum())
    return n, n/len(predicted), n/len(reference), 2*n/(len(predicted)+len(reference))


def compare_masks(w):
    layers = w.record.layers
    if len(layers) < 2:
        raise ValueError("Load another set of masks or run detection with a different model first.")
    d = QDialog(w)
    d.setWindowTitle("Compare masks")
    d.setMinimumWidth(575)
    box = QVBoxLayout(d)
    box.addWidget(QLabel("Reference layer"))
    ref = QComboBox()
    ref.addItems(list(layers))
    if "Reference" in layers:
        ref.setCurrentText("Reference")
    box.addWidget(ref)
    table = QLabel()
    box.addWidget(table)
    note = QLabel("One-to-one matches require intersection over union of at least 50%.\n"
                  "Compare predictions on the same recording and time interval.")
    if w.record.excerpt:
        note.setText("Manual labels span 5 minutes. The clip covers only 16 seconds.\n"
                     "Scores against these manual labels cannot measure clip accuracy.")
    note.setObjectName("hint")
    box.addWidget(note)

    def refresh():
        key = ref.currentText()
        rows = ["<table cellspacing='10'><tr><th>Layer</th><th>Matches</th><th>Precision</th>"
                "<th>Recall</th><th>F1</th></tr>"]
        for title, masks in layers.items():
            if title != key:
                n, p, r, f = scores(layers[key], masks)
                rows.append(f"<tr><td>{title}</td><td>{n} of {len(layers[key])}</td>"
                            f"<td>{p:.1%}</td><td>{r:.1%}</td><td>{f:.3f}</td></tr>")
        table.setText("".join(rows)+"</table>")

    ref.currentIndexChanged.connect(refresh)
    refresh()
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    buttons.rejected.connect(d.reject)
    box.addWidget(buttons)
    d.exec_()


def registration_image(frame):
    from scipy.ndimage import gaussian_filter
    raw = frame.astype("float32")
    if not np.isfinite(raw).all():
        raise ValueError("Movie contains non-finite values.")
    return gaussian_filter(raw, 1) - gaussian_filter(raw, 5)


def register(template, frame, limit):
    """Bounded, integer translation using FFT cross-correlation of a spatial bandpass."""
    from scipy.signal import fftconvolve
    from scipy.ndimage import shift
    moving = registration_image(frame)
    if moving.std() < 1e-6 or template.std() < 1e-6:
        raise ValueError("Too little spatial contrast for motion correction.")
    corr = fftconvolve(template, moving[::-1, ::-1], mode="full")
    x, y = np.array(frame.shape)-1
    crop = corr[x-limit:x+limit+1, y-limit:y+limit+1]
    offset = np.array(np.unravel_index(crop.argmax(), crop.shape)) - limit
    return shift(frame, offset, order=0, mode="nearest"), offset


def correct_motion(w):
    r = w.record
    if r.raw.name != "/mov" or min(r.width, r.height) < 8:
        raise ValueError("Open a raw grayscale movie at least 8 × 8 pixels.")
    maximum = min(100, min(r.width, r.height)//4)
    limit, ok = QInputDialog.getInt(w, "Rigid motion correction",
          "Maximum XY shift in pixels. Register each frame to the first frame.\n"
          "Output uses nearest-edge padding. Inspect the result before detection.", min(8,maximum),1,maximum)
    if not ok:
        return
    folder = result_dir(w, "registered")
    if not folder:
        return
    target = folder / (r.path.stem+"_registered.h5")
    tmp = target.with_suffix(".partial")
    template = registration_image(r.raw[0])
    motion = np.zeros((r.count, 2), dtype=np.int16)
    with progress(w, "Registering frames to frame 1", r.count) as check:
        try:
            with h5py.File(tmp, "x") as f:
                dataset = f.create_dataset("mov", shape=r.raw.shape, dtype=r.raw[0].dtype)
                for i in range(r.count):
                    check(i)
                    dataset[i], motion[i] = register(template, r.raw[i], limit)
                f["xy_shifts_px"] = motion
                f.attrs.update(source=r.path.name, registration="integer XY, frame 1, nearest edge", max_shift_px=limit)
                if r.rate_hz:
                    f.attrs["frame_rate_hz"] = r.rate_hz
                if r.pixel_um:
                    f.attrs["pixel_size_um"] = r.pixel_um
            tmp.rename(target)
        finally:
            if tmp.exists():
                tmp.unlink()
        w.open(target)
        show_folder(w, folder)
        hits = (np.abs(motion).max(axis=1)==limit).sum()
        w.notice(f"Registered movie  ·  {hits} frames reached the shift limit. Check motion before running detection.")


def batch(w):
    paths = QFileDialog.getOpenFileNames(w, "Choose movies with the same acquisition settings",
            "", "Movies (*.h5 *.hdf5 *.tif *.tiff)")[0]
    if not paths:
        return
    first = Recording(paths[0])
    try:
        setup = Setup(w, first)
        setup.setWindowTitle(f"Process {len(paths)} movies with the same model, rate and pixel size")
        if not setup.exec_():
            return
        options = setup.options
    finally:
        first.close()
    complete = 0
    errors = []
    for path in paths:
        r = None
        try:
            r = Recording(path)
            if ((r.rate_hz and not np.isclose(r.rate_hz, options['hz'], atol=.005)) or
                (r.pixel_um and not np.isclose(r.pixel_um, options['pixel'], atol=.0005))):
                raise ValueError("Metadata differs from the selected batch settings.")
            result = run_detection(w, r, options)
            if result is None:
                break
            complete += 1
        except Exception as exc:
            errors.append(Path(path).name + " — " + str(exc)[:260])
        finally:
            if r:
                r.close()
    show_folder(w, Path(options["results"]))
    QMessageBox.information(w, "Batch results", f"{complete} of {len(paths)} movies completed.\n"
        "See Show results for the separate run folders.\n" + "\n".join(errors))


def unmix(w):
    import psutil
    r = w.record
    require_masks(w)
    if r.raw.name != "/mov":
        raise ValueError("Open raw fluorescence to run TUnCaT.")
    if 16 * np.prod(r.raw.shape) + 256*1024**2 > psutil.virtual_memory().available:
        raise ValueError("Insufficient memory for unmixing. Try a shorter movie.")
    python = QSettings("SUNS Viewer", "Detection").value("python", defaults()["python"])
    python, ok = QInputDialog.getText(w, "TUnCaT  ·  α = 1",
        "Python executable with TUnCaT installed", text=str(python))
    if not ok:
        return
    if not Path(python).is_file():
        raise ValueError("Choose an existing Python executable with TUnCaT.")
    dest = result_dir(w, "unmixed")
    if not dest:
        return
    with tempfile.TemporaryDirectory() as temp:
        masks = Path(temp)/"masks.npy"
        np.save(masks, w.masks)
        config = Path(temp)/"job.json"
        config.write_text(json.dumps(dict(action="unmix", source=str(r.path.resolve()), masks=str(masks),
            output=str(dest), digest=digest(r.path), layer=w.layer)), encoding="utf-8")
        if not execute(w, dict(python=python), config, "Unmixing with TUnCaT"):
            return
    values = loadmat(dest/"viewer_traces.mat", variable_names=["traces_nmfdemix"])["traces_nmfdemix"]
    r.unmixed_layers[w.layer] = values
    w.trace_mode.model().item(2).setEnabled(True)
    w.trace_mode.setCurrentIndex(2)
    w.select()
    show_folder(w, dest)
    w.notice("TUnCaT traces saved. Use the Trace menu to switch between raw and unmixed signals.")


def revise(masks, mode, selected, other=0, region=None):
    """Return a new array so Undo never changes earlier data."""
    if mode in ("Add", "Split") and (region is None or not region.any()):
        raise ValueError("Draw a closed region by dragging across the movie.")
    if mode == "Add":
        return np.concatenate([masks, region[None]])
    if mode == "Delete":
        if len(masks) <= 1:
            raise ValueError("Keep at least one mask.")
        return np.delete(masks, selected, axis=0)
    result = masks.copy()
    if mode == "Merge":
        if selected == other:
            raise ValueError("Choose two different cells to merge.")
        result[selected] |= result[other]
        return np.delete(result, other, axis=0)
    if mode != "Split":
        raise ValueError("Unknown edit.")
    inside = masks[selected] & region
    result[selected] &= ~region
    if not inside.any() or not result[selected].any():
        raise ValueError("Enclose only the part of the selected cell that should become a new cell.")
    return np.concatenate([result, inside[None]])


class DrawPanel(MoviePanel):
    def __init__(self):
        super().__init__()
        self.points = QPolygonF()
        self.setCursor(Qt.CrossCursor)

    def point(self, event):
        rect = self.bounds()
        return QPointF((event.x()-rect.left()) * self.image.width()/rect.width(),
                       (event.y()-rect.top()) * self.image.height()/rect.height())

    def mousePressEvent(self, event):
        self.points = QPolygonF([self.point(event)])
        self.update()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.points.append(self.point(event))
            self.update()

    def mouseReleaseEvent(self, event):
        if len(self.points) < 3:
            self.points.clear()
            super().mousePressEvent(event)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.points.size() > 1:
            p = QPainter(self)
            b = self.bounds()
            p.translate(b.topLeft())
            p.scale(b.width()/self.image.width(), b.height()/self.image.height())
            p.setPen(QPen(QColor("#ffca53"), 0))
            p.setBrush(QColor(255, 196, 75, 75))
            p.drawPolygon(self.points)
            p.end()

    def selection(self):
        img = QImage(self.image.size(), QImage.Format_Grayscale8)
        img.fill(0)
        painter = QPainter(img)
        painter.setPen(Qt.NoPen)
        painter.setBrush(Qt.white)
        painter.drawPolygon(self.points)
        painter.end()
        buf = img.constBits().asstring(img.sizeInBytes())
        return np.frombuffer(buf, dtype=np.uint8).reshape(img.height(), -1)[:, :img.width()].T > 0


class Editor(QDialog):
    def __init__(self, w):
        super().__init__(w)
        self.setWindowTitle("Edit a copy of the masks")
        self.resize(min(940, w.width()), min(740, w.height()))
        self.r = w.record
        self.history = [w.masks] if w.masks is not None else [np.zeros((0, self.r.width, self.r.height), bool)]
        box = QVBoxLayout(self)
        box.addWidget(QLabel("Click a cell to select. Drag around a new cell or the part to split off. "
                             "Save as a new mask file."))
        self.panel = DrawPanel()
        self.panel.picked.connect(self.pick)
        box.addWidget(self.panel, 1)
        self.frame = QSlider(Qt.Horizontal)
        self.frame.setRange(0, self.r.count-1)
        self.frame.setValue(w.slider.value())
        self.frame.valueChanged.connect(self.refresh)
        box.addWidget(self.frame)
        line = QHBoxLayout()
        box.addLayout(line)
        self.first, self.second = QSpinBox(), QSpinBox()
        for title, field in [("Selected", self.first), ("Merge with", self.second)]:
            line.addWidget(QLabel(title))
            field.setMinimum(1)
            line.addWidget(field)
        for name in ("Add", "Delete", "Split", "Merge", "Undo"):
            btn = QPushButton(name)
            btn.clicked.connect(lambda _, op=name: self.edit(op))
            line.addWidget(btn)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.refresh()
        self.first.setValue(w.neuron.value())
        self.second.setValue(2)
        self.first.valueChanged.connect(self.refresh)
        self.refresh()

    def pick(self, x, y):
        hits = np.flatnonzero(self.history[-1][:,x,y])
        if hits.size:
            self.first.setValue(int(hits[0])+1)

    def refresh(self):
        for field in (self.first, self.second):
            field.setMaximum(max(1, len(self.history[-1])))
        self.panel.selected = self.first.value()-1
        self.panel.paths = outlines(self.history[-1])
        self.panel.display(self.r.raw[self.frame.value()], self.r.levels)

    def edit(self, op):
        if op == "Undo":
            if len(self.history) > 1:
                self.history.pop()
        else:
            if op != "Add" and not len(self.history[-1]):
                return
            try:
                result = revise(self.history[-1], op, self.first.value()-1,
                                self.second.value()-1, self.panel.selection())
            except ValueError as e:
                QMessageBox.warning(self, "Edit masks", str(e))
                return
            self.history.append(result)
            self.history = self.history[-15:]
        self.panel.points.clear()
        self.refresh()
        if op in ("Add", "Split"):
            self.first.setValue(len(self.history[-1]))


def edit_masks(w):
    d = Editor(w)
    if not d.exec_() or not len(d.history[-1]):
        return
    folder = result_dir(w, "edited")
    if not folder:
        return
    file = folder / ("Output_Masks_"+w.record.path.stem+".mat")
    savemat(file, dict(Masks=d.history[-1], source_sha256=digest(w.record.path)),do_compression=True)
    w.record.import_masks(file, "Edited")
    w.populate_layers("Edited")
    show_folder(w, folder)
    w.notice("Edited masks saved separately. Activity and unmixed traces need to be recalculated.")


def overlay_frame(w, i, scale):
    r = w.record
    low, high = r.levels
    scale_lum = 255 / max(1e-8, (high-low)*w.contrast.currentData())
    frame = np.ascontiguousarray(np.clip((r.raw[i].T.astype(float)-low)*scale_lum,0,255), dtype=np.uint8)
    image = QImage(frame.data, r.width, r.height, frame.strides[0], QImage.Format_Grayscale8)
    width, height = r.width*scale, r.height*scale
    canvas = QImage(width+width%2, height+height%2, QImage.Format_RGB32)
    canvas.fill(Qt.black)
    painter = QPainter(canvas)
    painter.scale(scale,scale)
    painter.drawImage(0,0,image)
    active = w.active_frames
    for idx,path in enumerate(w.raw.paths):
        on = active is not None and i < len(active) and active[i, idx]
        pen = QPen(QColor("#ff8292" if on else "#61e2de"), 2 if on else 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPath(path)
    painter.end()
    return np.frombuffer(canvas.constBits().asstring(canvas.sizeInBytes()), dtype='uint8').reshape(
        canvas.height(), canvas.width(), 4)[:,:,:3].copy()


def write_video(w, target, fps, check):
    import os
    scale = max(1, min(6, 960 // max(w.record.width, w.record.height)))
    sample = overlay_frame(w, 0, scale)
    height, width = sample.shape[:2]
    if target.exists():
        raise FileExistsError("Choose a new filename for the video.")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder)/"export.mp4"
        try:
            from imageio_ffmpeg import write_frames
        except ImportError:
            import cv2
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
            if not writer.isOpened():
                raise ValueError("No MP4 encoder is available. Install imageio-ffmpeg.")
            send, finish = writer.write, writer.release
        else:
            writer = write_frames(str(tmp), (width,height), pix_fmt_in="bgr24", fps=fps,
                                  codec="libx264", macro_block_size=1, output_params=["-threads","2"])
            writer.send(None)
            send, finish = writer.send, writer.close
        try:
            for i in range(w.record.count):
                check(i)
                send(overlay_frame(w, i, scale).tobytes() if hasattr(writer, "send")
                     else overlay_frame(w, i, scale))
        finally:
            finish()
        if not tmp.exists() or tmp.stat().st_size < 100:
            raise ValueError("Video encoding failed.")
        with target.open("xb") as stream, tmp.open("rb") as src:
            import shutil
            shutil.copyfileobj(src, stream)


def export_video(w):
    require_masks(w)
    fps, ok = QInputDialog.getDouble(w, "Export overlay video", "Video frame rate (Hz)",
                                      w.record.rate_hz or 10., .1, 500, 2)
    if not ok:
        return
    name = QFileDialog.getSaveFileName(w, "Save video to a new file", w.record.path.stem+"_overlay.mp4",
                                      "Video (*.mp4)")[0]
    if not name:
        return
    target = Path(name).with_suffix(".mp4")
    with progress(w, "Encoding movie with outlines", w.record.count) as check:
        write_video(w, target, fps, check)
        show_folder(w, target.parent)
        w.notice("Overlay saved to "+target.name)

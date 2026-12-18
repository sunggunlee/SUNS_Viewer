"""Read SUNS movies and verified, optional results without importing the training stack."""
from collections import OrderedDict
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path

import h5py
import numpy as np
import tifffile
from scipy.io import loadmat

from suns_resources import CHECKS, EXAMPLE, EXAMPLE_HASH, RESOURCES, PREDICTIONS_HASH

HOME = Path.home()
DATA = Path(os.getenv("SUNS_DATA", HOME / "Shallow-UNet-Neuron-Segmentation_SUNS/demo/data"))
SUPPORT = Path(os.getenv("SUNS_SUPPORT", Path(__file__).resolve().parent.parent))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def movie(handle):
    """Accept only known, numeric time-first datasets. A weights file is also HDF5."""
    for key in ("mov", "network_input"):
        ds = handle.get(key)
        if (isinstance(ds, h5py.Dataset) and ds.ndim == 3 and min(ds.shape) > 0
                and ds.dtype.kind in "uif"):
            return ds
    raise ValueError("Choose an HDF5 movie with a 3-D mov or network_input dataset.")


class TiffMovie:
    """Expose one grayscale TIFF page per frame in SUNS (time, x, y) order."""
    name = "/mov"

    def __init__(self, handle):
        self.pages = handle.pages
        series = handle.series[0]
        if (len(handle.series) != 1 or series.axes not in ("TYX", "QYX", "IYX")
                or len(self.pages) != series.shape[0] or series.dtype.kind not in "uif"
                or any(page.shape != series.shape[1:] for page in self.pages)):
            raise ValueError("Choose a single grayscale TIFF stack with one page per frame.")
        self.shape = (len(self.pages), series.shape[2], series.shape[1])

    def __getitem__(self, key):
        if isinstance(key, slice):
            return np.stack([self[i] for i in range(*key.indices(len(self.pages)))])
        return self.pages[key].asarray().T


class Recording:
    """Own the open files for one session. A filename match alone never attaches results."""

    def __init__(self, path, data=DATA, support=SUPPORT):
        self.path = Path(path).resolve()
        info = self.path.stat()
        self.identity = (info.st_size, info.st_mtime_ns)
        self.files = ExitStack()
        self.filtered = self.activity = self.unmixed = None
        self.detected_activity = self.detected_preview = self.imported_activity = None
        self.prediction = None
        self.layers = {}
        self.traces = OrderedDict()
        self.mask_files = {}
        self.warnings = []
        self.demo = self.excerpt = False
        self.estimates = {}
        self.latest = None
        self.unmixed_layers = {}
        self.rate_hz = self.pixel_um = None
        try:
            if self.path.suffix.lower() in (".tif", ".tiff"):
                self.raw = TiffMovie(self.files.enter_context(tifffile.TiffFile(self.path)))
            else:
                self.raw = movie(self.files.enter_context(h5py.File(self.path, "r")))
            self.count, self.width, self.height = self.raw.shape
            sample = self.raw[0].astype(float)
            self.levels = np.nanpercentile(sample, [0.5, 99.8])
            name = self.path.stem
            if self.raw.name == "/mov" and hasattr(self.raw, "file"):
                attrs = self.raw.file.attrs
                for key, field, lower, upper in [("frame_rate_hz", "rate_hz", .1, 500),
                                                 ("pixel_size_um", "pixel_um", .01, 100)]:
                    try:
                        value = float(attrs.get(key))
                        if lower <= value <= upper:
                            setattr(self, field, value)
                    except (ValueError, TypeError, OverflowError):
                        pass
            if self.path.name == EXAMPLE.name and digest(self.path) == EXAMPLE_HASH:
                self.demo = self.excerpt = True
                self.prediction = "SUNS CV3"
                companion = RESOURCES / "Predictions.npz"
                if digest(companion) != PREDICTIONS_HASH:
                    raise ValueError("The built-in prediction file has changed.")
                with np.load(companion, allow_pickle=False) as saved:
                    self.filtered = saved["filtered"]
                    self.layers[self.prediction] = saved["masks"]
                    self.activity = saved["active"]
                self.layers["Reference"] = self.raw.file["reference"][:].astype(bool)
            elif name in CHECKS and self.path.suffix.lower() in (".h5", ".hdf5"):
                self._load_demo(name, Path(data), Path(support))
        except Exception:
            self.close()
            raise

    def _load_demo(self, name, data, support):
        expected = CHECKS[name]
        raw_key = f"data/{name}.h5"
        if digest(self.path) != expected[raw_key]:
            self.warnings.append("Different file with a demo name. Showing this movie alone.")
            return
        self.demo = True
        self.rate_hz, self.pixel_um = 10., 1.047
        verified = {}
        for key, checksum in expected.items():
            if key == raw_key:
                continue
            root, relative = key.split("/", 1)
            path = (data if root == "data" else support) / relative
            try:
                if digest(path) == checksum:
                    verified[key] = path
                    continue
            except OSError:
                pass
            self.warnings.append(f"Missing or changed, skipped {relative}")

        network = verified.get(f"data/noSF/network_input/{name}.h5")
        if network:
            self.filtered = movie(self.files.enter_context(h5py.File(network, "r")))
        mode = " online" if name == "YST_part21" else ""
        result = verified.get(f"data/noSF/output_masks{mode}/Output_Masks_{name}.mat")
        if result:
            self.prediction = "SUNS" + mode
            masks = loadmat(result, variable_names=["Masks", "times_active"])
            predicted = self.layers[self.prediction] = masks["Masks"].astype(bool)
            # Active indices refer to the start of each 12-frame filter window.
            self.activity = np.zeros((self.count - 11, len(predicted)), bool)
            for i, times in enumerate(masks["times_active"].ravel()):
                self.activity[times.ravel().astype(int), i] = True
            traces = verified.get(f"support/TUnCaT/data/unmixed_traces/alpha= 1.000/{name}.mat")
            if traces:
                values = loadmat(traces, variable_names=["traces_nmfdemix"])["traces_nmfdemix"]
                if values.shape == (self.count, len(predicted)):
                    self.unmixed = values
        gt = verified.get(f"support/SUNS_paper_reproduction_main/demo/data/GT Masks/FinalMasks_{name}.mat")
        if gt:
            with h5py.File(gt, "r") as handle:
                self.layers["Reference"] = handle["FinalMasks"][:].astype(bool)

    def import_masks(self, path, layer="Imported", preview=None):
        """Attach explicitly chosen SUNS output without reusing any saved traces."""
        if Path(path).stem != f"Output_Masks_{self.path.stem}":
            raise ValueError(f"Expected Output_Masks_{self.path.stem}.mat for this movie.")
        result = loadmat(path, variable_names=["Masks", "times_active", "window_frames", "source_sha256"])
        if "source_sha256" in result and str(result["source_sha256"].item()) != digest(self.path):
            raise ValueError("These masks were created from a different recording.")
        values = result.get("Masks")
        if values is not None and values.shape == (0, self.width, self.height):
            raise ValueError("SUNS found no cells. Review the recording and acquisition settings.")
        if (values is None or values.ndim != 3 or not len(values)
                or values.shape[1:] != (self.width, self.height)
                or values.dtype.kind not in "buif" or not np.isfinite(values).all()):
            raise ValueError(f"Expected Masks shaped (cells, {self.width}, {self.height}).")
        masks = values > 0
        if not masks.any(axis=(1, 2)).all():
            raise ValueError("One or more masks are empty.")
        activity = None
        if "window_frames" in result and "times_active" in result:
            window = int(result["window_frames"].item())
            entries = result["times_active"].ravel()
            if not 1 <= window <= self.count or len(entries) != len(masks):
                raise ValueError("Activity dimensions do not match this movie and mask count.")
            activity = np.zeros((self.count - window + 1, len(masks)), dtype=bool)
            for i, times in enumerate(entries):
                indices = times.ravel()
                if (indices.dtype.kind not in "iuf" or not np.isfinite(indices).all()
                        or (indices < 0).any() or (indices >= len(activity)).any()
                        or (indices != np.floor(indices)).any()):
                    raise ValueError("Activity indices do not fit this movie.")
                activity[indices.astype(int), i] = True
        if preview is not None:
            if activity is None:
                raise ValueError("Missing SUNS activity metadata.")
            opened = h5py.File(preview, "r")
            try:
                signal = movie(opened)
                if signal.shape != (len(activity), self.width, self.height):
                    raise ValueError("The filtered movie has unexpected dimensions.")
            except Exception:
                opened.close()
                raise
            if self.detected_preview is not None:
                self.detected_preview.file.close()
            self.files.enter_context(opened)
            self.detected_preview, self.detected_activity = signal, activity
            self.latest = layer
            self.estimates[layer] = activity
            for prior in list(self.layers):
                if prior == layer:
                    del self.layers[prior]
        elif layer == "Imported":
            self.imported_activity = activity
        elif layer.startswith("Detected "):
            self.estimates[layer] = activity
        self.mask_files[layer] = (Path(path).resolve(), digest(Path(path)))
        self.unmixed_layers.pop(layer, None)
        for key in list(self.traces):
            if key[0] == layer:
                del self.traces[key]
        self.layers[layer] = masks

    def display_data(self, layer):
        if layer in self.estimates:
            return self.detected_preview if layer == self.latest else None, self.estimates[layer]
        if layer == "Imported":
            # Saved files record activity but do not contain the original filtered stack.
            return None, self.imported_activity
        if layer and layer == self.prediction:
            return self.filtered, self.activity
        preview = self.detected_preview if self.detected_preview is not None else self.filtered
        return preview, None

    def trace_chunks(self, layer, index, unmixed=True):
        """Yield between bounded reads so trace selection cannot block movie playback."""
        if unmixed and layer in self.unmixed_layers:
            return "TUnCaT · unmixed", self.unmixed_layers[layer][:, index]
        if unmixed and layer == "SUNS" and self.unmixed is not None:
            return "TUnCaT · unmixed", self.unmixed[:, index]
        key = (layer, index)
        if key not in self.traces:
            mask = self.layers[layer][index]
            x, y = np.nonzero(mask)
            box = np.s_[x.min():x.max()+1, y.min():y.max()+1]
            local = mask[box]
            # TIFFs are decoded a page at a time. HDF5 can read just a bounding rectangle.
            tiff = isinstance(self.raw, TiffMovie)
            size = max(1, min(8 if tiff else 64, 1_000_000 // mask.size))
            trace = np.empty(self.count)
            for start in range(0, self.count, size):
                selection = slice(start, start+size)
                if tiff:
                    data = self.raw[selection][:, mask]
                else:
                    data = self.raw[(selection,) + box][:, local]
                trace[selection] = data.mean(axis=1)
                yield
            self.traces[key] = trace
            while len(self.traces) > 32:
                self.traces.popitem(last=False)
        self.traces.move_to_end(key)
        source = "Mean raw fluorescence" if self.raw.name == "/mov" else "Mean network input"
        return source, self.traces[key]

    def close(self):
        self.files.close()
        if getattr(self, "_preview_cache", None):
            self._preview_cache.cleanup()
            self._preview_cache = None

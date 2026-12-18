"""Read SUNS movies and verified, optional results without importing the training stack."""
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path

import h5py
import numpy as np
import tifffile
from scipy.io import loadmat

from suns_examples import CHECKS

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
        self.path = Path(path)
        self.files = ExitStack()
        self.filtered = self.activity = self.unmixed = None
        self.prediction = None
        self.layers = {}
        self.warnings = []
        self.demo = False
        try:
            if self.path.suffix.lower() in (".tif", ".tiff"):
                self.raw = TiffMovie(self.files.enter_context(tifffile.TiffFile(self.path)))
            else:
                self.raw = movie(self.files.enter_context(h5py.File(self.path, "r")))
            self.count, self.width, self.height = self.raw.shape
            sample = self.raw[0].astype(float)
            self.levels = np.nanpercentile(sample, [0.5, 99.8])
            name = self.path.stem
            if name in CHECKS and self.path.suffix.lower() in (".h5", ".hdf5"):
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

    def import_masks(self, path):
        """Attach explicitly chosen SUNS output without reusing any saved traces."""
        if Path(path).stem != f"Output_Masks_{self.path.stem}":
            raise ValueError(f"Expected Output_Masks_{self.path.stem}.mat for this movie.")
        values = loadmat(path, variable_names=["Masks"]).get("Masks")
        if (values is None or values.ndim != 3 or not len(values)
                or values.shape[1:] != (self.width, self.height)
                or values.dtype.kind not in "buif" or not np.isfinite(values).all()):
            raise ValueError(f"Expected Masks shaped (cells, {self.width}, {self.height}).")
        masks = values > 0
        if not masks.any(axis=(1, 2)).all():
            raise ValueError("One or more masks are empty.")
        self.layers["Imported"] = masks

    def signal(self, layer, index):
        if layer == "SUNS" and self.unmixed is not None:
            return "TUnCaT · unmixed", self.unmixed[:, index]
        mask = self.layers[layer][index]
        # Bound each read for larger user recordings.
        size = max(1, min(128, 2_000_000 // mask.size))
        means = [self.raw[start:start + size][:, mask].mean(axis=1)
                 for start in range(0, self.count, size)]
        source = "Mean raw fluorescence" if self.raw.name == "/mov" else "Mean network input"
        return source, np.concatenate(means)

    def close(self):
        self.files.close()

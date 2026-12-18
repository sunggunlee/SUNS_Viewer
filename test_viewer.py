"""Run with python -m unittest -v. The real-data checks skip without the local demo."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import tifffile
from scipy.io import savemat
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from suns_recording import DATA, SUPPORT, CHECKS, Recording
from suns_viewer import Viewer

app = QApplication.instance() or QApplication([])


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.path = self.directory / "YST_part22.h5"
        with h5py.File(self.path, "w") as f:
            f["mov"] = np.arange(120).reshape(5, 6, 4)

    def test_same_name_does_not_attach_other_movie_results(self):
        r = Recording(self.path)
        self.addCleanup(r.close)
        self.assertFalse(r.demo)
        self.assertTrue(r.warnings)
        self.assertIsNone(r.unmixed)
        self.assertFalse(r.layers)
        self.assertEqual(r.raw.file.mode, "r")

    def test_empty_launch_and_invalid_input(self):
        with patch("suns_viewer.DATA", self.directory / "empty"):
            w = Viewer()
        self.addCleanup(w.close)
        self.assertIsNone(w.record)
        self.assertFalse(w.play.isEnabled())
        w.open(self.path)
        self.assertTrue(w.filtered.isHidden())
        self.assertFalse(w.neuron.isEnabled())
        w.step(1)
        self.assertEqual(w.slider.value(), 1)
        bad = self.directory / "weights.h5"
        with h5py.File(bad, "w") as f:
            f["weights"] = np.zeros((2, 3, 4))
        with patch("suns_viewer.QMessageBox.warning") as message:
            w.open(bad)
            message.assert_called_once()
        self.assertEqual(w.record.path, self.path)
        self.assertTrue(w.record.raw.id.valid)

    def test_network_only_and_close(self):
        with h5py.File(self.path, "w") as f:
            f["network_input"] = np.zeros((3, 8, 4))
        w = Viewer(self.path)
        self.assertEqual(w.raw_title.text(), "Network input")
        self.assertIsNone(w.plot.values)
        w.close()
        self.assertFalse(w.record.raw.id.valid)

    def test_tiff_axes_and_imported_masks(self):
        data = np.arange(6 * 4 * 8, dtype=np.uint16).reshape(6, 4, 8)
        path = self.directory / "new.tif"
        tifffile.imwrite(path, data, photometric="minisblack")
        masks = np.zeros((1, 8, 4), dtype=np.uint8)
        masks[0, 5, 2] = 1
        saved = self.directory / "Output_Masks_new.mat"
        savemat(saved, {"Masks": masks})
        w = Viewer(path)
        self.addCleanup(w.close)
        self.assertEqual(w.record.raw.shape, (6, 8, 4))
        with patch("suns_viewer.QFileDialog.getOpenFileName", return_value=(str(saved), "")):
            w.import_button.click()
        self.assertEqual(w.layer, "Imported")
        np.testing.assert_array_equal(w.plot.values, data[:, 2, 5])
        self.assertIsNone(w.raw.active)

    def test_reject_mismatched_or_empty_masks(self):
        r = Recording(self.path)
        self.addCleanup(r.close)
        with self.assertRaises(ValueError):
            r.import_masks(self.directory / "Output_Masks_other.mat")
        path = self.directory / "Output_Masks_YST_part22.mat"
        for bad in (np.ones((1, 4, 6)), np.zeros((1, 6, 4))):
            savemat(path, {"Masks": bad})
            with self.assertRaises(ValueError):
                r.import_masks(path)
        self.assertFalse(r.layers)


@unittest.skipUnless(all((DATA / (name + ".h5")).exists() for name in CHECKS)
                     and (SUPPORT / "SUNS_paper_reproduction_main").is_dir(),
                     "local demo files not installed")
class DemoTests(unittest.TestCase):
    def test_switch_all_movies_and_layers(self):
        w = Viewer()
        self.addCleanup(w.close)
        self.assertEqual(w.movies.count(), 4)
        self.assertEqual(w.record.path.stem, "YST_part22")
        for part, predicted, reference in [(22, 71, 79), (21, 106, 89), (12, 71, 99), (11, 66, 75)]:
            if part != 22:
                previous = w.record
                w.open(DATA / f"YST_part{part}.h5")
                self.assertFalse(previous.raw.id.valid)
                self.assertFalse(previous.filtered.id.valid)
            r = w.record
            self.assertFalse(r.warnings)
            self.assertEqual(r.raw.shape, (3000, 120, 88))
            self.assertEqual(r.filtered.shape, (2989, 120, 88))
            self.assertEqual(r.activity.shape, (2989, predicted))
            self.assertEqual(len(w.masks), predicted)
            self.assertEqual(w.layer, "SUNS online" if part == 21 else "SUNS")
            self.assertEqual(r.unmixed is not None, part == 22)
            self.assertTrue(np.all(np.isfinite(w.plot.values)))
            w.layers.setCurrentIndex(1)
            self.assertEqual(w.layer, "Reference")
            self.assertEqual(len(w.masks), reference)
            self.assertEqual(w.source.text(), "Mean raw fluorescence")
            np.testing.assert_allclose(w.plot.values[0], r.raw[0][w.masks[0]].mean())
            w.layers.setCurrentIndex(2)
            self.assertIsNone(w.plot.values)
            self.assertFalse(w.raw.paths)
        self.assertEqual(w.movies.count(), 4)

    def test_selection_timing_and_end_of_playback(self):
        w = Viewer(DATA / "YST_part22.h5")
        self.addCleanup(w.close)
        w.show()
        app.processEvents()
        x, y = np.argwhere(w.masks[3] & (w.masks.sum(axis=0) == 1))[0]
        rect = w.filtered.bounds()
        target = QPoint(int(rect.left() + rect.width() * (x + .5) / 120),
                        int(rect.top() + rect.height() * (y + .5) / 88))
        QTest.mouseClick(w.filtered, Qt.LeftButton, pos=target)
        self.assertEqual(w.neuron.value(), 4)
        np.testing.assert_array_equal(w.plot.values, w.record.unmixed[:, 3])
        w.peak.click()
        self.assertEqual(w.slider.value(), int(w.plot.values.argmax()))
        QTest.mouseClick(w.plot, Qt.LeftButton, pos=QPoint(56, 20))
        self.assertEqual(w.slider.value(), 0)
        w.slider.setValue(2988)
        self.assertIsNotNone(w.filtered.image)
        w.step(1)
        self.assertIsNone(w.filtered.image)
        self.assertIsNone(w.raw.active)
        w.slider.setValue(2998)
        w.play.click()
        QTest.qWait(250)
        self.assertEqual(w.slider.value(), 2999)
        self.assertIsNotNone(w.raw.image)
        self.assertFalse(w.timer.isActive())

    def test_modified_companions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "noSF/output_masks").mkdir(parents=True)
            (d / "noSF/output_masks/Output_Masks_YST_part22.mat").write_bytes(b"wrong masks")
            r = Recording(DATA / "YST_part22.h5", data=d)
            self.addCleanup(r.close)
            self.assertTrue(r.warnings)
            self.assertNotIn("SUNS", r.layers)
            self.assertIn("Reference", r.layers)
            self.assertIsNone(r.unmixed)
            self.assertIsNone(r.filtered)


if __name__ == "__main__":
    unittest.main()

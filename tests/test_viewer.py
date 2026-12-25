"""Run with python -m unittest -v. The real-data checks skip without the local demo."""
import os
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from suns_recording import DATA, SUPPORT, CHECKS, Recording, digest
from suns_detection import defaults, run_detection, validate
from suns_worker import model_files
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
        with patch("suns_viewer.DATA", self.directory / "empty"), patch("suns_viewer.EXAMPLE", self.directory / "missing.h5"):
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
        self.assertFalse(w.detect_button.isEnabled())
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

    def test_per_movie_layers_and_changed_mask_file(self):
        other = self.directory / "example.h5"
        with h5py.File(other, "w") as f:
            f["mov"] = np.ones((5, 6, 4))
        w = Viewer(self.path)
        self.addCleanup(w.close)
        count = w.movies.count()
        mask = self.directory / "Output_Masks_YST_part22.mat"
        savemat(mask, {"Masks": np.ones((1, 6, 4))})
        with patch("suns_viewer.QFileDialog.getOpenFileName", return_value=(str(mask), "")):
            w.import_button.click()
        self.assertEqual(w.layer, "Imported")
        w.open(other)
        self.assertEqual(w.movies.count(), count+1)
        self.assertNotIn("Imported", w.record.layers)
        w.open(self.path)
        self.assertEqual(w.movies.count(), count+1)
        self.assertEqual(w.layer, "Imported")
        w.open(other)
        mask.write_bytes(b"replaced")
        w.open(self.path)
        self.assertNotIn("Imported", w.record.layers)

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


class DetectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        with patch("suns_viewer.DATA", self.directory):
            self.w = Viewer()
        self.addCleanup(self.w.close)
        self.record = self.w.record
        self.options = dict(defaults(), cv=10, hz=10, pixel=0.785, results=str(self.directory))

    def test_first_launch_only_lists_available_movies(self):
        from suns_resources import EXAMPLE
        self.assertEqual(self.w.movies.count(), 1)
        self.assertEqual(Path(self.w.movies.currentData()), EXAMPLE)
        with patch("suns_viewer.DATA", self.directory):
            local = self.directory / "YST_part11.h5"
            local.touch()
            viewer = Viewer()
            self.addCleanup(viewer.close)
            self.assertEqual(viewer.movies.count(), 2)
            self.assertEqual(Path(viewer.movies.currentData()), EXAMPLE)
            self.assertEqual(Path(viewer.movies.itemData(1)), local)

    def test_demo_and_csv(self):
        w = self.w
        self.assertTrue(w.detect_button.isEnabled())
        self.assertEqual(w.record.raw.shape, (160, 120, 88))
        self.assertEqual(len(w.masks), 14)
        self.assertTrue(w.record.excerpt)
        self.assertEqual(w.layer, "SUNS CV3")
        self.assertEqual(len(w.record.layers["Reference"]), 79)
        trace = w.plot.values.copy()
        image = w.raw.image.copy()
        w.contrast.setCurrentIndex(2)
        self.assertNotEqual(image, w.raw.image)
        np.testing.assert_array_equal(trace, w.plot.values)
        dest = self.directory / "trace.csv"
        with patch("suns_viewer.QFileDialog.getSaveFileName", return_value=(str(dest), "")):
            w.export_button.click()
        data = np.loadtxt(dest, delimiter=",", skiprows=1)
        np.testing.assert_array_equal(data[:, 0], np.arange(1, 161))
        np.testing.assert_allclose(data[:, 1], w.plot.values)
        w.example()
        self.assertEqual(w.movies.count(), 1)

    def test_guardrails(self):
        options = dict(self.options, root=str(self.directory), python=str(self.directory / "python"))
        with self.assertRaisesRegex(ValueError, "too short"):
            validate(self.record, dict(options, hz=500))
        with self.assertRaisesRegex(ValueError, "Missing file"):
            validate(self.record, options)
        for p in [Path(options["python"]), self.directory / "suns/Network/shallow_unet.py",
                  *model_files(self.directory)]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        with patch("psutil.virtual_memory") as memory:
            memory.return_value.available = 0
            with self.assertRaisesRegex(ValueError, "free memory"):
                validate(self.record, options)

    def test_reopen_saved_detection_and_reject_wrong_source(self):
        r, w = self.record, self.w
        path = self.directory / "Output_Masks_YST_excerpt.mat"
        times = np.empty((1, 1), dtype=object)
        times[0, 0] = np.array([0, 148])
        values = dict(Masks=w.masks[:1], window_frames=12, times_active=times)
        savemat(path, dict(values, source_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "different recording"):
            r.import_masks(path)
        values["source_sha256"] = digest(r.path)
        savemat(path, values)
        preview = self.directory / "preview.h5"
        with h5py.File(preview, "x") as h:
            h.create_dataset("network_input", shape=(149, 120, 88), dtype="float32")
        r.import_masks(path, "Detected CV10", preview)
        w.populate_layers("Detected CV10")
        self.assertEqual(len(w.masks), 1)
        self.assertTrue(w.raw.active[0])
        self.assertIsNotNone(w.filtered.image)
        w.slider.setValue(149)
        self.assertIsNone(w.raw.active)
        self.assertIsNone(w.filtered.image)
        w.example()
        w.record.import_masks(path)
        w.populate_layers("Imported")
        self.assertIsNone(w.preview_data)
        self.assertTrue(w.raw.active[0])
        times[0, 0] = np.array([-1])
        savemat(path, values)
        with self.assertRaisesRegex(ValueError, "indices"):
            w.record.import_masks(path)
        self.assertTrue(w.active_frames[0, 0])

    @unittest.skipUnless(os.getenv("SUNS_TEST_ENGINE") == "1", "optional SUNS engine test")
    def test_real_engine_on_yst(self):
        result = run_detection(self.w, self.record, dict(self.options, cv=3, pixel=1.047))
        self.assertTrue((result / "run.json").is_file())
        self.assertEqual(self.record.detected_preview.shape, (149, 120, 88))
        np.testing.assert_array_equal(self.record.layers["Detected CV3"], self.w.masks)
        np.testing.assert_array_equal(self.record.detected_activity, self.record.activity)

    def test_setup_is_optional_and_remembers_only_verified_installs(self):
        import suns_detection as d
        from PyQt5.QtCore import QSettings
        settings = QSettings(str(self.directory / "test.ini"), QSettings.IniFormat)
        settings.setValue("python", "existing")
        paths = {"python": str(self.directory / "python"), "root": str(self.directory)}
        for path in (Path(paths["python"]), self.directory / "suns/Network/shallow_unet.py",
                     *model_files(self.directory)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with patch.object(d, "QSettings", return_value=settings), \
                patch.object(d.QStandardPaths, "writableLocation", return_value="."), \
                patch.object(d, "setup_python", return_value="python"), \
                patch.object(d, "install_engine", side_effect=[None, paths]) as install, \
                patch.object(d.QMessageBox, "question", return_value=d.QMessageBox.Yes):
            setup = d.Setup(self.w, self.record)
            install.assert_not_called()
            setup.install()
            self.assertEqual(settings.value("python"), "existing")
            setup.install()
            self.assertEqual(setup.model.currentData(), 3)
            setup.close()
            reopened = d.Setup(self.w, self.record)
            self.assertEqual(reopened.paths["python"].text(), paths["python"])
            reopened.paths["root"].clear()
            reopened.install()
            self.assertEqual(reopened.paths["root"].text(), paths["root"])
            self.assertEqual(install.call_count, 2)
            reopened.close()

    def test_failed_install_preserves_existing_files(self):
        import suns_detection as d
        existing = self.directory / "old"
        existing.touch()
        with patch.object(d, "execute", side_effect=[True, False, RuntimeError("offline")]):
            self.assertIsNone(d.install_engine(self.w, "python", self.directory))
            with self.assertRaisesRegex(RuntimeError, "offline"):
                d.install_engine(self.w, "python", self.directory)
        self.assertEqual(list(self.directory.iterdir()), [existing])

    def test_download_rejects_wrong_contents(self):
        import suns_install
        from io import BytesIO
        with patch.object(suns_install, "urlopen", return_value=BytesIO(b"bad download")):
            with self.assertRaisesRegex(ValueError, "Unexpected file"):
                suns_install.download(self.directory)
        self.assertFalse(any(self.directory.iterdir()))

    def test_model_choices_and_missing_files(self):
        from suns_detection import Setup
        s = Setup(self.w, self.record)
        self.assertEqual(s.model.currentData(), 3)
        self.assertAlmostEqual(s.pixel.value(), 1.047)
        self.assertEqual(s.hz.value(), 10)
        s.model.setCurrentIndex(s.model.findData(-1))
        self.assertFalse(s.model_pixel.isHidden())
        with self.assertRaisesRegex(ValueError, "weights"):
            validate(self.record, dict(self.options, cv=-1))
        s.close()

    def test_pause_status_and_dff(self):
        w = self.w
        w.resize(1000, 640)
        w.show()
        w.play.click()
        app.processEvents()
        self.assertEqual(w.play.text(), "Pause")
        self.assertGreater(w.play.width(), w.play.fontMetrics().horizontalAdvance("Pause")+22)
        self.assertFalse(w.status.wordWrap())
        self.assertGreaterEqual(w.plot.height(), 124)
        w.pause()
        raw = w.plot.values.copy()
        w.trace_mode.setCurrentIndex(1)
        np.testing.assert_allclose(w.plot.values, raw / np.percentile(raw, 20)-1, atol=1e-12)

    def test_live_rate_change_and_late_redraw(self):
        w = self.w
        w.play.click()
        for neuron, index, rate in [(2,0,5), (4,3,40), (1,2,20), (3,1,10)]:
            w.neuron.setValue(neuron)
            w.rate.setCurrentIndex(index)
            self.assertTrue(w.timer.isActive())
            self.assertEqual(w.timer.timerType(), Qt.PreciseTimer)
            self.assertEqual(w.timer.interval(), 1000 // rate)
            start = w.slider.value()
            with patch.object(w, "elapsed") as clock:
                clock.elapsed.return_value = 1000
                w.advance()
            self.assertEqual(w.slider.value(), start+rate)
        w.pause()
        w.neuron.setValue(5)
        self.assertFalse(w.timer.isActive())
        self.assertEqual(w.fps, 10)
        self.assertTrue(w.peak.isEnabled())

    def test_compare_and_edit(self):
        from suns_tools import scores, revise, Editor
        masks = self.w.masks.copy()
        self.assertEqual(scores(masks, masks[::-1]), (len(masks), 1, 1, 1))
        split = np.zeros_like(masks[0])
        split[tuple(np.argwhere(masks[0])[0])] = True
        changed = revise(masks, "Split", 0, region=split)
        self.assertEqual(len(changed), len(masks)+1)
        np.testing.assert_array_equal(revise(changed, "Merge", 0, len(masks)), masks)
        added = revise(masks, "Add", 0, region=split)
        np.testing.assert_array_equal(revise(added, "Delete", len(masks)), masks)
        e = Editor(self.w)
        e.edit("Delete")
        self.assertEqual(len(e.history[-1]), 13)
        e.edit("Undo")
        np.testing.assert_array_equal(e.history[-1], masks)
        e.close()

    def test_register_shift(self):
        from suns_tools import register, registration_image
        from scipy.ndimage import shift
        a = np.zeros((60, 80))
        a[15:24, 20:31] = 13.
        a[36:41, 32:39] = 8.
        restored, delta = register(registration_image(a), shift(a,(3,-2),order=0), 7)
        np.testing.assert_array_equal(delta, [-3,2])
        np.testing.assert_array_equal(restored, a)

    def test_overlay_and_reopen_edited_masks(self):
        from suns_tools import overlay_frame
        self.assertEqual(overlay_frame(self.w, 0, 2).shape, (176, 240, 3))
        path = self.directory / "Output_Masks_YST_excerpt.mat"
        savemat(path, dict(Masks=self.w.masks[1:], source_sha256=digest(self.record.path)))
        self.record.import_masks(path, "Edited")
        self.w.populate_layers("Edited")
        self.assertEqual(len(self.w.masks), 13)
        self.assertIsNone(self.w.active_frames)


@unittest.skipUnless(all((DATA / (name + ".h5")).exists() for name in CHECKS)
                     and (SUPPORT / "SUNS_paper_reproduction_main").is_dir(),
                     "local demo files not installed")
class DemoTests(unittest.TestCase):
    def test_switch_all_movies_and_layers(self):
        w = Viewer(DATA / "YST_part22.h5")
        self.addCleanup(w.close)
        self.assertEqual(w.movies.count(), 5)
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
        self.assertEqual(w.movies.count(), 5)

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

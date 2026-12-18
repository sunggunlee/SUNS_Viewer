"""Isolated CPU worker for the original SUNS package. Compatible with Python 3.7."""
import json
from pathlib import Path
import sys
import traceback


def progress(percent, message):
    print("SUNS_PROGRESS " + json.dumps([percent, message]), flush=True)


def model_files(root, cv=10, options=None):
    template = root / "demo/YST_spike_tempolate.h5"
    if cv == -1:
        return Path(options["weights"]), Path(options["params"]), template
    if cv == 3:
        folder = Path(__file__).resolve().parent / "suns_resources"
        return folder / "Model_CV3.h5", folder / "Optimization_Info_3.mat", template
    parent = root / ("training results" if cv == 10 else "demo/data/noSF")
    return (parent / "Weights" / ("Model_CV%d.h5" % cv),
            parent / "output_masks" / ("Optimization_Info_%d.mat" % cv),
            root / "demo/YST_spike_tempolate.h5")


def model_name(options):
    cv = options.get("cv", 10)
    return "CV%d" % cv if cv != -1 else "Custom"


def unmix(job):
    # Run TUnCaT in its own process with a bounded worker pool.
    import multiprocessing as mp
    from multiprocessing.pool import ThreadPool
    import numpy as np
    import h5py
    from tuncat.run_TUnCaT import run_TUnCaT
    from scipy.io import savemat
    mp.Pool = ThreadPool
    mp.cpu_count = lambda: 2
    source = Path(job["source"])
    output = Path(job["output"])
    progress(15, "Reading raw fluorescence and selected masks")
    masks = np.load(job["masks"], allow_pickle=False).astype(bool)
    if source.suffix.lower() in (".tiff", ".tif"):
        import tifffile
        video = tifffile.imread(str(source)).transpose(0, 2, 1).copy()
    else:
        with h5py.File(str(source), "r") as handle:
            video = handle["mov"][:]
    if video.shape[1:] != masks.shape[1:]:
        raise ValueError("Movie and mask shapes differ.")
    progress(35, "Unmixing overlapping fluorescence with TUnCaT")
    traces = run_TUnCaT(source.stem, video, masks, str(output), list_alpha=[1])[0]
    if traces.shape != (len(video), len(masks)) or not np.isfinite(traces).all():
        raise ValueError("TUnCaT returned invalid traces.")
    savemat(str(output / "viewer_traces.mat"), {"Masks": masks, "traces_nmfdemix": traces,
            "source_sha256": job["digest"], "layer": job["layer"]}, do_compression=True)
    progress(100, "Finished")


def run(job):
    # The GUI and this interpreter can have completely different Qt, TF and NumPy versions.
    root = Path(job["root"])
    source = Path(job["source"])
    output = Path(job["output"])
    cv = job.get("cv", 10)
    weights, params, template = model_files(root, cv, job)
    label = model_name(job)
    progress(2, "Loading SUNS and the %s model" % label)
    sys.path.insert(0, str(root))
    # Installed viewers keep Python 3.11 binary modules next to this script.
    # Keep the SUNS interpreter's own stdlib and site-packages ahead of that directory.
    sys.path.append(str(Path(__file__).resolve().parent))
    import numpy as np
    import h5py
    import tensorflow as tf
    from scipy.io import loadmat, savemat
    from suns_recording import TiffMovie, movie, digest
    from suns.PreProcessing.preprocessing_functions import preprocess_complete
    from suns.Network.shallow_unet import get_shallow_unet
    from suns.PostProcessing.complete_post import complete_segment
    from suns.PostProcessing.par3 import fastthreshold

    if tf.__version__.startswith("1."):
        config = tf.ConfigProto(intra_op_parallelism_threads=4, inter_op_parallelism_threads=1)
        tf.keras.backend.set_session(tf.Session(config=config))
    model = get_shallow_unet()
    model.load_weights(str(weights))
    settings = loadmat(str(params), variable_names=["Params"], simplify_cells=True)["Params"]
    # The bundled CV10 parameters describe 0.785 µm pixels. Adjust area and distance units.
    reference = job["model_pixel"] if cv == -1 else (0.785 if cv == 10 else 1.047)
    mag = reference / job["pixel"]
    for key in ("minArea", "avgArea"):
        settings[key] = max(1, round(settings[key] * mag**2))
    for key in ("thresh_COM0", "thresh_COM"):
        settings[key] *= mag

    with h5py.File(str(template), "r") as f:
        kernel = f["filter_tempolate"][:].ravel().astype("float32")
    kernel = kernel[kernel > np.exp(-1)]
    # Resample the 10 Hz example template to the acquisition rate, never the playback speed.
    if job["hz"] != 10:
        length = max(2, round(len(kernel) * job["hz"] / 10))
        kernel = np.interp(np.linspace(0, len(kernel)-1, length), np.arange(len(kernel)), kernel)
    kernel = kernel.astype("float32")
    kernel /= kernel.sum()
    window = len(kernel)
    metadata = {"model": label, "weights": weights.name, "parameters": params.name,
                "model_pixel_size_um": reference, "weights_sha256": digest(weights),
                "parameters_sha256": digest(params), "template_sha256": digest(template),
                "pixel_size_um": job["pixel"], "frame_rate_hz": job["hz"],
                "window_frames": window, "postprocessing": settings.copy(),
                "spatial_filter": False, "median_subtraction": False,
                "tensorflow": tf.__version__, "movie": source.name}
    progress(10, "Reading the raw movie")
    if source.suffix.lower() in (".tiff", ".tif"):
        import tifffile
        handle = tifffile.TiffFile(str(source))
        raw = TiffMovie(handle)
    else:
        handle = h5py.File(str(source), "r")
        raw = movie(handle)
        if raw.name != "/mov":
            raise ValueError("Select raw mov data. This movie is already filtered.")
    with handle:
        count, w, h = raw.shape
        if list(raw.shape) != job["shape"]:
            raise ValueError("The movie dimensions changed. Reopen the source.")
        total = count - window + 1
        if total < settings["cons"]:
            raise ValueError("Too few frames for this frame rate and temporal filter.")
        x, y = ((d + 7) // 8 * 8 for d in (w, h))
        # Extra stride avoids the multiple-of-256 issue in SUNS on some Windows CPUs.
        stride = (x + int(x % 256 == 0), y + int(y % 256 == 0))
        frames = np.zeros((count,) + stride, dtype="float32")
        for i in range(count):
            frames[i, :w, :h] = raw[i]
            if not np.isfinite(frames[i]).all():
                raise ValueError("Raw movie contains missing or infinite pixel values.")
    metadata["source_sha256"] = digest(source)
    metadata["shape"] = [count, w, h]
    progress(20, "Applying the temporal filter and normalizing pixel noise")
    filtered, _ = preprocess_complete(
        frames, (x, y), stride, network_input=np.zeros((total,) + stride, dtype="float32"),
        med_frame2=np.zeros(stride + (2,), dtype="float32"), Poisson_filt=kernel,
        median_decimate=max(1, count // 1000), useSF=False, useTF=True, useSNR=True,
        med_subtract=False, prealloc=False, display=False)
    del frames
    filtered = filtered[:, :x, :y]
    with h5py.File(job["preview"], "x") as f:
        f.create_dataset("network_input", shape=(total, w, h), dtype="float32")
        binary = np.zeros((total, w, h), dtype="uint8")
        threshold = (settings["thresh_pmap"] + 1) / 256
        batch = min(32, max(1, 512000 // (x * y)))
        last = -1
        for start in range(0, total, batch):
            end = min(start + batch, total)
            block = filtered[start:end]
            if not np.isfinite(block).all():
                raise ValueError("The filter produced non-finite values. Check the movie.")
            f["network_input"][start:end] = block[:, :w, :h]
            probability = model.predict_on_batch(block[..., None])
            fastthreshold(np.asarray(probability)[:, :w, :h, 0], binary[start:end], threshold)
            pct = 32 + 48 * end // total
            if pct != last:
                progress(pct, "Detecting active pixels with %s" % label)
                last = pct
    del filtered, block
    progress(84, "Merging regions across frames")
    settings["thresh_pmap"] = None
    try:
        sparse, times = complete_segment(binary, settings, useMP=False, useWT=False)
        masks = sparse.toarray().reshape(-1, w, h).astype(bool)
    except UnboundLocalError as exc:
        # The upstream no-candidate branch leaves times_cons unset.
        if "times_cons" not in str(exc):
            raise
        masks, times = np.zeros((0, w, h), dtype=bool), []
    progress(96, "Saving masks and activity times")
    cells = np.empty((1, len(times)), dtype=object)
    for i, indices in enumerate(times):
        cells[0, i] = np.asarray(indices, dtype="int32").ravel()
    metadata["cells"] = len(masks)
    destination = output / ("Output_Masks_" + source.stem + ".mat")
    with destination.open("xb") as stream:
        savemat(stream, {"Masks": masks, "times_active": cells,
                         "window_frames": window, "source_sha256": metadata["source_sha256"]},
                do_compression=True)
    with (output / "run.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    progress(100, "Finished")


if __name__ == "__main__":
    try:
        with open(sys.argv[1], encoding="utf-8") as stream:
            job = json.load(stream)
        if job.get("action") == "unmix":
            unmix(job)
        else:
            run(job)
    except Exception as exc:
        traceback.print_exc()
        print("SUNS_ERROR " + str(exc), flush=True)
        sys.exit(1)

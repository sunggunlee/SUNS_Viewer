"""Prepare and check a private CPU installation of Bao et al.'s SUNS."""
from hashlib import sha256
from pathlib import Path
import sys
from urllib.parse import quote
from urllib.request import urlopen

REVISION = "cf921bf0ccfab19c54bfa5b9a424287c32ed2f25"
SOURCE = ("https://raw.githubusercontent.com/YijunBao/"
          f"Shallow-UNet-Neuron-Segmentation_SUNS/{REVISION}/")
# Only inference, the temporal template, CV10 and the upstream license.
FILES = {
    "LICENSE": "8177f97513213526df2cf6184d8ff986c675afb514d4e68a404010521b880643",
    "demo/YST_spike_tempolate.h5": "a799251ad4f86cc6463fcf80e3754f6735d7b6d093b2fee73df800f6b65a471a",
    "suns/Network/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "suns/Network/shallow_unet.py": "31c9b1da0ea50057077338d56898502404429fb05aea583a6a01e1ee0013374f",
    "suns/PostProcessing/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "suns/PostProcessing/combine.py": "2d731c3777f34ed41e080c0bd534ec47582c74946dd103b17d23185db5c4454b",
    "suns/PostProcessing/complete_post.py": "4b0071c48a531060ca0029b8a5a2ef1483fd30077f7633f56c705acd75b3090a",
    "suns/PostProcessing/evaluate.py": "e5575b27626ed1eee9da576279ea4fb96ac7b8c37d83ec8f49f24092387bce7c",
    "suns/PostProcessing/par3.py": "b584076058ea981fd523654bb9c042ba0f927d8a764ec12f9cb5a02820d835e3",
    "suns/PostProcessing/refine_cons.py": "6d46e0ecb1d6db148fa5037ffda06104f84090543dd5d875bbaa731f65c186de",
    "suns/PostProcessing/seperate_neurons.py": "1e216ab5672d8e9e2538935a7842144a5bab6170a59174566b7de97663373868",
    "suns/PreProcessing/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "suns/PreProcessing/par1.py": "7be682433785f146d24389faefdc8656b89593d687c33bf66f76710dc3e5d145",
    "suns/PreProcessing/preprocessing_functions.py": "8f3ab33ffee69174486e457bf00bd008990e791dc3152d7e877fa1e78ef5f8a9",
    "suns/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "training results/Weights/Model_CV10.h5": "f103734d3c3641d2b67960b2837c552566b450e94ed902ae52ebaf2e812ea63a",
    "training results/output_masks/Optimization_Info_10.mat": "6ed98a7ae24c5dc6fd918ebc645f0e213182e99e6f59f75f3a59cf77f5719b8b"
}

PACKAGES = (
    "tensorflow-cpu==2.15.1", "numpy==1.26.4", "scipy==1.11.4", "h5py==3.10.0",
    "numba==0.59.1", "pyfftw==0.13.1", "py-cpuinfo==9.0.0",
    "opencv-python-headless==4.10.0.84", "scikit-image==0.22.0",
    "scikit-learn==1.5.2", "tifffile==2024.9.20",
)


def create(folder):
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        raise RuntimeError("Select a 64-bit Python 3.11 executable.")
    import venv
    venv.create(folder, with_pip=True)


def download(root):
    for i, (name, expected) in enumerate(FILES.items()):
        print(f"Getting SUNS files ({i + 1} of {len(FILES)})", flush=True)
        with urlopen(SOURCE + quote(name), timeout=60) as response:
            data = response.read(8 * 1024 * 1024)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected file contents for {name}. Please retry setup.")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)


def check(root):
    sys.path.insert(0, str(root))
    sys.path.append(str(Path(__file__).resolve().parent))
    import numpy as np
    from scipy.io import loadmat
    from suns.PreProcessing.preprocessing_functions import preprocess_complete
    from suns.PostProcessing.complete_post import complete_segment
    from suns.Network.shallow_unet import get_shallow_unet
    from suns_worker import model_files

    model = get_shallow_unet()
    for cv in (3, 10):
        weights, params, _ = model_files(root, cv)
        model.load_weights(str(weights))
        loadmat(str(params), simplify_cells=True)["Params"]
        output = model.predict_on_batch(np.zeros((1, 16, 16, 1), dtype="float32"))
        if output.shape != (1, 16, 16, 1) or not np.isfinite(output).all():
            raise RuntimeError(f"CV{cv} did not return a valid prediction.")


if __name__ == "__main__":
    action, path = sys.argv[1:]
    {"create": create, "download": download, "check": check}[action](Path(path))

# SUNS Viewer

An application for playing calcium imaging movies, viewing saved neuron masks and plotting fluorescence using the [Shallow-UNet Neuron Segmentation Algorithm (SUNS)](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS). Use SUNS separately to preprocess movies and detect neurons.

## Install and run

From this repository in a Python 3.11 environment, run

```sh
python -m pip install .
suns-viewer
```

1. **Open movie** accepts a multipage grayscale TIFF or a SUNS HDF5 file with a `mov` or `network_input` dataset shaped `(frames, x, y)`.
2. **Load masks** optionally opens a matching SUNS `Output_Masks_<movie stem>.mat` with `Masks` shaped `(cells, x, y)`. Click a cell to plot its mean signal.
3. Press **Space** to play or pause. Use the arrow keys to step through frames.

This repository builds an installable Python package. Recordings, trained weights and a desktop installer are separate.

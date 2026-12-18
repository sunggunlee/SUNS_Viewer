# SUNS Viewer

A desktop app for playing calcium imaging movies, inspecting neuron masks and exporting fluorescence traces with [SUNS](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS).

https://github.com/user-attachments/assets/64e9e3b2-7879-4b1b-bb2c-862fb89b7652

## Install and run

From the repository folder, use a Python 3.11 environment. To create one with Conda and launch the viewer, run

```sh
conda create -n suns-viewer python=3.11 pip -y
conda activate suns-viewer
python -m pip install .
suns-viewer
```

The viewer opens a [16-second YST clip](suns_resources/NOTICE.md) with saved predictions. Press **Space** to play, click a neuron to see its trace and click the trace to seek.

- **Open movie** adds a grayscale TIFF stack or SUNS HDF5 (`/mov`, frames × x × y) to the session.
- **Load masks** attaches `Output_Masks_<movie>.mat` to the current movie. Switch overlays under **Masks**.
- **Detect neurons** runs new predictions using a [separate SUNS environment](DETECTION.md). Playback and saved masks work with the viewer alone.

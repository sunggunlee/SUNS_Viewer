# SUNS Viewer

Play calcium imaging movies, inspect neuron masks and export fluorescence traces. Use [SUNS](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS) to detect neurons locally.

![Playing a calcium imaging movie, selecting neurons and inspecting fluorescence traces in SUNS Viewer](https://github.com/user-attachments/assets/b68d0ca1-5b77-4e71-8404-0741c9c03c1c)

## Install and run

With Git and Conda installed, open a terminal and run these commands. If you use **Code → Download ZIP**, extract it, open a terminal in the folder containing `pyproject.toml` and skip the first two lines.

```sh
git clone https://github.com/sunggunlee/SUNS_Viewer.git
cd SUNS_Viewer
conda create -n suns-viewer python=3.11 pip -y
conda activate suns-viewer
python -m pip install .
suns-viewer
```

The viewer opens a [16-second demo calcium imaging movie](GUIDE.md#demo-source) with **saved neuron predictions** already overlaid. Press **Space** to play, click a neuron to see its trace and click the trace to jump to a frame. To launch again, run `conda activate suns-viewer` and `suns-viewer`.

## Use your own movie

Choose **Open movie** for a grayscale TIFF stack or SUNS HDF5 file. Use **Load masks** for saved results. To make new predictions, choose **Detect neurons → Install SUNS** once. Pretrained models are available.

[User guide](GUIDE.md) · [Detect neurons in a new movie](GUIDE.md#detect-neurons-in-a-new-movie)

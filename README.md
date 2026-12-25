# SUNS Viewer

Play calcium imaging movies, inspect neuron masks and export fluorescence traces. Use [SUNS](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS) to detect neurons locally.

![Playing a calcium imaging movie, selecting neurons and inspecting fluorescence traces in SUNS Viewer](https://github.com/user-attachments/assets/b68d0ca1-5b77-4e71-8404-0741c9c03c1c)

## Install and run

**[Download SUNS Viewer for Windows x64](https://github.com/sunggunlee/SUNS_Viewer/releases/download/v0.4.1/SUNS-Viewer-0.4.1-Setup.exe)** · [Release notes and checksum](https://github.com/sunggunlee/SUNS_Viewer/releases/tag/v0.4.1)

Run the installer, then open **SUNS Viewer** from the Start menu. The viewer works without Python or Conda. The installer is unsigned.

<details>
<summary>Install from source with Python 3.11</summary>

Use Git to clone the repository, or choose **Code → Download ZIP**, extract it and open a terminal in the folder containing `pyproject.toml`.

```sh
git clone https://github.com/sunggunlee/SUNS_Viewer.git
cd SUNS_Viewer
```

Activate a Python 3.11 environment. If you use Conda, create one with

```sh
conda create -n suns-viewer python=3.11 pip -y
conda activate suns-viewer
```

Install and launch the viewer from the repository folder.

```sh
python -m pip install .
suns-viewer
```

To launch again, activate the same environment and run `suns-viewer`.

</details>

## Try the demo

The viewer opens a [16-second calcium imaging movie](GUIDE.md#demo-source) with **saved neuron predictions** already overlaid. Press **Space** to play, click a neuron to see its trace and click the trace to jump to a frame.

## Use your own movie

Choose **Open movie** for a grayscale TIFF stack or SUNS HDF5 file. Use **Load masks** for saved results.

For [new predictions](GUIDE.md#detect-neurons-in-a-new-movie), choose **Detect neurons → Install SUNS** once. This optional step requires **64-bit Python 3.11**, internet access and 4 GB of free space. Conda is optional. You can also select an existing SUNS environment.

[User guide](GUIDE.md)

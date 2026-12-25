# SUNS Viewer guide

## Explore the demo

After [installation](README.md#install-and-run), open **SUNS Viewer** from the Windows Start menu or run `suns-viewer` in your Python environment. The demo opens with the results of a previous detection run. You can explore it immediately.

1. Press **Space** to play or pause. The left panel shows the original recording. The right shows the filtered signal SUNS used to find neurons. Use **←** and **→** to step through frames.
2. Click a teal outline to select a neuron. Its outline turns yellow. Pink marks activity detected by SUNS. Each outline surrounds a **mask**, the pixels assigned to a neuron.
3. The graph follows the selected neuron over time. Click it to jump to a frame. **Save trace** exports the displayed values as a CSV.

Your trace selection affects the graph and CSV. It has no effect on neuron detection.

- **Mean** shows the average brightness inside the mask in each frame.
- **ΔF/F** shows the change from the cell’s baseline. A value of 0.25 means 25% brighter. The viewer estimates the cell’s resting brightness using the 20th percentile of its mean trace. About 20% of frames fall below this fixed baseline.

Under **Masks**, **SUNS CV3 prediction** shows 14 candidate neurons found in this clip. CV3 is the name of the pretrained model used for the demo. **Manual reference** shows 79 cells marked by people across the full five-minute recording. The two counts cover different time spans, so comparing them won't tell you how accurate the model is.

## Open your own movie

Choose **Open movie** and select a grayscale TIFF stack (one frame per page) or an HDF5 file with a `/mov` dataset in **frames × x × y** order. Use one channel and one imaging plane. An HDF5 file containing only `/network_input` supports playback only.

- **Already have masks?** Select the movie, click **Load masks** and choose its `Output_Masks_<movie>.mat` file. Switch overlays under **Masks**. Check that the outlines line up with the cells.
- **Need masks?** Follow the steps below. The viewer adds the results automatically.

Each movie you open appears in the dropdown alongside the demo. Switching movies brings back the masks for that movie. After restarting the viewer, reopen your movie and load its saved masks.

## Detect neurons in a new movie

To create new masks, the viewer runs **SUNS** with a pretrained model. You can explore the demo and load saved masks without SUNS.

**Check for motion before detection.** Press **Space** to play your movie. If cells brighten and fade but stay in place, skip motion correction. If the whole image shifts, choose **Tools → Motion correction**. Check that cells stay in place in the corrected copy.

### Set up SUNS once

Click **Detect neurons**. If SUNS is already set up, go straight to model selection.

- **Need SUNS?** Click **Install SUNS**. You’ll need [64-bit Python 3.11](https://www.python.org/downloads/release/python-3119/), internet access and 4 GB free. The viewer sets up a separate Python environment, downloads SUNS and CV10, then fills in both paths. CV3 comes with the viewer. Both models need SUNS to run.
- **Already installed [SUNS](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS) separately?** Under **SUNS repository**, select the folder containing `suns/`. Under **SUNS Python executable**, select the Python interpreter from that environment.

### Run detection on each movie

1. In **Detect neurons**, choose a model. Start with [**CV10**](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS#no-training-data) for a new recording. **CV3** produced the demo masks and can also run on your movie. No training is required.
2. Confirm **Acquisition rate** (frames per second) and **Pixel size** (µm per pixel) against your microscope settings. Playback speed is independent.
3. Choose a folder under **Save results in** and click **Run SUNS**. SUNS filters the movie, normalizes pixel noise and uses the model to find active pixels. It combines detections across frames into neuron masks.
4. Review the outlines that appear on the movie. Check for missed cells and merged neighbors. **Show results** opens the folder with masks and activity times (`.mat`) and run settings (`run.json`).

**Have another SUNS model?** Choose **Custom SUNS weights and parameters** and supply compatible weights (`.h5`), matching parameters (`.mat`) and the training pixel size. To train a new model, use [Bao’s training scripts](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS#demo) outside the viewer.

## Tools

| Tool | When to use it |
| --- | --- |
| Motion correction | Shift each frame horizontally and vertically to align it with the first frame. Saves and opens a new HDF5 movie. |
| Edit masks | Add, split, merge or delete regions. Save your edits as a new MAT file. |
| Compare masks | Compare two sets of outlines from the same field and time span. |
| Process a batch | Run several movies with the same model, frame rate and pixel size. |
| Unmix traces with TUnCaT | Separate overlapping signals. Requires TUnCaT in the selected SUNS environment. |
| Export overlay video | Save an MP4 with the current outlines and contrast. |

## Demo source

The [Yuste lab recording](https://doi.org/10.5281/zenodo.1659149) comes from Giovannucci et al., *CaImAn* ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), via [Bao et al.'s SUNS dataset and manual annotations](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS/tree/cf921bf0ccfab19c54bfa5b9a424287c32ed2f25/demo/data). The demo preserves the original pixels from frames 2,071–2,230 of the YST_part22 crop (10 Hz, 1.047 µm/pixel) and adds metadata. The filtered frames, masks and activity were computed on this excerpt with the July 2023 CV3 weights and matching parameters.

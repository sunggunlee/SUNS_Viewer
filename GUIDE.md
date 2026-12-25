# SUNS Viewer guide

## Explore the demo

After [installation](README.md#install-and-run), open **SUNS Viewer** from the Windows Start menu or run `suns-viewer` in your Python environment. The demo opens with the results of a previous detection run. You can explore it immediately.

1. Press **Space** to play or pause. The left panel shows the original recording. The right shows the filtered signal SUNS used to find neurons. Use **←** and **→** to step through frames.
2. Click a teal outline to select a neuron. Its outline turns yellow. Pink marks activity detected by SUNS. Each outline surrounds a **mask**, the pixels assigned to a neuron.
3. The graph below shows how the selected neuron's fluorescence changes over time. Click the graph to jump to that frame. **Save trace** exports a CSV. Choose **Mean** for average pixel intensity or **ΔF/F** for change relative to a baseline (the 20th percentile of the trace).

Under **Masks**, **SUNS CV3 prediction** shows 14 candidate neurons found in this clip. CV3 is the name of the pretrained model used for the demo. **Manual reference** shows 79 cells marked by people across the full five-minute recording. The two counts cover different time spans, so comparing them won't tell you how accurate the model is.

## Open your own movie

Choose **Open movie** and select a grayscale TIFF stack (one frame per page) or an HDF5 file with a `/mov` dataset in **frames × x × y** order. Use one channel and one imaging plane. An HDF5 file containing only `/network_input` supports playback only.

- **Already have masks?** Select the movie, click **Load masks** and choose its `Output_Masks_<movie>.mat` file. Switch overlays under **Masks**. Check that the outlines line up with the cells.
- **Need masks?** Follow the steps below. The viewer adds the results automatically.

The viewer includes one demo. The movie dropdown also lists full YST recordings found locally and movies you open. It keeps each movie and its masks together for this session. After restarting, reopen the movie and load its saved masks.

## Detect neurons in a new movie

1. **Check for motion.** If the field shifts, try **Tools → Motion correction** and inspect the corrected movie before continuing.
2. **Set up SUNS once.** Click **Detect neurons → Install SUNS**. With [64-bit Python 3.11](https://www.python.org/downloads/release/python-3119/), internet access and 4 GB free, the viewer downloads the detection code and model, creates a separate environment and fills in both paths. If you already use [Bao's SUNS](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS), you can instead select the folder containing `suns/` and that environment's Python executable.
3. **Choose a model.** Start with [**CV10**](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS#no-training-data) for a new recording. **CV3** comes with the viewer and can also run on your movie. Both are pretrained. You can reuse them across movies without training. For your own model, choose **Custom** and supply matching weights, parameters and training pixel size.
4. **Confirm the recording settings.** Enter your microscope's acquisition rate (frames per second) and pixel size (µm per pixel). Check any suggested values. SUNS uses them to adjust the temporal filter and expected cell size. Changing playback speed only affects viewing.
5. **Choose a results folder** under **Save results in** and click **Run SUNS**. SUNS filters the signal, normalizes pixel noise, predicts active pixels and combines regions across frames into masks.
6. **Review the outlines.** Check for missed cells, merged neighbors and motion artifacts before using the results. **Show results** opens the folder with the masks and activity times (`.mat`) and run settings (`run.json`). The filtered preview is temporary.

## Tools

| Tool | When to use it |
| --- | --- |
| Motion correction | Align simple shifts to the first frame and save a new HDF5 movie. |
| Edit masks | Add, split, merge or delete regions. Save your edits as a new MAT file. |
| Compare masks | Compare two sets of outlines from the same field and time span. |
| Process a batch | Run several movies with the same model, frame rate and pixel size. |
| Unmix traces with TUnCaT | Separate overlapping signals. Requires TUnCaT in the selected SUNS environment. |
| Export overlay video | Save an MP4 with the current outlines and contrast. |

## Demo source

The [Yuste lab recording](https://doi.org/10.5281/zenodo.1659149) comes from Giovannucci et al., *CaImAn* ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), via [Bao et al.'s SUNS dataset and manual annotations](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS/tree/cf921bf0ccfab19c54bfa5b9a424287c32ed2f25/demo/data). The demo preserves the original pixels from frames 2,071–2,230 of the YST_part22 crop (10 Hz, 1.047 µm/pixel) and adds metadata. The filtered frames, masks and activity were computed on this excerpt with the July 2023 CV3 weights and matching parameters.

# YST example

The excerpt contains frames 2,071 through 2,230 (one-based) of YST_part22, a spatial subset of the Yuste lab visual-cortex movie. It retains the original pixel values and the full crop’s 79 manual consensus annotations, which cover the entire 3,000-frame recording.

Source data by Giovannucci et al., [CaImAn, an open source tool for scalable calcium imaging data analysis](https://doi.org/10.5281/zenodo.1659149), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The crop and annotations come via [Bao et al., Shallow UNet Neuron Segmentation](https://github.com/YijunBao/Shallow-UNet-Neuron-Segmentation_SUNS/tree/cf921bf0ccfab19c54bfa5b9a424287c32ed2f25/demo/data). The excerpt was shortened in time and repackaged with source metadata.

The predictions, activity indices and filtered frames were computed specifically on this excerpt using the local July 2023 CV3 weights and their paired postprocessing parameters. The MAT file contains only the Params structure. The archived optimization scores include YST parts 11, 12 and 21 and omit part 22. The original training run was not independently reproduced. Use this model for the YST example and validate separately for other data.

The model settings assume 1.047 micrometres per pixel. The clip was acquired at 10 Hz. The 14 predictions and 79 full-recording annotations have different time spans. They are unsuitable for estimating recall on the clip.

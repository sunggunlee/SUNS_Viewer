"""Real YST demonstration and file identities for optional full recordings."""
from pathlib import Path

RESOURCES = Path(__file__).resolve().parent
# Resolve optional sibling installations from the checkout, even with a src layout.
_MODULES = RESOURCES.parent
SUPPORT_PARENT = _MODULES.parent.parent if _MODULES.name == "src" else _MODULES.parent
EXAMPLE = RESOURCES / "YST_excerpt.h5"
EXAMPLE_HASH = "1cee45d84d33ba354d2853064b575b552222a95890d9eba39fb3cb8770613786"
PREDICTIONS_HASH = "6798f32ca9d1fa28232ab094fb32a6083daba54ecf2bac346a45c730f39f5071"

CHECKS = {
  "YST_part11": {
    "data/YST_part11.h5": "21ea8bfbfe657d41c0071b453db1f45c81185313f6c1e4c32f2d95e4e8513716",
    "data/noSF/network_input/YST_part11.h5": "d6e74d6e3bf149353ba5e2715d189a256b3ce1de142b001ad2916a590577c8b8",
    "data/noSF/output_masks/Output_Masks_YST_part11.mat": "28fd5532b857bbac69db50578c4493b57516382dd2fdf51b831ac41b0377e1cc",
    "support/SUNS_paper_reproduction_main/demo/data/GT Masks/FinalMasks_YST_part11.mat": "643fa84e34f586fcbfc1b96980b8518a4b8648a744019c9bc0cb4fa4c8aa3e40"
  },
  "YST_part12": {
    "data/YST_part12.h5": "e177c6a8342cabace5b3d2351e622a1ded26cc3925fb4eef2b2895ab2901d851",
    "data/noSF/network_input/YST_part12.h5": "170ab9c51569605e78e6c75957098e1b4c71deaaf9de80508f1d990cedec8308",
    "data/noSF/output_masks/Output_Masks_YST_part12.mat": "aaac011a4d526eb1b7d0701b7596443d816e357ca58a2c0658430056fb753431",
    "support/SUNS_paper_reproduction_main/demo/data/GT Masks/FinalMasks_YST_part12.mat": "90081da0781990102c3dbf1ae8edd927547d6643c01b96beb2ec6e672bb85bfb"
  },
  "YST_part21": {
    "data/noSF/output_masks online/Output_Masks_YST_part21.mat": "a1521a5ad38c19367873759fd129bab9f8534d5b08ad4717435ff5b06109144b",
    "data/YST_part21.h5": "b28c509a12a16df53f22e1b04131aef55e0a527991e5f3c389959562a7e30488",
    "data/noSF/network_input/YST_part21.h5": "e3fc2b5406f0675490e89c433c6f8be114e1d90c1b93b5acb9c92453e7824cb3",
    "support/SUNS_paper_reproduction_main/demo/data/GT Masks/FinalMasks_YST_part21.mat": "1bd403578df7049a2d6079edef3db7f464d920703ae2b9ca919ffacc505085a4"
  },
  "YST_part22": {
    "data/YST_part22.h5": "d72815fb8b4cd4611a23e291d40a3403f53143fcaa81ade43910c8ba238bdf5f",
    "data/noSF/network_input/YST_part22.h5": "6f161e48f944a9013ba76b4cddd2c6dc40b4a07abd454f0a03fabe7d923cd438",
    "data/noSF/output_masks/Output_Masks_YST_part22.mat": "b668018aa81735ad15946516376110d6a378b15b49eb330354a0b37099ef87d9",
    "support/SUNS_paper_reproduction_main/demo/data/GT Masks/FinalMasks_YST_part22.mat": "07d9cb03da6f1e273801e7c50f98577b271f9a701e09a4df6e5173dd6534a8ce",
    "support/TUnCaT/data/unmixed_traces/alpha= 1.000/YST_part22.mat": "195ec5328bf638e3fa6a59177b71a0ba0dd7a791e87b89c8656643b3f2c1d63b"
  }
}

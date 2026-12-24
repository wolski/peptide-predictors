# Model pack and verification

[The manifest](../src/peptide_predictors/weights.json) pins the exact accepted files. The 134 MiB model pack is separate from the wheel. Copy it from a verified installation when transferring the package offline. Only the files for the selected model are required.

| Model | Relative path | Source and local changes |
|---|---|---|
| Chronologer | `Chronologer.pt` | [Chronologer RT](https://doi.org/10.5281/zenodo.13742304), original TorchScript |
| Altimeter | `Altimeter.pt` | [Altimeter 2024 core](https://doi.org/10.5281/zenodo.14894501), original TorchScript |
| UniSpec | `unispec_cpu.pt` | [UniSpec23 for Koina](https://doi.org/10.5281/zenodo.10391561), CPU export of the traced model with the CUDA mask allocation redirected to CPU |
| Prosit HCD | `hcd_cpu.pb` | [Prosit 2020 HCD](https://doi.org/10.5281/zenodo.7681452), frozen graph with four cuDNN GRU calls evaluated using CPU operations and the original parameters |
| Prosit timsTOF | `prosit_tof/` | [Prosit 2023 TOF](https://doi.org/10.5281/zenodo.8211811), original TensorFlow SavedModel directory and variables |

Choose the `torch` extra for the first three models and `prosit` for the TensorFlow graphs. The CPU exports have different checksums from the original GPU artifacts. Check the terms and credits for each linked model before distributing weights. No model weights are included in the source repository.

## Test evidence

All 26 tests passed on an Apple M4 Pro with native arm64 Python 3.11.14, NumPy 2.4.6, PyArrow 26.0.1, Pyteomics 4.7.5, PyTorch 2.14.0 and TensorFlow 2.20.0. The wheel was installed into a fresh virtual environment using the local uv cache. The macOS sandbox denied networking during installation and testing. A loopback connection returned EPERM. Tests ran outside the source tree with a fresh home directory and an explicit local model pack. Four warnings concerned PyTorch's deprecated TorchScript loader. Installation with an empty dependency cache, Linux and Windows remain untested.

[Reference arrays](../tests/reference.npz) come from the [Koina Python tests](https://github.com/wilhelm-lab/koina/tree/d17616997e45f6684a41a898c598e85d06130397/clients/python/test). The timsTOF peptide strings were converted to a Unicode array for loading with pickle disabled. The [local encoders, ion dictionaries and filters](../src/peptide_predictors/_koina/) adapt the [same revision](https://github.com/wilhelm-lab/koina/tree/d17616997e45f6684a41a898c598e85d06130397/models) under the [Apache 2.0 license](../src/peptide_predictors/_koina/LICENSE). Changes remove Triton calls, use package-relative resources and calculate immonium masses independently.

The [model tests](../tests/test_models.py) exercise six RT predictions, four Altimeter precursors, 50 UniSpec spectra, three HCD spectra and 1,000 timsTOF spectra. Two further HCD examples contain free C and are excluded by the input contract. The [spline basis reference](../tests/pioneer_basis.csv) uses the four unit coefficient vectors with the published knots and NCE values 10, 17, 23, 27, 35, 45 and 51. It was calculated in Julia with [Pioneer's interpolation routines](https://github.com/wolski/Pioneer.jl/blob/cd89324bd14d385fbc7279dab8d732f6ade8c8a8/src/utils/Splines/libraryBSpline.jl). Columns are NCE followed by four basis weights.

## Immonium mass discrepancy

In the pinned [Koina Altimeter filter](https://github.com/wilhelm-lab/koina/blob/d17616997e45f6684a41a898c598e85d06130397/models/Altimeter/Altimeter_2024_filter_splines_index/1/model.py), adding and subtracting neutral groups modifies the shared base composition in place. The next annotation can inherit the previous change. For example, `IT+CO` follows `IT+CO+NH3`. The fixture reports 147.076416 for `IT+CO`. Starting from C₃H₇NO and adding only CO and a proton gives 102.054955.

The [independent scalar calculation](../tests/ion_masses.py) reproduces the published values when it accumulates deltas in dictionary order. Starting each calculation from the base formula explains [all 51 changed positions](altimeter-mz.csv) across 25 annotations. The CSV uses one-based precursor rows and ranks and zero-based dictionary indices. The other 406 masses match exactly. All 457 fragment indices match, and the coefficients match within the tested tolerance. Both Altimeter APIs use the independent masses and record this in their schema metadata.

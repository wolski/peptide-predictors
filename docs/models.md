# Model pack and verification

[The manifest](../src/peptide_predictors/weights.json) pins the exact accepted files. The 1.48 GB model pack is separate from the wheel. Copy it from a verified installation when transferring the package offline. Only the files for the selected model are required.

| Model | Relative path | Source and local changes |
|---|---|---|
| Chronologer | `Chronologer.pt` | [Chronologer RT](https://doi.org/10.5281/zenodo.13742304), original TorchScript |
| Altimeter | `Altimeter.pt` | [Altimeter 2024 core](https://doi.org/10.5281/zenodo.14894501), original TorchScript |
| UniSpec | `unispec_cpu.pt` | [UniSpec23 for Koina](https://doi.org/10.5281/zenodo.10391561), CPU export of the traced model with the CUDA mask allocation redirected to CPU |
| Prosit HCD | `hcd_cpu.pb` | [Prosit 2020 HCD](https://doi.org/10.5281/zenodo.7681452), frozen graph with four cuDNN GRU calls evaluated using CPU operations and the original parameters |
| Prosit timsTOF | `prosit_tof/` | [Prosit 2023 TOF](https://doi.org/10.5281/zenodo.8211811), original TensorFlow SavedModel directory and variables |

Choose the `torch` extra for the first three models and `prosit` for the TensorFlow graphs. The CPU exports have different checksums from the original GPU artifacts. Check the terms and credits for each linked model before distributing weights. No model weights are included in the source repository.

## Extended model pack

The [registry](../src/peptide_predictors/weights.json) has 22 identifiers for 19 distinct weight sets. This is 13 choices for MS2, nine for retention, two for mobility and one for splines. Several models handle more than one task. The external pack has 38 files totalling 1,475,314,022 bytes. DeepLC and IM2Deep each supply a further file through the installed package. Only the registered file hashes are accepted.

| Model or pair | Source | Offline evidence |
|---|---|---|
| DeepLC 4.5.1 | [Release](https://pypi.org/project/deeplc/4.5.1/) | FlexCNN default RT and multi-head calibration compared to native calls. Uses 64 public example references for calibration |
| IM2Deep 2.0.2 | [Release](https://pypi.org/project/im2deep/2.0.2/) | Single-conformer TIMS CCS compared to native predictions. Checked the 1/K₀ round trip with nitrogen, precursor m/z and charge |
| Prosit 2024 PTM | [MS2](https://zenodo.org/records/14060540) and [iRT](https://zenodo.org/records/14060493) | Two public peptides. Spectra match the published intensity tolerance and float32 m/z and annotation arrays. iRT exceeds tolerance |
| Prosit 2025 40-PTM | [MS2](https://zenodo.org/records/17641485) and [iRT](https://zenodo.org/records/18935907) | Execution, finite results, normalization and IDs |
| Prosit 2025 22-PTM | [MS2](https://zenodo.org/records/17641433) and [iRT](https://zenodo.org/records/17798879) | MS2 execution. Shares the 2024 iRT archive and discrepancy |
| Prosit 2025 PTM1 and lactylation | [PTM1 MS2](https://zenodo.org/records/16900630), [PTM1 iRT](https://zenodo.org/records/16900600), [lac MS2](https://zenodo.org/records/17522962), [lac iRT](https://zenodo.org/records/17523023) | MS2 and iRT archive SHA-256 values each match between names. Both use the lactylation encoder. Tested with lactylated lysine |
| Prosit 2025 PTM2 | [MS2](https://zenodo.org/records/15389237) and [iRT](https://zenodo.org/records/15389155) | Execution on unmodified and oxidized peptides. Private modification 9990 is rejected because its mass is unverified |
| Prosit 2026 MetaMorpheus PTM | [Smith Lab weights](https://zenodo.org/records/25064622) | Matched three synthetic network checks including a phosphopeptide and a 35-residue peptide. Checked the trained weights for execution and annotations |
| MS²PIP 4.2.0 | [HCD2021](https://zenodo.org/records/13270668) | Native spectrum comparison, ion order, masses and inverse log transform. Only singly charged b and y ions. Fixed model settings give null NCE |
| AlphaPeptDeep 1.5.1 | [Generic v3 archive](https://github.com/MannLabs/alphapeptdeep/releases/tag/pre-trained-models) | RT, CCS, inverse mobility and b/y ions at charges 1 and 2 compared to native models. Neutral-loss channels are omitted |

The verification command checks the model bytes. The validation label describes a separate comparison. Execution checks establish that the package can run on these inputs. They provide no measure of identification accuracy or coverage. No study data were used.

### Modification handling and known differences

DeepLC and IM2Deep share a conservative ProForma subset. They accept unmodified peptides, cysteine carbamidomethylation, methionine oxidation, STY phosphorylation, lysine or N-terminal acetylation, asparagine or glutamine deamidation and lysine diGly. Charge above 6 is rejected before IM2Deep can filter the row. Legacy DeepLC weights and multiconformer IM2Deep remain outside these adapters. Uncalibrated RT can be negative.

Chronologer uses its [token table](../src/peptide_predictors/_koina/rt.py). Altimeter, UniSpec, Prosit 2020 HCD, Prosit 2023 timsTOF and the token-based PTM models require explicit C[UNIMOD:4]. They accept M[UNIMOD:35]. PTM1 and lac additionally accept [lactylation](https://www.unimod.org/modifications_view.php?editid1=2114) on lysine or at the N terminus as encoded by Koina. MS²PIP also accepts free C. AlphaPeptDeep supports free C, carbamidomethyl C, oxidized M, phospho STY and acetylated lysine or N terminus.

The 2024, 22-PTM and 40-PTM pairs use the [atom-count table](../src/peptide_predictors/_koina/data/ptm.json) derived from Koina's gain and loss dictionaries and its local UniMod mass table. Unsupported site and modification combinations fail validation. TensorFlow 2.20 cannot restore the training optimizer slots of the PTM1, PTM2 and lac exports through its Python object loader. We load their CPU serving graphs directly through TensorFlow's v1 API. The stored weights remain unchanged.

The [published iRT test](../tests/test_ptm.py) for the shared 2024 and 22-PTM archive retains the absolute 10⁻⁶ threshold, with zero relative tolerance. A strict expected failure keeps the known discrepancy visible. The earlier Mac check measured a maximum difference of 1.53 × 10⁻⁵ iRT units. Both identifiers are flagged in the registry and result metadata. Avoid them in reference comparisons until this is resolved.

The MetaMorpheus adapter reads the original TorchSharp tensor file with Python. The architecture, padding and normalization follow Smith Lab's [mzLib network](https://github.com/smith-chem-wisc/mzLib/blob/master/mzLib/PredictionClients/LocalModels/PrositNetwork.cs) and [model](https://github.com/smith-chem-wisc/mzLib/blob/master/mzLib/PredictionClients/LocalModels/Prosit2026MetaMorpheusPTM.cs). See the upstream [licence](https://github.com/smith-chem-wisc/mzLib/blob/master/LICENSE) and [test cases](https://github.com/smith-chem-wisc/mzLib/blob/master/mzLib/Test/LocalModelTests/Prosit2026MetaMorpheusPTMTests.cs). Our adapter computes fragment m/z separately and supports one registered modification per site. Combined labels on a single residue are outside this input contract. Credit the [Prosit authors](https://doi.org/10.1038/s41592-019-0426-7), [Gabriel et al.](https://doi.org/10.1101/2025.11.07.687302) and Smith Lab.

In AlphaPeptDeep 1.5.1, the unsorted MS2 branch writes fragment intensities to a detached array. For mixed peptide lengths this produced only zeros. The adapter uses the ordered path, then restores input order. The [regression test](../tests/test_alpha.py) compares each peptide against a separate native call and checks for nonzero intensity. The external package is unchanged.

## Offline Mac check

**55 passed, one strict expected failure, no other failures.** The installed 0.1.0.dev1 wheel ran all 56 tests in 155.33 seconds on macOS 27.2.1. The two absolute iRT errors were 0.0000152587890625 and 0.0000019073486328125. Four warnings concerned the deprecated TorchScript loader and one concerned optional mzMLb compression. The test did not read or write mzMLb data.

The test machine was an Apple M4 Pro running native arm64 Python 3.11.14. The [dependency snapshot](macos-arm64-py311.txt) includes NumPy 1.26.4, PyArrow 25.0.1, PyTorch 2.14.0, TensorFlow 2.20.0 and ml-dtypes 0.5.4. Those versions allow all adapters to run in a single environment. Setup acquired dependencies and original weights first. We built and installed the wheel from a populated uv cache with networking denied, verified the installed module path and observed EPERM on a loopback connection. Tests used a fresh home and ran from outside the source tree. A second offline installation copied the external pack from a local source into an empty directory and verified all 22 registry entries. This does not test downloading each archive on a clean machine.

With the wheel installed, use the following commands from the repository. Set PY to the installed interpreter if it is elsewhere. The macOS sandbox is scoped to each command.

```sh
repo="$PWD"
PY="$repo/.venv-full/bin/python"
export PEPTIDE_MODELS="$repo/models"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export HOME="$(mktemp -d)" HF_HUB_OFFLINE=1
export KERAS_HOME="$HOME/keras" NUMBA_CACHE_DIR="$HOME/numba"
policy='(version 1)(allow default)(deny network*)'
cd "$HOME"
/usr/bin/sandbox-exec -p "$policy" "$PY" -B -m peptide_predictors.cli models verify --all
/usr/bin/sandbox-exec -p "$policy" "$PY" -B -m pytest -q -rxX "$repo/tests"
```

## Original model checks

[Reference arrays](../tests/reference.npz) come from the [Koina Python tests](https://github.com/wilhelm-lab/koina/tree/d17616997e45f6684a41a898c598e85d06130397/clients/python/test). The timsTOF peptide strings were converted to a Unicode array for loading with pickle disabled. The [local encoders, ion dictionaries and filters](../src/peptide_predictors/_koina/) adapt the [same revision](https://github.com/wilhelm-lab/koina/tree/d17616997e45f6684a41a898c598e85d06130397/models) under the [Apache 2.0 license](../src/peptide_predictors/_koina/LICENSE). Changes remove Triton calls, use package-relative resources and calculate immonium masses independently.

The [model tests](../tests/test_models.py) exercise six RT predictions, four Altimeter precursors, 50 UniSpec spectra, three HCD spectra and 1,000 timsTOF spectra. Two further HCD examples contain free C and are excluded by the input contract. The [spline basis reference](../tests/pioneer_basis.csv) uses the four unit coefficient vectors with the published knots and NCE values 10, 17, 23, 27, 35, 45 and 51. It was calculated in Julia with [Pioneer's interpolation routines](https://github.com/wolski/Pioneer.jl/blob/cd89324bd14d385fbc7279dab8d732f6ade8c8a8/src/utils/Splines/libraryBSpline.jl). Columns are NCE followed by four basis weights.

## Immonium mass discrepancy

In the pinned [Koina Altimeter filter](https://github.com/wilhelm-lab/koina/blob/d17616997e45f6684a41a898c598e85d06130397/models/Altimeter/Altimeter_2024_filter_splines_index/1/model.py), adding and subtracting neutral groups modifies the shared base composition in place. The next annotation can inherit the previous change. For example, `IT+CO` follows `IT+CO+NH3`. The fixture reports 147.076416 for `IT+CO`. Starting from C₃H₇NO and adding only CO and a proton gives 102.054955.

The [independent scalar calculation](../tests/ion_masses.py) reproduces the published values when it accumulates deltas in dictionary order. Starting each calculation from the base formula explains [all 51 changed positions](altimeter-mz.csv) across 25 annotations. The CSV uses one-based precursor rows and ranks and zero-based dictionary indices. The other 406 masses match exactly. All 457 fragment indices match, and the coefficients match within the tested tolerance. Both Altimeter APIs use the independent masses and record this in their schema metadata.

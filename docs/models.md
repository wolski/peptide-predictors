# Model pack and verification

[The manifest](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/weights.json) pins the exact accepted files. The 1.48 GB model pack is separate from the wheel. Copy it from a verified installation when transferring the package offline. Only the files for the selected model are required.

| Model | Relative path | Source and local changes |
|---|---|---|
| Chronologer | `Chronologer.pt` | [Chronologer RT](https://doi.org/10.5281/zenodo.13742304), original TorchScript |
| Altimeter | `Altimeter.pt` | [Altimeter 2024 core](https://doi.org/10.5281/zenodo.14894501), original TorchScript |
| UniSpec | `unispec_cpu.pt` | [UniSpec23 for Koina](https://doi.org/10.5281/zenodo.10391561), CPU export of the traced model with the CUDA mask allocation redirected to CPU |
| Prosit HCD | `hcd_cpu.pb` | [Prosit 2020 HCD](https://doi.org/10.5281/zenodo.7681452), frozen graph with four cuDNN GRU calls evaluated using CPU operations and the original parameters |
| Prosit timsTOF | `prosit_tof/` | [Prosit 2023 TOF](https://doi.org/10.5281/zenodo.8211811), original TensorFlow SavedModel directory and variables |

Choose the `torch` extra for the first three models and `prosit` for the TensorFlow graphs. The CPU exports have different checksums from the original GPU artifacts. Check the terms and credits for each linked model before distributing weights. No model weights are included in the source repository.

On Linux ARM64, UniSpec runs with oneDNN disabled during the forward call. On an Ampere CPU the default backend reproduced all 9,915 annotations and masses but missed the absolute intensity tolerance of 10⁻⁶ for one peak. With oneDNN disabled the maximum error fell from 1.073 × 10⁻⁶ to 5.364 × 10⁻⁷. The adapter serializes these calls and restores the previous PyTorch setting. The flag is process-wide, so use separate processes to isolate other concurrent PyTorch work.

## Extended model pack

The [registry](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/weights.json) has 22 identifiers for 19 distinct weight sets. This is 13 choices for MS2, nine for retention, two for mobility and one for splines. Several models handle more than one task. The external pack has 38 files totalling 1,475,314,022 bytes. DeepLC and IM2Deep each supply a further file through the installed package. Only the registered file hashes are accepted.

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
| AlphaPeptDeep [wolski/bea6263](https://github.com/wolski/alphapeptdeep/commit/bea6263dd61ea7724e95a586f16424dea7cb0855) | [Generic v3 archive](https://github.com/MannLabs/alphapeptdeep/releases/tag/pre-trained-models) | RT, CCS, inverse mobility and b/y ions at charges 1 and 2 compared to native models. Neutral-loss channels are omitted |

The verification command checks the model bytes. The validation label describes a separate comparison. Execution checks establish that the package can run on these inputs. They provide no measure of identification accuracy or coverage. No study data were used.

### Modification handling and known differences

DeepLC and IM2Deep share a conservative ProForma subset. They accept unmodified peptides, cysteine carbamidomethylation, methionine oxidation, STY phosphorylation, lysine or N-terminal acetylation, asparagine or glutamine deamidation and lysine diGly. Charge above 6 is rejected before IM2Deep can filter the row. Legacy DeepLC weights and multiconformer IM2Deep remain outside these adapters. Uncalibrated RT can be negative.

Chronologer uses its [token table](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/_koina/rt.py). Altimeter, UniSpec, Prosit 2020 HCD, Prosit 2023 timsTOF and the token-based PTM models require explicit C[UNIMOD:4]. They accept M[UNIMOD:35]. PTM1 and lac additionally accept [lactylation](https://www.unimod.org/modifications_view.php?editid1=2114) on lysine or at the N terminus as encoded by Koina. MS²PIP also accepts free C. AlphaPeptDeep supports free C, carbamidomethyl C, oxidized M, phospho STY and acetylated lysine or N terminus.

The 2024, 22-PTM and 40-PTM pairs use the [atom-count table](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/_koina/data/ptm.json) derived from Koina's gain and loss dictionaries and its local UniMod mass table. Unsupported site and modification combinations fail validation. TensorFlow 2.20 cannot restore the training optimizer slots of the PTM1, PTM2 and lac exports through its Python object loader. We load their CPU serving graphs directly through TensorFlow's v1 API. The stored weights remain unchanged.

The [published iRT test](https://github.com/wolski/peptide-predictors/blob/main/tests/test_ptm.py) for the shared 2024 and 22-PTM archive retains the absolute 10⁻⁶ threshold, with zero relative tolerance. A strict expected failure keeps the known discrepancy visible. The earlier Mac check measured a maximum difference of 1.53 × 10⁻⁵ iRT units. Both identifiers are flagged in the registry and result metadata. Avoid them in reference comparisons until this is resolved.

The MetaMorpheus adapter reads the original TorchSharp tensor file with Python. The architecture, padding and normalization follow Smith Lab's [mzLib network](https://github.com/smith-chem-wisc/mzLib/blob/master/mzLib/PredictionClients/LocalModels/PrositNetwork.cs) and [model](https://github.com/smith-chem-wisc/mzLib/blob/master/mzLib/PredictionClients/LocalModels/Prosit2026MetaMorpheusPTM.cs). See the upstream [licence](https://github.com/smith-chem-wisc/mzLib/blob/master/LICENSE) and [test cases](https://github.com/smith-chem-wisc/mzLib/blob/master/mzLib/Test/LocalModelTests/Prosit2026MetaMorpheusPTMTests.cs). Our adapter computes fragment m/z separately and supports one registered modification per site. Combined labels on a single residue are outside this input contract. Credit the [Prosit authors](https://doi.org/10.1038/s41592-019-0426-7), [Gabriel et al.](https://doi.org/10.1101/2025.11.07.687302) and Smith Lab.

The pinned AlphaPeptDeep fork fixes the [lost MS2 intensities for unsorted precursors](https://github.com/MannLabs/alphapeptdeep/pull/293) in 1.5.1. The [regression test](https://github.com/wolski/peptide-predictors/blob/main/tests/test_alpha.py) checks a mixed native call against individual peptides as well as the globally sorted adapter. The model archive and its digest are unchanged.

## Length sorting

The [shared runner](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/core.py) validates in input order, then sorts by the length of each parsed sequence before slicing batches. AlphaPeptDeep RT, IM and MS2 and MS²PIP HCD2021 use this policy for any length. Prosit 2026 MetaMorpheus opts in only when at least one peptide exceeds 30 residues. Other models retain their original batching. An already ordered request bypasses both permutations. Stable sorting keeps equal lengths in input order. The output permutation uses each ID's original position so it preserves variable peak counts, ion order and the original ID type.

The [original benchmark](https://github.com/wolski/peptide-predictors/blob/main/benchmarks/README.md) used a common cohort of 7–30 residues. All those peptides fit the shortest Prosit 2026 padding group. A separate offline check replaced 22 of the 1,024 precursors with the longer public tutorial examples, including four over 40 residues. Global sorting reduced local model evaluations from 19 to 10. It saved a median 6.1% across six paired end-to-end runs and 7.9% across six further input shuffles. The maximum change in intensity was below 0.000002 and all values passed the benchmark tolerance. The [boundary tests](https://github.com/wolski/peptide-predictors/blob/main/tests/test_model_runtime.py) include modified sequences of 30 and 31 residues.

## Install the fork offline

The `alpha` extra pins the full Git commit. To install without a GitHub connection, build its wheel from the existing sibling checkout and supply that local wheel to uv. The following commands run from the predictor repository with Python 3.12, a populated uv cache and the pinned Git object already present. If the three wheels have been transferred into `dist`, skip the export and build commands.

```sh
stage=$(mktemp -d)
git -C ../alphapeptdeep archive bea6263dd61ea7724e95a586f16424dea7cb0855 | tar -xf - -C "$stage"
uv build --offline --wheel --python 3.12 --out-dir "$PWD/dist" "$stage"
producer=$(mktemp -d)
git -C ../../anndata_bridge/protein_fasta archive 9bee310caec351011b8339198f85ddf6eb06a808 | tar -xf - -C "$producer"
uv build --offline --wheel --python 3.12 --out-dir "$PWD/dist" "$producer"
uv build --offline --wheel --python 3.12 .

override=$(mktemp)
printf 'peptdeep @ file://%s/dist/peptdeep-1.5.2.dev0-py3-none-any.whl\n' "$PWD" > "$override"
printf 'protein-fasta[cli] @ file://%s/dist/protein_fasta-0.3.2-py3-none-any.whl\n' "$PWD" >> "$override"
uv venv --offline --python 3.12 .venv-full
uv pip install --offline --python .venv-full/bin/python --overrides "$override" \
    -c docker/constraints.txt \
    'dist/peptide_predictors-0.1.0.dev3-py3-none-any.whl[torch,prosit,compomics,ms2pip,alpha,test]'
uv pip check --offline --python .venv-full/bin/python
```

The fork wheel identifies itself as `peptdeep==1.5.2.dev0`. The release number alone cannot identify the patch. Use the wheel built from the pinned commit. Keep the external model pack available separately as described in the [setup instructions](getting-started.md#install-on-the-library-host).

## Offline Mac check

These results describe an earlier wheel. Use [Python 3.12](getting-started.md#install-on-the-library-host) for the current package.

**65 passed, one strict expected failure, no other failures.** The installed 0.1.0.dev2 wheel ran all 66 tests in 172.31 seconds on macOS 27.2.1. The shared 2024 and 22-PTM iRT checkpoint still misses the published absolute tolerance. Four warnings concerned the deprecated TorchScript loader and one concerned optional mzMLb compression. All 14 unit tests from the pinned AlphaPeptDeep fork passed against its installed wheel.

The test machine was an Apple M4 Pro running native arm64 Python 3.11.14. The [dependency snapshot](macos-arm64-py311.txt) includes NumPy 1.26.4, PyArrow 25.0.1, PyTorch 2.14.0, TensorFlow 2.20.0 and ml-dtypes 0.5.4. We built both wheels and installed them into a clean environment using a populated uv cache with networking denied. A loopback check returned EPERM. The tests ran outside the source tree with a fresh home directory. All 22 local model entries passed weight verification.

Six comparisons on 1,024 public precursors checked the installed implementation with global sorting enabled and disabled. The tests used chunked Arrow inputs with nonsequential Unicode string or unsigned 64-bit IDs. MS²PIP and short-peptide Prosit 2026 matched exactly. AlphaPeptDeep RT, IM and MS2 and the extended Prosit 2026 cohort matched within 10⁻⁶ absolute plus 10⁻⁵ relative tolerance. IDs, annotations, m/z and precursor order matched exactly. The Parquet CLI also preserved input order for AlphaPeptDeep MS2 across two batches.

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

[Reference arrays](https://github.com/wolski/peptide-predictors/blob/main/tests/reference.npz) come from the [Koina Python tests](https://github.com/wilhelm-lab/koina/tree/d17616997e45f6684a41a898c598e85d06130397/clients/python/test). The timsTOF peptide strings were converted to a Unicode array for loading with pickle disabled. The [local encoders, ion dictionaries and filters](https://github.com/wolski/peptide-predictors/tree/main/src/peptide_predictors/_koina/) adapt the [same revision](https://github.com/wilhelm-lab/koina/tree/d17616997e45f6684a41a898c598e85d06130397/models) under the [Apache 2.0 license](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/_koina/LICENSE). Changes remove Triton calls, use package-relative resources and calculate immonium masses independently.

The [model tests](https://github.com/wolski/peptide-predictors/blob/main/tests/test_torch_models.py) exercise six RT predictions, four Altimeter precursors, 50 UniSpec spectra, three HCD spectra and 1,000 timsTOF spectra. Two further HCD examples contain free C and are excluded by the input contract. The [spline basis reference](https://github.com/wolski/peptide-predictors/blob/main/tests/pioneer_basis.csv) uses the four unit coefficient vectors with the published knots and NCE values 10, 17, 23, 27, 35, 45 and 51. It was calculated in Julia with [Pioneer's interpolation routines](https://github.com/wolski/Pioneer.jl/blob/cd89324bd14d385fbc7279dab8d732f6ade8c8a8/src/utils/Splines/libraryBSpline.jl). Columns are NCE followed by four basis weights.

## Immonium mass discrepancy

In the pinned [Koina Altimeter filter](https://github.com/wilhelm-lab/koina/blob/d17616997e45f6684a41a898c598e85d06130397/models/Altimeter/Altimeter_2024_filter_splines_index/1/model.py), adding and subtracting neutral groups modifies the shared base composition in place. The next annotation can inherit the previous change. For example, `IT+CO` follows `IT+CO+NH3`. The fixture reports 147.076416 for `IT+CO`. Starting from C₃H₇NO and adding only CO and a proton gives 102.054955.

The [independent scalar calculation](https://github.com/wolski/peptide-predictors/blob/main/tests/ion_masses.py) reproduces the published values when it accumulates deltas in dictionary order. Starting each calculation from the base formula explains [all 51 changed positions](altimeter-mz.csv) across 25 annotations. The CSV uses one-based precursor rows and ranks and zero-based dictionary indices. The other 406 masses match exactly. All 457 fragment indices match, and the coefficients match within the tested tolerance. Both Altimeter APIs use the independent masses and record this in their schema metadata.

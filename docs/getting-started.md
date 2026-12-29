# Getting started

Use two synthetic proteins to try the [MuMDIA](mumdia.md) or [Pioneer.jl](pioneer.md) workflow. You can check the files without a mass spectrometry run. For a real search, substitute your experiment's FASTA and acquisition settings.

## Install on the library host

Use the [Linux CPU image](docker.md) for a prebuilt runtime on x86-64 or ARM64. For a native installation, start with Git and uv in a directory where you can clone the project. The default FASTA workflow needs the PyTorch and CompOmics extras.

```sh
git clone https://github.com/wolski/peptide-predictors.git
cd peptide-predictors
uv venv --python 3.12
uv pip install -c docker/constraints.txt '.[torch,compomics]'
source .venv/bin/activate
peptide-predictors models download altimeter
peptide-predictors models verify deeplc altimeter im2deep
```

Installation and the explicit download need connectivity. DeepLC and IM2Deep supply weights with their packages. Altimeter uses the local model directory, selected by `--model-dir`, then `PEPTIDE_MODELS`, then `./models`. After setup, prediction runs on the CPU without a network service.

For a disconnected installation, transfer the image and a verified model pack, or follow the [wheel instructions](models.md#install-the-fork-offline). A local source can replace the download above.

```sh
peptide-predictors models download altimeter --source /path/to/pack
```

## Check the digest

```sh
cat > proteins.fasta <<'FASTA'
>sp|TEST01|TEST1_HUMAN Synthetic protein one
MPEPTMDEKPEPTCSYRACDEFGHIKLMAWTDVESK
>sp|TEST02|TEST2_YEAST Synthetic protein two
MACDMPEPTKADYSEGQRIYAMDFWKTPEPTIDEK
FASTA

peptide-predictors library --fasta proteins.fasta --profile hye --format mumdia --dry-run
```

The HYE example selects human, yeast and E. coli entries and excludes contaminants with the `Cont_` prefix. It uses trypsin, 7–30 residues, fixed carbamidomethyl C, charges 2 and 3 and m/z 390–1010. Expect seven unique peptides and nine precursors before model filters and decoy pairing. A dry run counts candidates without opening a model. Until the weights are installed, it lists them under `problems` and exits with code 2. For other organisms, use the [explicit digestion options](mumdia.md#build-on-the-library-host).

## Build and export

```sh
peptide-predictors library --fasta proteins.fasta --profile hye \
  --format mumdia --nce 30 --out-lib paired30

peptide-predictors export --lib paired30.library --format mumdia \
  --nce 27 --out-lib paired27
```

Each output directory contains `lib_precursors.parquet`, `lib_fragments.parquet` and a manifest. Keep the files from each export together. The second command reads the reusable directory from the first build. It needs neither weights nor FASTA. Each destination must be new.

To build only one library at one energy, add `--fast` to the first command. This skips the reusable directory and makes a later change of energy a new prediction job.

For Pioneer.jl, follow the [Julia setup and export guide](pioneer.md). If you need both formats, [prepare both sets of decoys](pioneer.md#share-predictions-with-mumdia) during the first build. A MuMDIA-only library lacks the shuffled Pioneer.jl decoys.

## Other prediction models

To install all prediction adapters in the active Python 3.12 environment, run the following commands from the checkout. Select only the weights you need. For example, `prosit-2025-40ptm` provides MS2 intensities.

```sh
uv pip install -c docker/constraints.txt '.[torch,prosit,compomics,ms2pip,alpha,test]'
peptide-predictors models list
peptide-predictors models download prosit-2025-40ptm
peptide-predictors library --fasta proteins.fasta --profile hye \
  --format mumdia --ms2-model prosit-2025-40ptm --nce 30 --out-lib prosit30
```

UniSpec and Prosit 2020 HCD require [CPU exports](models.md) from an existing installation. To transfer and verify a complete pack, use `peptide-predictors models download --all --source /path/to/pack` followed by `peptide-predictors models verify --all`.

## Next steps

- [Create an indexed Pioneer.jl library](pioneer.md) with fragment curves.
- [Pass the pair to MuMDIA](mumdia.md) with a real FASTA and matching mzML data.
- [Choose a different predictor](api.md#input-and-output) and check its [modification support](models.md#modification-handling-and-known-differences).
- [Prepare a single library for multiple engines](guide/index.md#build-once-and-change-energy-offline) before exporting to DIA-NN, MuMDIA or Pioneer.
- [Edit the JSON settings](guide/index.md) in a local browser with `peptide-predictors config ui`.

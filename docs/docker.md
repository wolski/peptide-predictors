# Run the Linux CPU image offline

[GitHub Actions](https://github.com/wolski/peptide-predictors/actions/workflows/docker.yml) builds and tests the image on separate native x86-64 and ARM64 runners. A successful push to main publishes both variants under a [single public tag](https://github.com/wolski/peptide-predictors/pkgs/container/peptide-predictors). Docker selects the platform. Use the full commit tag or index digest to repeat a run. The `latest` tag moves when CI publishes another build.

The image includes the CLI, Python API, test suite, CPU dependencies, DeepLC and IM2Deep weights, Julia 1.12.5 and the [pinned Pioneer project](https://github.com/wolski/Pioneer.jl/tree/cd89324bd14d385fbc7279dab8d732f6ade8c8a8). The other 20 model IDs read from the [external model pack](models.md). Default FASTA builds require `Altimeter.pt`. The raw Orbitrap prediction example uses AlphaPeptDeep's `pretrained_models_v3.zip`. The complete test suite requires all 38 external files, including the two CPU exports for UniSpec and Prosit 2020 HCD.

## Stage the image and files

Run these examples in Bash on Linux from a checkout of a published commit or set `REVISION` to its full SHA. Pull while connected or transfer an image saved with `docker save` for the host architecture and import it with `docker load`. No registry credentials are needed. Place a verified pack in the local models directory and the input precursor Parquet file in a writable work directory. Each run needs a fresh output directory.

```bash
set -euo pipefail
rev=${REVISION:-$(git rev-parse HEAD)}
image="ghcr.io/wolski/peptide-predictors:$rev"
docker pull "$image"
id=$(docker image inspect --format '{{.Id}}' "$image")
test "$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$id")" = "$rev"
docker image inspect --format '{{.Architecture}} {{.Id}} {{.RepoDigests}}' "$id"
models="$PWD/models"
work="$PWD/work"
mkdir -p "$work"
options=(--rm --user "$(id -u):$(id -g)" --network none --cap-drop ALL
         -e NUMBA_NUM_THREADS=1
         --security-opt no-new-privileges --read-only
         --tmpfs /tmp:rw,exec,nosuid,nodev,size=8g
         -v "$models:/models:ro")
```

## Prepare precursors from FASTA

Both CLIs share a single Python 3.12 environment. For a complete target library, place the FASTA in the work directory and the verified external Altimeter pack in the models directory.

```bash
docker run "${options[@]}" -v "$work:/work" "$id" library --fasta proteins.fasta \
  --format diann --cut 'K*,R*,!*P' --missed-cleavages 1 --fixed-mod 'UniMod:4,57.021464,C' \
  --min-pr-charge 2 --max-pr-charge 3 --out-lib targets.speclib.parquet
```

For paired native libraries, choose a directory. The [format guide](guide/index.md#spectral-libraries) describes the decoy rules and sampling settings.

```bash
docker run "${options[@]}" -v "$work:/work" "$id" library --fasta proteins.fasta \
  --profile hye --format mumdia --out-lib paired
docker run "${options[@]}" -v "$work:/work" "$id" library --fasta proteins.fasta \
  --profile hye --format pioneer --out-lib search.poin
```

The default build saves `targets.speclib.parquet.library`. To export at another energy with no weight mount, create an empty output directory and mount the source read-only.

```bash
mkdir "$work/reexport"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$work/targets.speclib.parquet.library:/saved:ro" -v "$work/reexport:/work" \
  "$id" export --lib /saved --format diann --nce 27 --out-lib n27.speclib.parquet
```

To keep the raw precursor table and prediction outputs, use the separate commands below. Each workflow needs fresh output paths.

Place a FASTA file named `proteins.fasta` in the work directory. This example uses fully tryptic peptides with fixed carbamidomethylation on C. The producer keeps the protein origins, resolved settings and checksums alongside the precursor table.

```bash
run=("${options[@]}" -v "$work:/work")
docker run "${run[@]}" --entrypoint protein-fasta "$id" precursors \
  --fasta proteins.fasta --cut 'K*,R*,!*P' --missed-cleavages 0 \
  --min-pep-len 7 --max-pep-len 30 --fixed-mod 'UniMod:4,57.021464,C' \
  --min-pr-charge 2 --max-pr-charge 3 --min-pr-mz 390 --max-pr-mz 1010 --out dataset
docker run "${run[@]}" "$id" predict dataset/precursors.parquet --config /opt/examples/orbitrap.json
```

## Verify and predict

The following commands use the local image ID. Keep the shell variables from the previous block. Supply a precursor table with unique IDs, peptidoforms and charges as described in the [configuration guide](guide/index.md).

```bash
docker run "${options[@]}" "$id" models verify deeplc alphapeptdeep im2deep
docker run "${options[@]}" "$id" config init --preset orbitrap > "$work/config.json"
run=("${options[@]}" -v "$work:/work")
docker run "${run[@]}" "$id" predict input.parquet --config config.json --dry-run
docker run "${run[@]}" "$id" predict input.parquet --config config.json > "$work/report.json"
```

The JSON report on standard output matches the output manifest. The run writes a resolved configuration and RT, MS2 and mobility tables to the results directory. Use the following two commands for a full installation check.

```bash
docker run "${run[@]}" "$id" models verify --all
docker run "${run[@]}" --entrypoint python "$id" \
  -B -m pytest -q -rxX -p no:cacheprovider --tb=short /opt/tests
```

## Repeat the three-species run

Point `fasta` at the ProteoBench mixed human, yeast and E. coli FASTA. [The benchmark](https://github.com/wolski/peptide-predictors/blob/main/benchmarks/linux/hye.py) ships in the image. It verifies the input SHA-256, runs `protein-fasta precursors --profile hye`, checks the producer manifest and groups the 900,193 precursors into 48 deterministic shards by form ID. It runs the installed prediction CLI once per shard and verifies the output tables, manifests and hashes. The wall time includes CLI startup, model loading, prediction, filtering, Parquet export and verification. FASTA preparation is timed separately. The resource limits below match the two test servers. Lower the worker count and adjust the limits for smaller hosts.

```bash
fasta="$PWD/ProteoBenchFASTA_MixedSpecies_HYE.fasta"
mkdir "$work/hye"
docker run "${options[@]}" --cpus=24 --memory=145g \
  -v "$work/hye:/work" \
  -v "$fasta:/opt/hye.fasta:ro" -e IMAGE_ID="$id" -e REVISION="$rev" \
  --entrypoint python "$id" /opt/benchmarks/hye.py --fasta /opt/hye.fasta
```

Copy each completed run to the same host under `$work/amd64` and `$work/arm64` respectively. The [comparison](https://github.com/wolski/peptide-predictors/blob/main/benchmarks/linux/compare.py) requires identical FASTA and precursor file hashes, settings and revision. It checks output hashes and matches retained fragments on precursor ID and annotation so that a different peak order does not affect the result. Counts of unmatched rows accompany the numerical differences on common rows.

```bash
docker run "${options[@]}" -v "$work:/work:ro" \
  --entrypoint python "$id" /opt/benchmarks/compare.py /work/amd64 /work/arm64
```

## Benchmark collision energy on the frozen HYE input

Use the [energy benchmark](https://github.com/wolski/peptide-predictors/blob/main/benchmarks/linux/energy_benchmark.py) with the 48 archived HYE shards in `precursors/` and their `metadata/precursors.sha256` file. Set `hye` to the parent of these directories and supply the complete model pack. The command creates a new output directory and runs on the local CPU with networking disabled.

```bash
docker run "${options[@]}" --cpus=24 --memory=96g -e POLARS_MAX_THREADS=1 -e RAYON_NUM_THREADS=1 \
  -e REVISION="$rev" -v "$hye:/input:ro" -v "$work:/work" --entrypoint python "$id" \
  /opt/benchmarks/energy_benchmark.py --out /work/held-out --count 2048
```

Each energy-conditioned model is evaluated on the same 2,048 precursor IDs. The fitting grid runs from 20 to 41 in increments of 3. Held-out energies run from 21 to 39 in increments of 3. The control is the original NCE 29 spectrum. The benchmark also refits Altimeter and checks MS²PIP's fixed output. It saves the input selection, weights, original spectra, fits, spectrum-level metrics, per-energy and pooled summaries and worker timings. The comparison uses intact b/y ions before peak ranking. Spectral angle similarity is 1 − 2 arccos(cosine) / π. Mean absolute intensity error uses a base peak of one per spectrum. Top-12 overlap uses the number of positive original peaks if fewer than twelve. Check empty counts alongside all summary statistics.

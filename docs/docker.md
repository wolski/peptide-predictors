# Run the Linux CPU image offline

[GitHub Actions](https://github.com/wolski/peptide-predictors/actions/workflows/docker.yml) builds and tests the image on separate native x86-64 and ARM64 runners. A successful push to main publishes both variants under a [single public tag](https://github.com/wolski/peptide-predictors/pkgs/container/peptide-predictors). Docker selects the platform. Use the full commit tag or index digest to repeat a run. The `latest` tag moves when CI publishes another build.

The image includes the CLI, Python API, test suite, CPU dependencies, DeepLC and IM2Deep weights. The other 20 model IDs read from the [external model pack](models.md). For the example below the only external file needed for prediction is AlphaPeptDeep's `pretrained_models_v3.zip`. The complete test suite requires all 38 external files, including the two CPU exports for UniSpec and Prosit 2020 HCD.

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

From the repository root with the variables above, point `fasta` at the ProteoBench mixed human, yeast and E. coli FASTA. [The script](../benchmarks/linux/hye.py) verifies the input SHA-256, digests the sequences and creates 48 deterministic shards. It runs the installed CLI once per shard and verifies the output tables, manifests and hashes. The wall time includes CLI startup, model loading, prediction, filtering, Parquet export and verification. FASTA preparation is timed separately. The resource limits below match the two test servers. Lower the worker count and adjust the limits for smaller hosts.

```bash
fasta="$PWD/ProteoBenchFASTA_MixedSpecies_HYE.fasta"
scripts="$PWD/benchmarks/linux"
mkdir "$work/hye"
docker run "${options[@]}" --cpus=24 --memory=145g \
  -v "$work/hye:/work" -v "$scripts/hye.py:/opt/hye.py:ro" \
  -v "$fasta:/opt/hye.fasta:ro" -e IMAGE_ID="$id" -e REVISION="$rev" \
  --entrypoint python "$id" /opt/hye.py --fasta /opt/hye.fasta
```

Copy each completed run to the same host under `$work/amd64` and `$work/arm64` respectively. The [comparison](../benchmarks/linux/compare.py) requires identical FASTA and precursor file hashes, settings and revision. It checks output hashes and matches retained fragments on precursor ID and annotation so that a different peak order does not affect the result. Counts of unmatched rows accompany the numerical differences on common rows.

```bash
docker run "${options[@]}" -v "$scripts:/scripts:ro" -v "$work:/work:ro" \
  --entrypoint python "$id" /scripts/compare.py /work/amd64 /work/arm64
```

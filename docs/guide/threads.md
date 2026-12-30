# Choosing CPU threads

With `runtime.threads` omitted or set to `null`, the predictor looks up a measured thread count for the current platform, model and task. It does no tuning at startup. An unmeasured platform defaults to one. A positive integer requests the same count for each task.

Both choices are limited to half the available cores, rounded down with a minimum of one. An eight-core machine uses at most four prediction threads per task. Linux counts physical cores in the process affinity mask and checks visible cgroup v1 and v2 CPU quotas, including parent quotas. macOS uses physical cores. MS²PIP also has an upstream ceiling of 32.

```json
{"runtime":{"threads":null,"batch_size":null}}
```

Inspect `threads` in the `predict --dry-run` or `library --dry-run` output and in the run manifest. The raw API and individual commands record each count in the Arrow schema metadata. Fitted splines use the underlying MS2 adapter’s setting. The native Altimeter spline API has its own measurement.

## One budget for the library

The library command resolves one allowance for all active prediction pools. Once the targets are selected, RT and optional IM start alongside MS2 preparation. The parent reserves one core for pairing and layout, or two when capacity permits. Remaining cores are divided among RT, IM and MS2 in proportions of 4, 6 and 12. Each task stays within its requested or recommended count. A disabled task takes no share. Worker widths stay fixed until exit.

For example, with a 48-CPU quota and at least 48 physical cores available on Linux ARM64, the 24-core allowance accommodates DeepLC on 4, IM2Deep on 6, layout on 2 and MS2 on 12. For a four-energy Prosit fit that gives each energy 3 threads. With seven usable cores and enough memory, the producer and six workers can all run on one core each. Smaller allocations queue tasks. A one-core allowance serializes prediction.

Inspect `schedule` for the effective budget, estimated memory reservation and maximum active models. The estimate reserves 1 GiB plus space proportional to precursor and decoy counts, then allows 3 GiB per model process. At least one process can run. These estimates limit concurrency. They cannot guarantee that a particular model or input fits in RAM. Set the container memory limit and bound Polars threads before starting the program when sharing a machine.

## Four collision energies share one CPU budget

For a [four-point FASTA fit](sampling.md#four-process-fasta-builds), `threads.ms2` in the plan is the total MS2 prediction budget. The scheduler divides it among the four energies, assigning any remainder in grid order. For 16 threads, `ce_threads` is `[4,4,4,4]`. For 11 it is `[3,3,3,2]`. Below four, the scheduler runs successive groups of single-threaded workers. With two available threads it starts two energies at a time. Each active worker loads one copy of the model. Allow memory for all active copies.

## Peptide encodings shared by the energies

In Prosit 2020 HCD and Prosit 2025 40PTM, most of the network depends only on the peptide. The four energy workers compute this part once per block and share it through temporary files in the workspace. The predictions are bit-identical to the complete network at the same thread count. On 39 (Linux ARM64) this raised throughput by 77% and 84% in 15-minute runs with the same cores. The files need about 2 KB per spectrum until all four energies have used them. Replacing a single energy evaluates the complete network.

## Altimeter in several processes

On Linux ARM64, a library build divides the Altimeter threads over processes with four threads each, as far as memory allows. `schedule.ms2_processes` in the plan shows the count. Six processes with four threads were 29% faster than one process with 22 threads in 15-minute runs, with identical coefficients. Each process uses about 2.3 GiB at the default batch size. Other platforms keep one process because this was not measured there.

## Library batch sizes

The `library` command resolves omitted or null `runtime.batch_size` by task. The plan and manifest show the resulting `batch_sizes`. A positive integer overrides every outer batch size, including an explicit 128 from an older configuration. The last batch can be shorter. A model can split a batch internally. Standalone prediction defaults to 128.

| Model family | Task | Rows per library batch |
|---|---|---:|
| Chronologer | RT | 2,048 |
| DeepLC | RT | 4,096 |
| IM2Deep | IM | 512 |
| AlphaPeptDeep | RT, IM and MS2 | 1,024 |
| Prosit 2024 and 2025 iRT models | RT | 512 |
| Prosit HCD, timsTOF, 2024 and 2025 MS2 models | MS2 | 1,024 |
| Prosit 2026 MetaMorpheus | MS2 | 64 |
| UniSpec | MS2 | 256 |
| Altimeter | MS2 with scalar or native spline output | 1,000 |
| Altimeter | Separate spline API | 500 |
| MS²PIP HCD2021 | MS2 | 4,096 |

These are starting sizes for local inference. DeepLC keeps its internal CPU batches of 64. IM2Deep loads one checkpoint for the task and reuses it across batches. UniSpec normalizes over the full ion dictionary before gathering the supported fragments. Different batch shapes or CPU thread counts can change floating-point rounding. Set both explicitly when reproducing a run.

## Recommended counts before applying the local limit

| Model | Task | macOS ARM64 | Linux x86-64 | Linux ARM64 |
|---|---|---:|---:|---:|
| `alphapeptdeep` | im | 3 | 1 | 2 |
| `alphapeptdeep` | ms2 | 4 | 8 | 16 |
| `alphapeptdeep` | rt | 1 | 1 | 2 |
| `altimeter` | ms2 | 6 | 32 | 64 |
| `altimeter` | splines | 5 | 32 | 64 |
| `chronologer` | rt | 4 | 8 | 16 |
| `deeplc` | rt | 7 | 16 | 16 |
| `im2deep` | im | 7 | 16 | 64 |
| `ms2pip-hcd2021` | ms2 | 7 | 32 | 32 |
| `prosit-2020-hcd` | ms2 | 6 | 32 | 32 |
| `prosit-2023-timstof` | ms2 | 6 | 16 | 64 |
| `prosit-2024-ptm` | ms2 | 6 | 32 | 32 |
| `prosit-2024-ptm-irt` | rt | 7 | 32 | 32 |
| `prosit-2025-22ptm` | ms2 | 5 | 32 | 32 |
| `prosit-2025-22ptm-irt` | rt | 7 | 16 | 32 |
| `prosit-2025-40ptm` | ms2 | 7 | 32 | 32 |
| `prosit-2025-40ptm-irt` | rt | 1 | 32 | 1 |
| `prosit-2025-lac` | ms2 | 6 | 32 | 64 |
| `prosit-2025-lac-irt` | rt | 6 | 32 | 32 |
| `prosit-2025-ptm1` | ms2 | 6 | 16 | 32 |
| `prosit-2025-ptm1-irt` | rt | 5 | 32 | 32 |
| `prosit-2025-ptm2` | ms2 | 6 | 16 | 64 |
| `prosit-2025-ptm2-irt` | rt | 5 | 32 | 32 |
| `prosit-2026-metamorpheus` | ms2 | 3 | 8 | 32 |
| `unispec` | ms2 | 6 | 32 | 64 |

## Measurement method

We ran all 25 tasks across 22 registry entries on a 14-core M4 Pro, a 64-core EPYC 9554 and a 192-core Ampere server. Measurements used one network-disabled native macOS process or the corresponding [GitHub CPU image](https://github.com/wolski/peptide-predictors/actions/runs/51796460180) with Docker networking disabled. Input was the same sorted batch of 128 human, yeast and E. coli precursors across all models, with NCE 30 for conditioned spectra. For UniSpec we used the intact b/y projection. Altimeter used all valid fragments.

Each setting used a fresh runtime, one warm-up and three or five timed predictions. We measured median throughput with model loading, input validation, file I/O and spline fitting excluded. The Mac tested every count through seven. Linux tested powers of two and the half-core ceiling. The 95% rule selects the smallest tested count reaching at least 95% of the best eligible throughput. Eligibility requires identical output identities and finite predictions within 1e-6 absolute plus 1e-5 relative tolerance of one thread.

The sweep covered 523 settings. Prosit 2025 40PTM iRT stayed at one on both ARM platforms because one of 128 predictions missed tolerance at each higher count. The MS2 model passed its separate checks. [Aggregate timing data](https://github.com/wolski/peptide-predictors/blob/main/benchmarks/thread_scaling.csv) includes the excluded measurements.

## Scope

These recommendations reflect the tested CPUs, batch size, libraries and model versions. They are throughput estimates for inference. End-to-end timings also depend on load time, filtering and file formats. Host profiles transfer to other CPUs of the same architecture as a starting point.

The limit applies to each job’s prediction pools. Independent processes, system helper threads, FASTA digestion and export can also use CPU. It does not reserve cores system-wide. Standalone prediction keeps its per-task execution order. The four-point FASTA fit and [prepared MS2 command](stages.md) split sampled MS2 across energies. Each process restores its previous environment after inference. TensorFlow uses one inter-operation thread. If a loaded TensorFlow pool has a different size, the next model runs in a separate local process. MS²PIP also uses a separate process to isolate its OpenMP runtime. Each such process loads its model once and handles all its batches.

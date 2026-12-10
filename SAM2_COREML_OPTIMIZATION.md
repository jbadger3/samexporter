# SAM2 CoreML optimization

## Goal

Support and optimize SAM2 and SAM2.1 image exports and inference with ONNX
Runtime's CoreML execution provider, while preserving existing CPU behavior and
prompt semantics. Measure correctness and performance before adopting changes.

## Preparation

- [x] Create a local Python 3.12 environment with the project's development and
  export dependencies.
- [x] Install the upstream SAM2 package needed for export.
- [x] Download the Tiny, Small, Base+, and Large SAM2 and SAM2.1 checkpoints.
- [x] Verify checkpoint archive CRCs and load the two Tiny checkpoints.
- [x] Run the existing tests: 14 passed.
- [x] Confirm that ONNX Runtime reports CoreML as an available provider.
- [x] Resolve the `uv sync` dependency conflict and test Python 3.11 through
  3.14 on macOS with the development dependencies.
- [x] Make the SAM2 export dependency reproducible in the uv environment.
- [x] Correct the SAM2 download instructions and document the intended
  checkpoint and export workflows.

The NumPy and ONNX Runtime pins now allow `uv sync` to resolve. The `sam2`
group pins the upstream SAM2 Git revision; include `--group sam2` when syncing
an environment used for SAM2 exports. A fresh, uncached Python 3.12 uv
environment successfully exported SAM2 Tiny and both outputs passed the ONNX
checker. The optional `onnxsim` extra installed from a wheel on Python 3.12;
source builds on Python 3.11, 3.13, and 3.14 need further work. A Python 3.11
build with CMake 4.5 failed because bundled ONNX uses an older CMake policy.

### Dependency compatibility observations (2026-12-09)

- ONNX Runtime 1.32.0, NumPy 2.3.5, and the unchanged ONNX 1.20.1 passed the
  existing 14 tests on macOS ARM with Python 3.11, 3.12, 3.13, and 3.14.
- SAM2 Tiny exported successfully with both the previous and updated
  dependencies. The updated export passed the ONNX checker and a CPU
  mixed-prompt inference smoke test.
- On the same prior Tiny export and truck image, CPU outputs with Runtime
  1.24.2 / NumPy 1.26.4 and Runtime 1.32.0 / NumPy 2.3.5 did not meet
  `rtol=1e-4, atol=1e-4` for encoder features. Selected low-resolution mask IoU
  was 1.0 for the point prompt and 0.99335 for the box prompt; the selected
  mask index was unchanged. These are limited smoke checks, not a general
  equivalence guarantee.
- With Runtime 1.32.0 and CoreML MLProgram / CPUAndGPU, the Tiny encoder
  initialized and ran; CoreML reported 19 supported partitions. The dynamic
  decoder failed MLProgram session initialization with shape errors. Default
  provider configuration ran point and box inference with finite outputs;
  CoreML reported 70 encoder and 52 decoder supported partitions. Those
  capability counts do not prove which nodes executed on CoreML. Continue
  investigating placement and correctness.

## Implementation and validation checklist

### 1. Establish baseline exports and correctness

- [x] Export SAM2 Tiny and SAM2.1 Tiny using the existing FP32 exporter.
- [x] Inspect encoder and decoder input/output shapes, operators, and dynamic
  dimensions; verify each export with the ONNX checker.
- [x] Compare PyTorch and CPU ONNX encoder features, decoder logits, and scores.
- [x] Exercise foreground/background points, boxes, mixed prompts, different
  point counts, and both sample images.
- [x] Export and smoke-test Small, Base+, and Large for both model generations.
- [x] Record baseline correctness and performance results below, including
  failures and any existing differences.

### 2. Make execution placement explicit

- [x] Add explicit CPU and CoreML provider selection for SAM2, with independent
  encoder and decoder placement and a CLI option where appropriate.
- [x] Preserve existing default behavior unless an intentional change is agreed.
- [x] Configure and log provider options and requested/active providers; report
  unavailable or failed explicitly requested providers clearly.
- [x] Add tests for provider selection, component placement, and failures.
- [x] Profile executed nodes and CoreML partitions; distinguish CPU fallback
  inside a graph from provider initialization or session-level fallback.

`samexporter.sam2_onnx.create_session` is shared by inference and the
benchmark. With no device, it still requests every available provider and
keeps ONNX Runtime's session-level CPU retry. With an explicit device it
validates the provider and CoreML options, passes `enable_fallback=0` so a
failed provider raises instead of silently recreating the session on CPU, and
checks that the requested provider is active. Calling `disable_fallback()`
after construction would be too late: ONNX Runtime retries during construction
for `RuntimeError`/`ValueError` failures. Requested and active providers are
logged. The inference CLI adds `--encoder_device`, `--decoder_device`,
`--coreml_model_format`, and `--coreml_compute_units` for SAM2 and rejects them
for other variants. The benchmark records CoreML's reported partition and
supported-node counts and, in a separate profiling run, executed nodes per
provider; status `fallback` means a requested accelerator executed no nodes.

The three failure modes are now distinguished: an unavailable provider or a
provider initialization failure is an error; a partially supported graph shows
both CoreML and CPU executed nodes; session-level fallback cannot occur for an
explicit device. Profiled CoreML node counts equal CoreML's reported partition
count, because each partition executes as one fused node.

### 3. Measure and optimize

Optimizations from [sam3-to-onnx](https://github.com/jbadger3/sam3-to-onnx)
and whether each applies to SAM2, based on CoreML verbose `GetSupportedNodes`
logs for Tiny (MLProgram, ONNX Runtime 1.32):

| Reference technique | SAM2 finding | Experiment |
| --- | --- | --- |
| Rank-5 window partitioning (CoreML rejects rank > 5) | All 54 CPU encoder nodes are rank-6 Reshape/Transpose from Hiera `window_partition`/`window_unpartition` (45) and reshapes ORT fuses into them (9); these split the encoder into 19 partitions. | E1 |
| Fixed free dimensions, offline basic optimization, Gemm `transB=1` weights (load time) | Encoder input is already static; MLProgram encoder load is 34 s. ORT creates 51 Gemm nodes in the encoder at load time. | E2, E3 |
| Rotary `Neg` rewritten as `Mul` by -1 | Encoder has no `Neg`; decoder has one, in the point preamble. | D2 |
| Fusion-free FP16 conversion with FP32 I/O | Not yet measured. | E5 |
| Static decoder prompt slots | MLProgram decoder fails with dynamic point dims (error -7). With `num_labels=1`, `num_points=2` fixed by session free-dimension overrides it loads: 3 partitions, 326/335 nodes. SAM2 has no prompt attention mask, so padded slots are not equivalent; per-point-count sessions keep exact semantics. | D1 |
| Rewrites for unsupported ops | Remaining decoder CPU nodes: `Equal` (5), `Not`, `Expand`, `ScatterND` (2) in point embedding. | D2 |
| Explicit placement, no silent fallback, load timing | Done in step 2. | — |

Each experiment changes one thing and is measured with `benchmark.py` on
Tiny (truck point, `--compare-cpu`, 1 warmup, 3+ repetitions), recording
load time, warm component times, round trip, partitions, executed nodes, and
CPU-reference differences. Encoder experiments use CoreML encoder / CPU
decoder; decoder experiments use CPU encoder / CoreML decoder.

- [x] Investigate dynamic shapes and graph partitioning before changing exports.
- [x] E1: rank-5 Hiera window partitioning during export; target one encoder
  partition with no CPU nodes and bit-identical PyTorch outputs.
- [x] E2: offline ORT basic optimization with Gemm weights transposed to
  `transB=1`; measure MLProgram compile/load time.
- [x] E3: CoreML `ModelCacheDirectory`; measure first and cached load time.
- [x] E4: CoreML options: `MLComputeUnits` (`CPUAndGPU`, `ALL`,
  `CPUAndNeuralEngine`, `CPUOnly`), `SpecializationStrategy=FastPrediction`,
  and `AllowLowPrecisionAccumulationOnGPU`.
- [x] E5: fusion-free FP16 encoder (FP32 inputs/outputs) against the FP32
  reference; mask IoU >= 0.99 acceptance.
- [x] D1: static point count for CoreML decoder sessions (free-dimension
  overrides, one session per point count); measure per-count load and run time.
- [x] D2: rewrite decoder preamble ops (`ScatterND`, `Equal`/`Not`, `Neg`) if
  D1 shows the decoder is worth running on CoreML. Not pursued: profiled
  savings are well under 1 ms.
- [x] Apply only graph transformations that are relevant to measured SAM2
  bottlenecks and have correctness tests; expose retained ones in export.
  Rank-5 windows always; offline optimization by default
  (`--no_coreml_optimize`); FP16 via `--precision fp16`; CoreML encoder and
  CPU decoder are the default placement when CoreML is available.
- [x] Re-run the placement matrix (CPU/CPU, CoreML/CPU, CPU/CoreML,
  CoreML/CoreML) on all eight models with retained optimizations and record
  results.

### 4. Correctness, regression tests, and documentation

- [ ] Compare optimized exports against the baseline for features, mask logits,
  scores, selected masks, and thresholded masks; cover empty-mask cases.
- [ ] Use mask IoU >= 0.99 against FP32 as an initial FP16 acceptance target,
  and record per-case results and any deviations; establish numerical
  tolerances from the baseline rather than assuming exact equivalence.
- [ ] Add focused tests for graph transformations and prompt-count semantics.
- [ ] Add hardware-gated CoreML integration tests and CPU regression tests.
- [ ] Document provider configuration, export variants, known limitations,
  validation results, and reproducible benchmark commands.

## Benchmark protocol

Use the same inputs, prompts, versions, and machine settings when comparing
variants. Include both encoder and decoder timing as well as end-to-end
inference; distinguish preprocessing and postprocessing from ONNX Runtime
calls. Record:

- Model generation, size, precision, graph transformations, and prompt.
- Hardware, OS, ONNX Runtime version, provider options, and component placement.
- Session creation/compilation time, first inference, warmup count, repetition
  count, and warmed latency statistics.
- Provider-assigned executed-node counts and partition information, measured
  separately from timed runs. Provider assignment alone does not establish
  whether CoreML used the GPU or Neural Engine.
- Correctness against the CPU FP32 baseline, including mask IoU and relevant
  score/logit differences, and any failures or fallback.

Fresh-session timings are not necessarily cold-machine timings: note whether
provider or OS caches may have been reused. Record the benchmark command and
artifact location alongside each run.

## Benchmark results

### FP32 baseline (2026-12-09)

Apple M2 Pro, 32 GiB RAM, macOS 26.6.2, Python 3.12.16, ONNX Runtime 1.32.0,
ONNX 1.20.1, NumPy 2.3.5, PyTorch 2.10.0, two CPU threads. All eight model
pairs were exported with the existing exporter and all 16 graphs passed the
ONNX checker. Export emitted PyTorch tracer warnings. ONNX Runtime emitted a
shape-merge warning in each encoder and used a lenient merge.

The Tiny encoders take `[1, 3, 1024, 1024]` images; the observed features are
`[1, 32, 256, 256]`, `[1, 64, 128, 128]`, and `[1, 256, 64, 64]`. Decoder
point batch/count axes and mask batch axes are dynamic; graph output dimensions
are largely symbolic. Each Tiny encoder has 2,720 graph nodes / 35 operator
types, and each decoder has 1,314 / 38. Complete graph I/O and operator
histograms for every pair are in the ignored JSON results.

Both Tiny generations matched the CPU PyTorch export wrappers for truck and
plants foreground points, boxes, mixed background-point/box prompts and two
foreground points, plus a truck background-only point. With `rtol=atol=0.001`,
all feature arrays, low-resolution mask logits and scores passed, all selected
indices matched, and selected binary-mask IoU was 1.0 for every case. Across
the seven-case matrices, maximum absolute errors were:

| Model | Features 0 / 1 / 2 | Mask logits | Scores |
| --- | --- | ---: | ---: |
| SAM2 Tiny | 1.17e-6 / 5.25e-6 / 1.57e-5 | 1.64e-4 | 9.60e-6 |
| SAM2.1 Tiny | 1.28e-6 / 5.01e-6 / 1.17e-5 | 1.58e-4 | 2.15e-6 |

This compares identical production preprocessing and export wrappers, not
segmentation ground truth or the complete upstream predictor. Point coordinates
currently follow the production integer-scaling behavior. The score selects
the low-resolution mask; binary IoU thresholds its logits at zero.

The following are CPU/CPU truck foreground-point round trips, including
preprocessing and selected-mask resize, but excluding image file loading.
`load` is encoder + decoder session creation; first run is the first case in a
fresh process, not a cold machine. Tiny warm means are three repetitions after
one warmup; larger-model smoke means are one repetition after one warmup, so
they are indicative only.

| Model | Load encoder / decoder (ms) | First (ms) | Warm mean (ms) | Status |
| --- | ---: | ---: | ---: | --- |
| SAM2 Tiny | 582 / 52 | 2,130 | 2,042 | PyTorch comparison passed |
| SAM2 Small | 604 / 49 | 2,500 | 2,488 | CPU smoke passed |
| SAM2 Base+ | 759 / 51 | 4,424 | 4,360 | CPU smoke passed |
| SAM2 Large | 1,208 / 51 | 11,401 | 11,334 | CPU smoke passed |
| SAM2.1 Tiny | 602 / 52 | 2,089 | 2,047 | PyTorch comparison passed |
| SAM2.1 Small | 624 / 50 | 2,462 | 2,462 | CPU smoke passed |
| SAM2.1 Base+ | 735 / 50 | 4,404 | 4,421 | CPU smoke passed |
| SAM2.1 Large | 1,202 / 50 | 11,386 | 11,410 | CPU smoke passed |

The Tiny CPU profile recorded 438 encoder and 524 decoder executed nodes
assigned to CPU. Profile counts refer to optimized runtime nodes, including
fused nodes, not the original ONNX graph node count.

### Initial CoreML observations (2026-12-09)

Same machine, Tiny, truck foreground point, NeuralNetwork format,
`CPUAndGPU`, one warmup and three repetitions. These are exploratory
measurements, not optimized variants. Results and complete commands are saved
under ignored `benchmarks/coreml-sam2-tiny-*.json`.

| Encoder / decoder | Load encoder / decoder (ms) | First (ms) | Warm mean (ms) | Result vs CPU |
| --- | ---: | ---: | ---: | --- |
| CoreML / CPU | 2,257 / 50 | 3,566 | 3,928 | Selected index and mask IoU matched (1.0); strict feature/logit tolerance failed |
| CPU / CoreML | 524 / 367 | 2,283 | 2,174 | Selected index and mask IoU matched (1.0); strict logit tolerance failed |

The separate profile recorded 70 CoreML and 119 CPU encoder nodes for the
first placement, and 52 CoreML and 246 CPU decoder nodes for the second.
These counts confirm executed provider assignments, not GPU vs CPU vs Neural
Engine use within CoreML. CoreML/CPU maximum feature and logit differences
were 0.00880 and 0.06971; CPU/CoreML maximum logit difference was 0.03603.
These runs are marked `incorrect` because the initial strict elementwise
baseline tolerance failed, despite the matching thresholded mask. Do not treat
them as validated optimizations.

With the same decoder and MLProgram / CPUAndGPU, session initialization failed
to build a CoreML execution plan (error -7); runtime diagnostics reported
invalid inferred ranks and unbounded dimensions. The failure is recorded in
`benchmarks/coreml-sam2-tiny-mlprogram-decoder.json`. This confirms that
provider availability alone is not sufficient. No full placement or prompt
matrix has yet been evaluated.

The commands, file hashes, individual timing samples, full numerical results,
environment and provider assignments are recorded in the ignored benchmark
JSON files. The Tiny matrices are
`benchmarks/baseline-sam2_hiera_tiny-matrix.json` and
`benchmarks/baseline-sam2.1_hiera_tiny-matrix.json`; background-only results
and larger-model smoke results have corresponding `baseline-*` names. These
local results are not committed; the summary above is retained in this file.

### Step 2 placement verification (2026-12-09)

Same machine and software as the FP32 baseline. SAM2 Tiny, truck foreground
point, two threads, one warmup and three repetitions, `CPUAndGPU` compute
units, compared with CPU ONNX at `rtol=atol=0.001`. Times are milliseconds;
round trip includes preprocessing and decoder input preparation but excludes
mask selection/resize and image loading. These runs verify explicit placement
and partition reporting; they are not yet the step 3 performance matrix.

| Encoder / decoder | Format | Load encoder / decoder | Encoder | Decoder | Round trip | CoreML partitions (supported / graph nodes) | Executed nodes CoreML / CPU | vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| CPU / CPU | — | 523 / 59 | 1,971 | 42 | 2,028 | — | enc 0 / 438, dec 0 / 524 | Reference |
| CoreML / CPU | MLProgram | 34,219 / 49 | **183** | 35 | **233** | enc 19 (458 / 512) | enc 19 / 54 | **Passed**; max feature 1.26e-5, logits 1.20e-4, IoU 1.0 |
| CPU / CoreML | MLProgram | — | — | — | — | — | — | Decoder initialization failed (CoreML error -7) |
| CoreML / CPU | NeuralNetwork | 1,890 / 50 | 3,782 | 49 | 3,851 | enc 70 (393 / 512) | enc 70 / 119 | Strict tolerance failed; max feature 8.80e-3, logits 0.0697, IoU 1.0 |
| CPU / CoreML | NeuralNetwork | 540 / 351 | 2,042 | 77 | 2,133 | dec 52 (306 / 552) | dec 52 / 246 | Strict tolerance failed; logits 0.0360, IoU 1.0 |
| CoreML / CoreML | NeuralNetwork | 1,848 / 324 | 1,734 | 82 | 1,831 | enc 70, dec 52 | enc 70 / 119, dec 52 / 246 | Strict tolerance failed; logits 0.0792, IoU 0.998 |

Observations to carry into step 3:

- The MLProgram encoder is the most promising placement: about 10.8x faster
  than the CPU encoder and within the strict CPU tolerance. Its 34 s session
  creation is CoreML compilation; evaluate CoreML model caching before treating
  load time as representative.
- NeuralNetwork splits the encoder into 70 partitions with 119 CPU nodes, and
  timings varied substantially between runs (encoder 1,734 vs 3,782 ms).
- The decoder is small (about 35-42 ms on CPU); NeuralNetwork CoreML made it
  slower, and MLProgram cannot yet initialize it because of dynamic shapes.
- Selected masks matched in every successful run, but NeuralNetwork numerical
  differences exceed the strict baseline tolerance.

Results are in ignored `benchmarks/step2-sam2-tiny-*.json`.

### Step 3 Tiny optimization experiments (2026-12-09)

Same machine and software as above; SAM2 Tiny; two threads; one warmup; five
repetitions unless noted; medians in milliseconds. Correctness compares the
variant on its placement with the **original** export on CPU at
`rtol=atol=0.001`. Prototype models were built in a scratch directory with
`samexporter/sam2_graph_transforms.py`; results are in ignored
`benchmarks/step3-*.json`.

Encoder experiments (CoreML MLProgram encoder, CPU decoder, truck point):

| Variant | Compute units | Encoder load | Encoder | Round trip | CoreML partitions / CPU nodes | vs original CPU |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Original (step 2) | CPUAndGPU | 34,219 | 169 | 219 | 19 / 54 | Passed |
| E1 rank-5 windows | CPUAndGPU | 32,527 | 145 | 198 | 1 / 0 | Passed |
| E2 = E1 + offline basic optimization + Gemm `transB=1` | CPUAndGPU | **774** | **144** | 201 | 1 / 0 | Passed |
| E2 | ALL | 912 | 145 | 198 | 1 / 0 | Passed |
| E2 | CPUAndNeuralEngine | 743 | 513 | 581 | 1 / 0 | Passed |
| E2 | CPUOnly | 674 | 453 | 510 | 1 / 0 | Passed |
| E2 + `SpecializationStrategy=FastPrediction` | CPUAndGPU | 845 | 147 | 199 | 1 / 0 | Passed |
| E2 + `AllowLowPrecisionAccumulationOnGPU=1` | CPUAndGPU | 769 | 144 | 201 | 1 / 0 | Passed |
| E1 on CPU EP | — | 552 | 2,047 | 2,097 | — | Bit-identical |
| E2 on CPU EP | — | 80 | 2,055 | 2,105 | — | Bit-identical |

- **E1:** Hiera's rank-6 window partitioning was the only reason for CPU
  fallback. Replacing it with an equivalent rank-5 layout (PyTorch outputs
  bit-identical) gives a single CoreML partition and a 14% faster encoder.
- **E2:** transposed Gemm weights cut MLProgram encoder load from 33 s to
  0.7-0.8 s. An ablation with the offline basic optimization but without the
  transpose still loaded in 33 s, so the weight layout is the cause. The
  optimized FP32 file is 134 MB instead of 109 MB (constant folding), and CPU
  results are unchanged.
- **E3 (`ModelCacheDirectory`, separate processes):** the original encoder
  loaded in 34.0 s, then 8.8 s from cache (549 MB cache); E2 loaded in 0.74 s,
  then 0.13 s (256 MB cache). ONNX Runtime keys the cache by a hash rather than
  model content, so replacing a model at the same path could reuse stale
  entries; keep it opt-in.
- **E4:** `CPUAndGPU` and `ALL` are equivalent for FP32; FastPrediction and
  low-precision GPU accumulation had no effect. `CPUAndNeuralEngine` matches
  `CPUOnly` numerically, indicating FP32 does not run on the Neural Engine.
  CoreML's CPU path is still 4.5x faster than the ONNX Runtime CPU EP.

E5 FP16 encoder (E2 converted with fusion-free FP16 and FP32 I/O; 8 cases: the
7 baseline cases plus truck background point; three repetitions; mean of
per-case medians):

| Encoder | Compute units | Encoder load | Encoder | Round trip | Strict pass | Max feature / logit / score diff | Mask index mismatches | Minimum mask IoU |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| E2 FP32 | CPUAndGPU | 783 | 141 | 194 | 8/8 | 1.26e-5 / 1.20e-4 / 2.09e-6 | 0 | 1.0000 |
| **E5 FP16** | **CPUAndGPU** | 544 | **110** | **164** | 0/8 | 9.91e-3 / 8.33e-2 / 3.67e-3 | 0 | **0.9972** |
| E5 FP16 + low-precision accumulation | CPUAndGPU | 536 | 111 | 166 | 0/8 | Same as above | 0 | 0.9972 |
| E5 FP16 | ALL | 1,560 | 222 | 279 | 0/8 | 1.40e-2 / 0.114 / 4.24e-3 | 0 | 0.9908 |
| E5 FP16 | CPUAndNeuralEngine | 5,074 | 195 | 246 | 0/8 | 4.54e-2 / 0.262 / 6.90e-3 | 0 | 0.9862 |

FP16 on the GPU is 22% faster than FP32, halves the file size, and meets the
mask IoU >= 0.99 target. The Neural Engine path is slower than the GPU and
misses the IoU target; `ALL` is slower than `CPUAndGPU`.

D1 static-point decoders (`num_labels=1`, `num_points=N` fixed with free
dimension overrides, then offline optimization and Gemm transpose; E2 FP32
encoder on CoreML; three repetitions; mean of per-case medians):

| N (cases) | Decoder | Decoder load | Decoder | Round trip | CoreML partitions / CPU nodes | vs original CPU |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 (truck point, truck background, plants point) | Original, CPU | 51 | 38.8 | 195 | — | 3/3 passed |
| 1 | Static, CPU | 29 | 40.7 | 196 | — | 3/3 passed |
| 1 | **Static, CoreML** | 388 | **8.4** | **165** | 3 / 9 | 3/3 passed |
| 2 (truck box, plants box, plants prompt 2) | Original, CPU | 50 | 40.8 | 196 | — | 3/3 passed |
| 2 | **Static, CoreML** | 378 | **8.5** | **163** | 3 / 9 | 3/3 passed |
| 3 (truck prompt, plants prompt 1) | Original, CPU | 53 | 41.6 | 196 | — | 2/2 passed |
| 3 | **Static, CoreML** | 388 | **7.9** | **169** | 3 / 9 | 2/2 passed |

- A static point count makes the MLProgram decoder compile and run about 5x
  faster than CPU within the strict tolerance. Semantics are exact because
  each point count has its own graph; no padding tokens are added.
- Free-dimension overrides on the original dynamic decoder also work but load
  in 4.3 s because Gemm weights are not transposed. Building the optimized
  static model in memory takes about 90 ms plus about 400 ms CoreML load per new
  point count, so production can create and cache decoder sessions per point
  count from the existing decoder file.
- D2 was not pursued: profiling the static CoreML decoder shows the 9 CPU nodes
  (`Equal`, `Not`, `Expand`, `ScatterND`) take about 40 us in total and the
  smallest CoreML partition about 0.2 ms, so a rewrite could save well under 1 ms.

### Step 3 SAM2 cross-model prototype matrix (2026-12-09)

Prototype E2/E5 encoders with the D1 N=1 decoder for the four SAM2 models
(3 N=1 cases: truck point, truck background point, plants point; three
repetitions; mean of per-case medians, ms). "Baseline" is the original export;
the comparison reference is always the original export on CPU. The SAM2.1
prototype runs were skipped because the final matrix below covers all eight
re-exported models.

| Model | Configuration | Encoder load | Encoder | Decoder | Round trip | Strict pass | Minimum mask IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiny | Baseline CPU / CPU | 552 | 2,088 | 35.9 | 2,140 | 3/3 | 1.0000 |
| Tiny | Baseline CoreML / CPU | 35,432 | 174 | 35.8 | 226 | 3/3 | 1.0000 |
| Tiny | E2 CoreML / D1 CoreML | 744 | 141 | 8.6 | 165 | 3/3 | 1.0000 |
| Tiny | E5 FP16 CoreML / D1 CoreML | 515 | 110 | 8.1 | 133 | 0/3 | 0.9994 |
| Tiny | E2 CPU / D1 CPU | 80 | 1,981 | 32.8 | 2,028 | 3/3 | 1.0000 |
| Small | Baseline CPU / CPU | 601 | 2,395 | 34.1 | 2,445 | 3/3 | 1.0000 |
| Small | Baseline CoreML / CPU | 42,789 | 197 | 33.9 | 246 | 3/3 | 1.0000 |
| Small | E2 CoreML / D1 CoreML | 913 | 161 | 8.1 | 186 | 3/3 | 1.0000 |
| Small | E5 FP16 CoreML / D1 CoreML | 652 | 123 | 9.3 | 148 | 0/3 | 0.9973 |
| Small | E2 CPU / D1 CPU | 94 | 2,391 | 33.2 | 2,440 | 3/3 | 1.0000 |
| Base+ | Baseline CPU / CPU | 751 | 4,292 | 33.9 | 4,341 | 3/3 | 1.0000 |
| Base+ | Baseline CoreML / CPU | 86,175 | 729 | 34.1 | 777 | 3/3 | 0.9993 |
| Base+ | E2 CoreML / D1 CoreML | 1,709 | 295 | 8.4 | 319 | 3/3 | 1.0000 |
| Base+ | E5 FP16 CoreML / D1 CoreML | 1,571 | 231 | 8.1 | 254 | 0/3 | 0.9999 |
| Base+ | E2 CPU / D1 CPU | 163 | 4,216 | 32.3 | 4,263 | 3/3 | 1.0000 |
| Large | Baseline CPU / CPU | 1,177 | 11,220 | 33.8 | 11,269 | 3/3 | 1.0000 |
| Large | Baseline CoreML / CPU | 256,737 | 4,684 | 35.8 | 4,735 | 3/3 | 1.0000 |
| Large | E2 CoreML / D1 CoreML | 3,659 | 653 | 11.4 | 688 | 3/3 | 1.0000 |
| Large | E5 FP16 CoreML / D1 CoreML | 2,484 | 552 | 8.4 | 581 | 0/3 | 0.9994 |
| Large | E2 CPU / D1 CPU | 452 | 11,789 | 35.0 | 11,840 | 3/3 | 1.0000 |

- The E1+E2 encoder runs as a single CoreML partition with no CPU nodes for
  every size. Compared with the baseline CoreML export, it loads 47-70x faster
  and the encoder runs 1.2x (Tiny/Small), 2.5x (Base+), and 7.2x (Large) faster.
  The baseline Base+/Large exports lose much of their CoreML benefit to 43/91
  CoreML partitions with CPU fallback between them.
- Against CPU, the optimized FP32 encoder on CoreML is 15x (Tiny/Small and
  Base+) to 17x (Large) faster, within the strict tolerance.
- FP16 is a further 15-25% faster on the GPU and meets the IoU >= 0.99 target
  for every model, but never the strict tolerance.
- The truck background point (one negative point) produces all-zero CPU
  scores, so the selected mask is an arbitrary tie. The benchmark now accepts
  tied reference scores (within tolerance) and compares the tied mask; Base+
  E2 was re-run with this rule.

### Step 3 integration decisions (2026-12-09)

- Rank-5 Hiera windows (E1) are always used by `export_sam2`.
- Offline basic optimization with Gemm transpose (E2) is applied to the encoder
  by default; `--no_coreml_optimize` skips it.
- FP16 (E5) is opt-in through `--precision fp16` (encoder only); FP32 remains
  the default.
- When CoreML is available, `SegmentAnything2ONNX` places an unspecified
  encoder on CoreML (`MLProgram`, `CPUAndGPU`) and an unspecified decoder on
  CPU. Components explicitly placed on CoreML get the same option defaults.
  Without CoreML, unspecified devices still request all available providers.
- The decoder stays dynamic and runs on CPU by default. Per-point-count static
  CoreML decoder sessions (D1) are not integrated: they save about 30 ms per
  decode but need a ~0.5 s session build for each new point count.
- `ModelCacheDirectory` (E3) stays an opt-in provider option; with the
  optimized encoder, uncached load is already about 1 s.

### Step 3 final placement matrix, re-exported models (2026-12-09)

All eight models were re-exported with `convert_all_meta_sam2.sh` using the
integrated exporter (rank-5 windows plus default CoreML optimization, FP32).
The new Tiny encoder is byte-identical to the E2 prototype. Each placement used
3 N=1 cases (truck point, truck background point, plants point), three
repetitions, and the mean of per-case medians in ms. Results were compared with
the previous (baseline) exports on CPU. CoreML uses `MLProgram` with `CPUAndGPU`.

| Model | Placement (encoder / decoder) | Encoder load | Encoder | Decoder | Round trip | Strict pass | Minimum mask IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SAM2 Tiny | CPU / CPU | 96 | 1,918 | 33.1 | 1,966 | 3/3 | 1.0000 |
| SAM2 Tiny | **CoreML / CPU (default)** | 734 | **141** | 39.4 | **194** | 3/3 | 1.0000 |
| SAM2 Small | CPU / CPU | 87 | 2,450 | 34.1 | 2,499 | 3/3 | 1.0000 |
| SAM2 Small | **CoreML / CPU (default)** | 1,036 | **163** | 46.4 | **225** | 3/3 | 1.0000 |
| SAM2 Base+ | CPU / CPU | 157 | 4,307 | 34.4 | 4,356 | 3/3 | 1.0000 |
| SAM2 Base+ | **CoreML / CPU (default)** | 1,507 | **293** | 52.3 | **360** | 3/3 | 0.9993 |
| SAM2 Large | CPU / CPU | 485 | 11,770 | 35.7 | 11,824 | 3/3 | 1.0000 |
| SAM2 Large | **CoreML / CPU (default)** | 3,885 | **681** | 39.5 | **737** | 3/3 | 1.0000 |
| SAM2.1 Tiny | CPU / CPU | 77 | 2,079 | 35.1 | 2,129 | 3/3 | 1.0000 |
| SAM2.1 Tiny | **CoreML / CPU (default)** | 1,168 | **146** | 36.5 | **198** | 3/3 | 1.0000 |
| SAM2.1 Small | CPU / CPU | 91 | 2,433 | 34.6 | 2,484 | 3/3 | 1.0000 |
| SAM2.1 Small | **CoreML / CPU (default)** | 960 | **165** | 40.3 | **219** | 3/3 | 1.0000 |
| SAM2.1 Base+ | CPU / CPU | 168 | 4,410 | 34.6 | 4,459 | 3/3 | 1.0000 |
| SAM2.1 Base+ | **CoreML / CPU (default)** | 1,516 | **287** | 40.0 | **342** | 3/3 | 1.0000 |
| SAM2.1 Large | CPU / CPU | 475 | 11,593 | 34.8 | 11,643 | 3/3 | 1.0000 |
| SAM2.1 Large | **CoreML / CPU (default)** | 4,048 | **693** | 37.4 | **751** | 3/3 | 1.0000 |

- CPU / CPU outputs are bit-identical to the baseline exports for every model;
  CPU encoder load is 2.4-7x faster (for example, Tiny 552 to 96 ms and Large
  1,177 to 485 ms) because ONNX Runtime no longer optimizes the graph at load.
- The default CoreML / CPU placement runs the encoder as one CoreML partition
  with no CPU nodes on all eight models and passes the strict comparison. The
  encoder is 14-17x faster than CPU, and CoreML encoder load drops from 35-257 s
  for the baseline exports to 0.7-4.0 s.
- CPU / CoreML and CoreML / CoreML fail for all eight models, as in the
  baseline: the dynamic decoder fails to build an `MLProgram` execution plan
  (error code -7). This is expected; the decoder defaults to CPU.
- Decoder timings on CPU vary between runs (33-52 ms); the decoder model and its
  placement are unchanged from the baseline.

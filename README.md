# Kalanos Tracking

### Put dataset evidence beside your training curves.

A lightweight bridge from a **saved Kalanos assessment** to an existing **Weights & Biases, MLflow, Trackio or TensorBoard run**. For robotics engineers preparing imitation-learning experiments, it answers a question a loss curve cannot: **what did we actually check about the data used for this run?**

[Quickstart](#start-in-three-steps) · [W&B](#weights--biases) · [MLflow](#mlflow) · [Trackio](#trackio) · [TensorBoard](#tensorboard) · [Private setups](#your-data-your-tracking-destination) · [Integration guide](https://github.com/KalanosAI/kalanos-tracking/blob/main/docs/INTEGRATION.md) · [Kalanos](https://kalanos.ai/) · [Browse public dataset audits](https://hub.kalanos.ai/)

```mermaid
flowchart LR
    A[Your robotics dataset] --> B[Kalanos grader]
    B --> C[audit.json]
    C --> D[Kalanos Tracking]
    D --> E[Existing W&B run]
    D --> F[Existing MLflow run]
    D --> H[Existing Trackio run]
    D --> I[Existing TensorBoard writer]
    G[Your trainer] --> E
    G --> F
```

**Separate package. No grader modifications. No MCP. No automatic grading or training.**

> **Alpha release:** `pip install kalanos-tracking`. See [validation](VALIDATION.md) for exactly what was tested.

## LeRobot v3 quickstart: local audit to W&B

For an existing local LeRobot v3 export at `./dataset` (Python 3.10+), grade once and inspect the audit summary in a local W&B run:

```bash
python -m pip install "kalanos[video]==0.11.0" "kalanos-tracking[wandb]==0.2.5"
kalanos grade ./dataset --profile vision-imitation-v1 --tier full --report audit.json
python -c 'import wandb; from kalanos_tracking import load_assessment, log_to_wandb; a = load_assessment("audit.json"); run = wandb.init(project="robot-learning", mode="offline"); print(log_to_wandb(a, run=run, slot="train_data", strict=True).status); run.finish()'
```

This example logs to a standalone offline W&B run; in your own training script, pass the existing run instead. A nonzero grade exit may still produce an audit; inspect the verdict and coverage before proceeding. Logging cannot override the grade. Tracking 0.2.5 accepts Grader 0.10.3–0.11.0, not later Grader versions. See [W&B](#weights--biases), [MLflow](#mlflow), [Trackio](#trackio) and [TensorBoard](#tensorboard) examples below for the actual tracker helpers.

**Video scan vs. camera synchronization:** With the video dependencies and the full vision audit, Grader examines each readable color camera stream within its recorded episode boundaries for eligible checks such as repeated frames during action motion, still scenes, sharpness, exposure and video-frame counts against recorded timestamps. Missing or unassessable evidence remains explicit. These findings are replay cues, not camera-hardware diagnoses or proof of synchronized capture. The cross-camera `camera_sync_skew_ms` metric compares file/recorded timestamp offsets only on eligible one-file-per-episode layouts; it is not applicable to LeRobot v3 shared MP4 segments and does not establish physical capture synchronization. Tracking logs saved audit summary, coverage and provenance, not the video frames or a separate synchronization analysis. See the [Grader 0.11.0 metric definitions](https://github.com/KalanosAI/kalanos/blob/v0.11.0/docs/METRICS.md).

## Make experiments easier to understand

| Question | What appears with your experiment |
|---|---|
| What assessment did we use? | Report SHA-256, grader version, assessment run ID and available source revision/digest. |
| How many episodes need attention? | Separate pass, review, blocked and unknown counts. |
| Is the readiness score established? | Recorded score only when defined, plus an explicit `readiness_defined` flag. |
| What was the assessment scope? | Requirements/policy identifiers, tier, completion and sufficiency status. |
| Can I inspect the evidence later? | Optional summary artifact or explicitly selected full original report. |

A descriptive score is **not** training readiness. Readiness is relative to recorded requirements, and neither is a measured prediction of policy success. A parent dataset's report does not automatically describe a filtered training subset.

## Start in three steps

**Requirements:** Python 3.10+, a local Kalanos report and an existing tracker run.

### 1. Install

Choose the tracker used by your training script:

```bash
python -m pip install 'kalanos-tracking[wandb]'       # W&B only
# or
python -m pip install 'kalanos-tracking[mlflow]'      # MLflow only
# or
python -m pip install 'kalanos-tracking[trackio]'     # Trackio only
# or
python -m pip install 'kalanos-tracking[tensorboard]' # TensorBoard; use your existing PyTorch writer
# or
python -m pip install 'kalanos-tracking[wandb,mlflow,trackio,tensorboard]'
```

To run the examples or the tests, install from a checkout instead: clone this repository and replace `kalanos-tracking` with `.` in the commands above (for example `python -m pip install '.[mlflow,smoke]'`).

The adapter requires `kalanos>=0.10.3,<=0.11.0`, including report schema 8.4.0 from Kalanos 0.11.0. Unknown schemas are rejected. Tracker dependencies are optional. Use an isolated environment compatible with your trainer; freeze resolved versions for production.

### 2. Grade once, then reuse the report

```bash
kalanos grade ./dataset --report audit.json
```

This command can return a nonzero status when the dataset fails the configured gate. A report may still exist: logging that report does **not** override the grader's outcome. Run grading in your existing data-preparation or CI workflow; do not grade every training batch.

### 3. Attach it to your training run

#### Weights & Biases

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KalanosAI/kalanos-tracking/blob/main/notebooks/kalanos_wandb_preflight.ipynb)

Grade a small LeRobot dataset, inspect the episode decisions, and see the audit beside a CPU training curve. The notebook defaults to offline mode and needs no W&B account to run that way. See the [notebook guide](notebooks/wandb-preflight-README.md) for the hosted option and data-sharing details.

```python
import wandb
from kalanos_tracking import load_assessment, log_to_wandb

assessment = load_assessment("audit.json")
with wandb.init(project="robot-learning") as run:
    result = log_to_wandb(assessment, run=run, slot="train_data")
    print(result.status)  # logged | already_logged | error
    # Your existing training loop continues here.
```

If your trainer already initializes W&B, pass **that run object**. Do not create a second run just for Kalanos. The helper writes static run-summary fields, not training history, and never advances W&B's training-step counter.

#### MLflow

```python
import mlflow
from kalanos_tracking import load_assessment, log_to_mlflow

assessment = load_assessment("audit.json")
with mlflow.start_run() as run:
    result = log_to_mlflow(assessment, run_id=run.info.run_id,
                          slot="train_data", artifact="summary")
    print(result.status)
    # Your existing training loop continues here.
```

For an already-running experiment, pass its run ID and optionally your configured `MlflowClient`. The helper never starts or ends a run, changes the active run, or changes your tracking URI. Assessment metrics are logged at MLflow's default step 0 in their own namespace.

To attach the verdict to the dataset record itself, also call `log_dataset_input(assessment, dataset=..., run_id=...)` with an MLflow dataset (for example from `mlflow.data.from_pandas`). It writes compact `kalanos.*` input tags (descriptive score, episode counts, report SHA-256, grader version) through `log_input`, which is experimental in MLflow. An undefined readiness score is recorded as `undefined`, never `0`. Call it **before** your own `mlflow.log_input` for the same dataset: MLflow keeps the first record of an identical input, so the helper returns `error` (or raises with `strict=True`) instead of reporting `logged` when the tags could not be attached. Use a different `slot` for each distinct dataset input; reusing a slot with another dataset or context raises `ValueError`. A different slot does not force MLflow to store the same dataset twice with different contexts. The helper verifies the requested tags and context before returning success, including on retries. A 0.2.0 slot marker is upgraded only if the stored input already matches. See `examples/mlflow_dataset_input.py`.

**Prefer to use plain MLflow?** The [upstream Dataset Tracking example](https://github.com/mlflow/mlflow/blob/d55bc5c22d7acc5ee3a8f6650ff858c720529253/docs/docs/classic-ml/dataset/index.mdx#L246-L278) shows how to attach audit tags to training and validation dataset inputs and read them back through the API. Use `kalanos-tracking` to log a saved Kalanos report without mapping the fields yourself. ([Upstream contribution #28296](https://github.com/mlflow/mlflow/pull/28296))

#### Trackio

```python
import trackio
from kalanos_tracking import load_assessment, log_to_trackio

run = trackio.init(project="robot-learning")  # or your trainer's existing run
result = log_to_trackio(load_assessment("audit.json"), run=run,
                       step=0, slot="train_data", artifact="summary")
# Start training at the next chosen step; this call advances Trackio's counter.
# The caller finishes/flushes its run normally.
```

This is one history entry, not W&B-style static summary. `logged` means submitted to Trackio's SDK: it queues writes and can convert internal failures into warnings. Verify persistence after your run finishes. Check `TRACKIO_SPACE_ID` / `TRACKIO_SERVER_URL` and your init arguments before assuming data stays local.

#### TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter
from kalanos_tracking import load_assessment, log_to_tensorboard

with SummaryWriter("runs/robot-learning") as writer:
    result = log_to_tensorboard(load_assessment("audit.json"), writer=writer,
                               step=0, slot="train_data")
    # Your training loop writes to the same writer.
```

Use your existing PyTorch installation; the `tensorboard` extra does **not** install PyTorch. A compatible `tensorboardX.SummaryWriter` can also be supplied. Metadata and coverage appear in TensorBoard's Text panel.

For an optional local report copy, pass `artifact="summary"` or `"full"` **and** `report_dir="reports"`. Files are placed under `<report_dir>/<slot>/<report-sha256>/`. This is a sidecar export, not an uploaded or clickable TensorBoard artifact. The caller flushes/closes the writer.

## What you will see in your run

With `slot="train_data"`, look for `kalanos/train_data/` in the same run as your training metrics:

| Backend | Example location and content |
|---|---|
| W&B | Run summary: `kalanos/train_data/episodes_review`; optional report under the run's Artifacts. These static fields are not added to training history automatically. |
| MLflow | Run metrics: `kalanos/train_data/episodes_review`; provenance in tags; optional files under `kalanos/train_data` in Artifacts. |
| Trackio | Run history at your chosen step: `kalanos/train_data/episodes_review`, plus the Markdown `kalanos/train_data/assessment` entry; optional report artifact. |
| TensorBoard | Scalars: `kalanos/train_data/episodes_review`; Text: `kalanos/train_data/assessment`. Optional report copies remain local sidecars. |

The `readiness_score` field appears only when the report defines it. These are field-name examples,
not fabricated assessment results or a promise that dataset scores predict training performance.

## Choose what to send

| `artifact` | What the helper sends |
|---|---|
| `"none"` (default) | Allowlisted numeric metrics and metadata only. |
| `"summary"` | Above, plus `summary.json` with structured coverage counts. |
| `"full"` | Above, plus the **original report bytes** as `audit.json`. Explicit opt-in. TensorBoard writes local sidecars only. |

```python
result = log_to_wandb(assessment, run=run, artifact="summary")
```

Metrics appear under `kalanos/<slot>/…`, for example:

```text
kalanos/train_data/descriptive_score
kalanos/train_data/readiness_score       # absent if undefined, never fabricated as 0
kalanos/train_data/episodes_pass
kalanos/train_data/episodes_review
kalanos/train_data/episodes_blocked
kalanos/train_data/episodes_unknown
kalanos/train_data/confirmed_eligible_share
```

Unknown readiness remains explicitly marked in metadata. Coverage uses recorded units and denominators, not a synthetic aggregate percentage. Missing coverage remains missing. Summary artifacts omit free-form reasons, source paths, task text, episode details and embedded previews. Inspect the local `assessment.summary` before logging; **scope identifiers and source revision/digest are still metadata you are choosing to share**.

## Your data, your tracking destination

- Use `wandb.init(..., mode="offline")` for offline W&B logging. The user owns any later sync.
- Configure your team's MLflow server or local store normally; the adapter does not choose a hosted destination.
- No dataset files are uploaded by the adapter. Full reports **can contain private data**, including local paths, instructions, diagnostics and previews. Review before using `artifact="full"`.
- Existing tracker SDKs may independently collect their normal telemetry/configuration. These helpers do not turn those SDK features off or guarantee zero network traffic.
- No token handling, public Hub publication, report retrieval or credentials are added.

## Fits your existing robotics pipeline

**LeRobot:** call the helper after your trainer creates its experiment run, before the first optimization step. Use the report for the exact data revision and episode selection you train on; this package records report provenance but does not independently verify your training dataset.

**Microsoft Physical AI Toolchain:** its LeRobot wrapper already initializes MLflow and logs dataset lineage. Add `log_to_mlflow(...)` after run initialization and before launching training. See the [recipe](docs/INTEGRATION.md#microsoft-physical-ai-toolchain). This is a proposed integration point, not a Microsoft-endorsed integration or an upstream patch.

### GitHub Actions CI gate

Once the LeRobot v3 export is present locally on the runner, use the [Kalanos Action v1.0.1](https://github.com/KalanosAI/kalanos-action/tree/v1.0.1) as a workflow step:

```yaml
- name: Grade local LeRobot v3 dataset
  id: audit
  uses: KalanosAI/kalanos-action@v1.0.1
  with:
    path: ./dataset
    version: '0.11.0'
    extras: video
    profile: vision-imitation-v1
    tier: full
    fail-on: blocked,review,unknown
```

The example uses a strict gate; choose statuses appropriate for your assessment policy. Preserve the grading step's exit status, and use the local `steps.audit.outputs.report-path` to locate the saved JSON for your training run. The Action does not upload reports automatically. Copy or retain the report explicitly only where dataset privacy permits, and log it to your chosen tracker after its run is initialized.

## Predictable behavior, explicit limits

- The authoritative Kalanos loader decodes compact reports, resolves reason tables and validates report consistency. Legacy 6.x reports are rejected; regrade rather than invent missing decisions.
- For W&B/MLflow, repeated successful calls with the same report and artifact option in one run/slot are skipped. A different report in the same slot is rejected; choose another slot to avoid stale metrics. Use one writer per slot.
- SDK exceptions caught by the helper return `LoggingResult(status="error", error_type=...)` by default; pass `strict=True` to raise. Check the result. Parsing/configuration/slot conflicts raise directly. A logging failure is not a grader failure.
- Tracker writes are **not transactional**. Partial failures may leave some metrics written; retries may duplicate MLflow metric history or artifact versions. W&B may queue writes: `logged` means the SDK accepted the operation, not that a remote service has durably acknowledged it. Finish/flush the caller's run normally.
- No report comparisons, dataset merges, readiness recalculation, UI dashboards or model-performance claims.

### Backend differences matter

| Backend | Assessment display | Report attachment | Step behavior |
|---|---|---|---|
| W&B | Static summary fields | Optional artifact | Does not advance training history |
| MLflow | Metrics and tags | Optional artifact | Assessment metrics at step 0 |
| Trackio | One history entry + Markdown | Optional artifact | **Advances next-step counter**; caller supplies step |
| TensorBoard | Scalars + Text panel | Optional **local sidecar**, not an artifact registry | Caller supplies global step |

W&B/MLflow successful identical calls are skipped per run/slot. Trackio/TensorBoard are **call-once helpers**, not deduplicated ingestion. They don't own the caller's lifecycle or automatically start/sync a hosted service.

## Validate and contribute

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src tests examples
```

See [VALIDATION.md](VALIDATION.md) for mocked versus actual SDK coverage, and [docs/DESIGN.md](docs/DESIGN.md) for architecture. An integration is ready only after testing the user's actual tracker versions and destination.

### Local smoke recipes

After installing the chosen backend extras, optional local-test helpers can be installed with `python -m pip install '.[smoke]'` (SQLAlchemy and Alembic for SQLite MLflow, TensorBoardX for a small writer). Then run:

```bash
python examples/wandb_offline.py audit.json ./smoke/wandb
python examples/mlflow_local.py audit.json ./smoke/mlflow
python examples/mlflow_dataset_input.py audit.json ./smoke/mlflow-input
python examples/tensorboard_local.py audit.json ./smoke/tensorboard
python examples/trackio_local.py audit.json ./smoke/trackio      # needs the trackio extra
```

Use a fresh output directory for the MLflow example because it creates a named experiment. These scripts use local/offline output; they do not launch training. The Trackio example refuses to run if `TRACKIO_SPACE_ID`, `TRACKIO_SERVER_URL` or `TRACKIO_BUCKET_ID` is set (even to an empty value). Unset those variables for this local-only smoke; it does not silently change your configured remote destination. Trackio itself may still contact Hugging Face to look up your default username when an `HF_TOKEN` is present (no assessment data is sent); unset `HF_TOKEN` for a strictly offline run. For intentional remote logging, use `examples/trackio_existing_run.py`. With those settings absent, the local example stores output in the requested directory; the Trackio snippet above deliberately takes an existing run so your application, not the adapter, selects the destination.

## Learn more

[Kalanos](https://kalanos.ai/) · [Data Hub](https://hub.kalanos.ai/) · [Grader](https://github.com/KalanosAI/kalanos) · [Report schema](https://github.com/KalanosAI/kalanos/blob/main/docs/SCHEMA.md)

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Tracker and dataset licenses remain their own. All product and project names are trademarks of their respective owners and identify compatibility only; this independent Kalanos AI package is not affiliated with, sponsored by or endorsed by them.

Report suspected vulnerabilities privately as described in [SECURITY.md](SECURITY.md). For other questions or reports, email [reports@kalanos.ai](mailto:reports@kalanos.ai).

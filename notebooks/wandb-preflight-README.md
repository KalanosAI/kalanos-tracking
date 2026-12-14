# Audit a robot dataset before training, then track it in W&B

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KalanosAI/kalanos-tracking/blob/main/notebooks/kalanos_wandb_preflight.ipynb)

This CPU-only example uses the [Cube to Bowl dataset](https://huggingface.co/datasets/triton7777/cube_to_bowl_so100/tree/9f490c4e624034eb5c6e961e65767abb9ab7c391) (10 episodes; Apache-2.0 as declared on its card). It uses the existing Kalanos Tracking adapter and does not change the grader repository.

1. The notebook opens with all code cells collapsed and a saved overview of an earlier offline run at the top, so the result is visible before anything runs. To regenerate it, open Colab on a fresh CPU runtime and choose **Runtime → Run all**. If Colab asks for a runtime restart after installation, restart, then rerun from the download cell. Pip may print "dependency resolver" errors about Colab's preinstalled packages (for example `google-adk` or `bigframes`). If installation fails or an import is missing after restart, check the install output before continuing.
2. Read the episode decision chart and the local `audit.json`. The [reference Hub report](https://hub.kalanos.ai/d/@kalanos/hf/triton7777/cube_to_bowl_so100#attention) flags gripper-camera blur in episode `000008`. The fresh audit reports its own outcomes and coverage. Undefined readiness is never zero.
3. Check the run overview: the saved copy at the top, and the one step 5 regenerates on every run. It shows the audit summary and training loss side by side, with the matching dataset revision and audit hash below. It is a notebook figure, not a hosted W&B screenshot. The notebook fits a small state-to-action regression on the same recordings, solely to demonstrate how the audit travels with a run. It is not an evaluated policy or a recommendation to train on flagged episodes.

## Where the audit appears

| In W&B | What to look for |
|---|---|
| Charts | `train/loss`, steps 0–29 |
| Run summary | `kalanos/train_data/*`: episode decisions, audit SHA-256, readiness when defined |
| Run config | Dataset ID, immutable Hugging Face revision, audit profile, grader version |
| Artifacts (optional, online) | A `dataset-assessment` artifact with allowlisted `summary.json` only |

**Offline is the default.** The notebook downloads the public fixture from Hugging Face, then keeps the audit and W&B files in the runtime. No W&B login is needed, and there is no automatic sync. To see the hosted view, use a private W&B project you control, add `WANDB_API_KEY` to Colab Secrets, grant the notebook access, and set `MODE`, `ENTITY` and `PROJECT` in the training cell. The notebook does not upload the raw dataset, camera frames or full audit JSON. Leave `INCLUDE_SUMMARY_ARTIFACT` off unless you want the hosted summary artifact. Never paste an API key into a cell.

The install cell pins Kalanos Grader 0.11.0 (numeric and video checks), Kalanos Tracking 0.2.3, and W&B 0.31.3 from PyPI. The optional artifact is a training run **output** in this example. Reusing an audit as a versioned artifact **input** in later runs is a separate workflow.

## Hosted smoke-test checklist

- Open the private test run. Check that the plotted loss, the `kalanos/train_data` summary and the pinned dataset revision are visible on the **same** run.
- Match the review count and audit SHA-256 to the notebook output. If the notebook says readiness is undefined, make sure the run doesn't display a numeric readiness score.
- With the artifact option enabled, inspect the manifest. It should contain only `summary.json`, with no raw recordings or full audit.

## Verified run: Grader 0.11.0 and Tracking 0.2.3

On Dec 14, 2026, a fresh Colab CPU runtime ran the notebook end to end with W&B 0.31.3 in offline mode. The pinned Cube to Bowl revision produced **0 pass, 10 review, 0 blocked and 0 unknown** under `vision-imitation-v1`. The descriptive score was 100/100, but training readiness was undefined and the audit gate did not pass. The local repeat identified action/state tracking review flags on all ten episodes. Both runs also surfaced the gripper-camera blur measurement for episode `000008` (6.4 versus a camera median of 53.9). These flags are cues to inspect, not fault diagnoses.

The ten training-demo episode IDs matched the audited IDs. The notebook logged the audit and 30 loss points to one offline W&B run and generated the overview figure. The local repeat verified all four counts and the audit SHA-256 against the W&B summary. Colab printed warnings about preinstalled-package conflicts, but the run completed without a restart. No hosted W&B run was tested.

## Historical local validation (Grader 0.10.3)

On a local CPU with Kalanos 0.10.3 and W&B 0.31.0, the pinned fixture scored **9 pass, 1 review, 0 blocked and 0 unknown**, with readiness undefined. Episode `000008` measured about **6.4** for gripper-camera sharpness versus the camera median of **53.9**. The offline W&B run recorded the matching audit hash and counts alongside 30 training loss points. The adapter's 48 unit tests passed. Colab's hosted runtime and online W&B were not part of this validation.

Each **Run all** starts a new W&B run with a new run ID. The saved summary image at the top is a static file and is not regenerated; Step 5 draws a live version from your own run. The audit step prints the adapter version, the descriptive score and training readiness separately. A descriptive score does not mean every episode passed or that the dataset is ready to train on.

# Training Scripts

This directory keeps runnable training entrypoints thin and moves repeated mechanics into small helper modules.

## Entrypoints

- `run_smoke_pass.py`: tiny backend check used to prove the renderer, LoRA switches, gradient accumulation, validation loss, and checkpoint saving path work.
- `run_lr_selection.py`: frozen small LR-selection sweep.
- `run_throughput_probe.py`: tiny timing probe that compares the current one-datum training request shape against a batched training request shape before the main run.
- `run_main_training.py`: frozen main comparison runner for the two LoRA conditions and three main seeds.

## Shared Modules

- `common.py`: paths, JSON/JSONL writing, hashes, git state, package versions, and output-file checks.
- `sft.py`: Qwen3 chat-template rendering, assistant-only loss masking, Tinker datum creation, token counts, and mean-NLL helpers.
- `lora.py`: locked model name, seed, rank, LoRA condition switches, Tinker training-client creation, supported-model check, and checkpoint saving.

## Terms

- Tinker datum: the object sent to Tinker for one training example. It contains model-input tokens plus loss inputs such as token weights.
- Loss mask: the per-token weights used for SFT. Prompt tokens get weight `0`; assistant answer tokens get weight `1`.
- NLL: negative log-likelihood, the token-level loss used for LR selection. Lower validation NLL is better.
- Frozen mode: a run whose CLI arguments match the retained protocol exactly. Any CLI override is recorded as `override`.
- `batched_datums_pipelined`: local runner label, not a Tinker SDK symbol. It means the runner sends `list[Datum]` to `TrainingClient.forward_backward_async(...)`, immediately submits `TrainingClient.optim_step_async(...)`, then awaits both returned futures.

## Manual Commands

These commands are intended to be run manually. Do not auto-run result-producing training commands unless the project owner explicitly asks for it.

Tinker [retired `Qwen3-8B`](https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/) on 2026-12-14, so the commands below that call Tinker can no longer run. The dry runs do not call it.

The dry runs need the rendered `train.jsonl` and `val.jsonl`, which are on Hugging Face and not in this repository. Without them they stop with `FileNotFoundError`. The [file map](../artifacts/huggingface_dataset_manifest.json) lists where each file goes under `local_path`.

To dry-run the LR-selection artifact path without Tinker calls:

```bash
uv run training/run_lr_selection.py \
  --dry-run \
  --run-prefix lr-select-dry-run \
  --output-root /tmp/lora-and-friends-lr-dry-run \
  --conditions attention_only \
  --learning-rates 1e-4 \
  --train-limit 16 \
  --val-limit 4 \
  --validation-every 1 \
  --max-optimizer-steps 1 \
  --overwrite
```

To run the real frozen LR-selection sweep when ready:

```bash
uv run training/run_lr_selection.py --run-prefix lr-select-001
```

Should not use `GSM8K` accuracy to pick the LR. The frozen rule is lowest `validation_mean_nll` per condition on the fixed small validation slice.

To dry-run the throughput probe artifact path without Tinker calls:

```bash
uv run training/run_throughput_probe.py \
  --dry-run \
  --run-id throughput-probe-dry-run \
  --output-root /tmp/lora-and-friends-throughput-dry-run \
  --optimizer-steps 2 \
  --overwrite
```

To run the real throughput probe when ready:

```bash
uv run training/run_throughput_probe.py --run-id throughput-probe-001
```

The probe writes `artifacts/results/throughput-probe-001/summary.json`. Use its `recommended_request_shape` only as a speed decision for the main training loop; it is not a model-quality result.

To run the fast-batch LR-selection pilots after the throughput probes:

```bash
uv run training/run_lr_selection.py \
  --run-prefix lr-select-fast-batch512-001 \
  --request-shape batched_datums_pipelined \
  --effective-batch-size 512 \
  --train-limit 8192 \
  --val-limit 256 \
  --validation-every 8

uv run training/run_lr_selection.py \
  --run-prefix lr-select-fast-batch1024-001 \
  --request-shape batched_datums_pipelined \
  --effective-batch-size 1024 \
  --train-limit 8192 \
  --val-limit 256 \
  --validation-every 4
```

These pilots replace the original batch-`8` LR choice only if their retained validation losses support doing so. Do not start the main comparison until the selected fast-batch LR is recorded in `docs/freeze/run_protocol.md`.

To dry-run the main comparison artifact path without Tinker calls:

```bash
uv run training/run_main_training.py \
  --dry-run \
  --run-prefix main-dry-run \
  --output-root /tmp/lora-and-friends-main-dry-run \
  --conditions attention_only \
  --seeds 0 \
  --train-limit 16 \
  --val-limit 4 \
  --max-optimizer-steps 2 \
  --overwrite
```

To start the main comparison after reviewing the launch packet:

```bash
uv run training/run_main_training.py --run-prefix main-001
```

The main runner defaults to `2` epochs, seeds `0`, `1`, and `2`, nominal effective batch size `8`, `batched_datums_pipelined`, peak LR `3e-4` for both LoRA conditions, and validation checkpoints at steps `1000`, `2000`, `3169`, `4000`, `5000`, `6000`, and `6338`.

What the default launch creates:

- `main-001` is only the shared experiment prefix; the runner appends condition and seed to create separate run IDs.
- default conditions are `attention_only` and `all_layer`; default seeds are `0`, `1`, and `2`.
- the command above creates six sequential Tinker training runs: `main-001-attention_only-seed-{0,1,2}` and `main-001-all_layer-seed-{0,1,2}`.
- each condition/seed run validates and saves checkpoints at seven optimizer steps, then writes `summary.json` with the single checkpoint that had the lowest `validation_mean_nll` within that run.
- after training, evaluate the six selected checkpoints on `GSM8K`; compare conditions by the mean accuracy across their three seeds, with min/max reported next to the mean.
- the untouched baseline is separate: `artifacts/results/baseline-qwen3-8b-gsm8k-001/` is one retained `Qwen/Qwen3-8B` eval used as the reference accuracy.

To run only one seed per condition as a cheaper override:

```bash
uv run training/run_main_training.py --run-prefix main-001 --seeds 0
```

That override creates only `main-001-attention_only-seed-0` and `main-001-all_layer-seed-0`; it is useful as a smaller launch but is not the frozen three-seed comparison.

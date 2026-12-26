# LoRA and Friends

Learning LoRA and finetuning by doing my own experiment where I compare three versions of the same `Qwen3-8B` math run:

1. the untouched baseline
2. LoRA on the attention projections
3. LoRA on both attention and feed-forward projections.

This project came to mind when I was reading the "LoRA Without Regret" blog post by Thinking  
Machines; so many research ideas to explore! Well, I only knew LoRA conceptually before this, and I  
have never done any serious finetuning before except for a hackathon, so I think this challenge I
have set for myself is pretty nice.

Current phase: finished. The report is at
[research.sumit.so/lora-and-friends](https://research.sumit.so/lora-and-friends).

## Results

I trained both LoRA conditions at rank 8 with 3 seeds each and scored them on the 1,319 `GSM8K` test
questions. The LoRA rows are means over the 3 seeds.

| Condition | Frozen scoring rule | Compared as numbers |
| --- | ---: | ---: |
| Untouched baseline | 84.53% | 91.96% |
| Attention-only LoRA | 90.55% | 91.43% |
| All-layer LoRA | 90.09% | 91.00% |

The frozen rule marked 98 baseline answers wrong only because of formatting, such as `70,000` against
`70000`. Compared as numbers, neither LoRA condition beats the baseline. The gap between the 2 LoRA
conditions is below the 1-point threshold I set before the main training run, so I declared no
winner.

This rebuilds both columns from the saved predictions, with no GPU or API key:

```bash
uv run scripts/regrade_gsm8k_numeric.py
```

## Repository Map

- `TODO.md`: live execution tracker for the current phase.
- `LICENSE`: MIT license for this repository's original code and documentation.
- `THIRD_PARTY_NOTICES.md`: third-party dataset, model, and service attributions.
- `docs/project/`: project plan and chronological field notes.
- `docs/freeze/`: frozen or provisional experiment contracts.
- `docs/archive/`: historical planning material that is no longer live.
- `artifacts/`: retained datasets, audit evidence, and lineage diagrams.
- `scripts/`: dataset building, audit, integrity, and render-check utilities.
- `training/`: Tinker smoke-pass runner, training scripts, and backend exploration.
- `learning/`: standalone LoRA and QLoRA learning notes/scripts.

## Data And Notices

The full frozen dataset payloads live on Hugging Face at
[sumitdotml/lora-and-friends-dataset](https://huggingface.co/datasets/sumitdotml/lora-and-friends-dataset).
GitHub keeps the recipe, manifests, checksums, audit evidence, and scripts; see
[artifacts/huggingface_dataset_manifest.json](artifacts/huggingface_dataset_manifest.json) for the exact file map.

The retained dataset artifacts are derived from third-party math datasets. This repository's original
code and documentation are licensed under the MIT License; third-party datasets, models, and services
retain their upstream terms. Please see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream
attributions and license labels.

# Format-Invariant Representation Score (FIRS)

A mechanistic evaluation metric for MCQ benchmark reliability. FIRS measures how much a
language model's residual-stream representation of a question shifts between
multiple-choice and open-ended presentations of the same question. A small shift
indicates the model held a stable answer representation from the question alone; a large
shift indicates the answer options did the work (format exploitation).

**Status:** scaffold — see `../docs/PLAN.md` for the checkpoint plan and
`../docs/ARCHITECTURE.md` for the design.

## Layout

```
data/           MMLU sample + generated prompts (serialized records)
extraction/     TransformerLens hooks + forward-pass activation capture
metrics/        FIRS computation + validation statistics
analysis/       correlations + figures
results/        saved activations (.pt), scores, model outputs
```

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).

```bash
uv sync
uv run hf auth login   # gated weights: google/gemma-2-2b
uv run python extraction/smoke.py
```

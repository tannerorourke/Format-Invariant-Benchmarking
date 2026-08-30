# Format-Invariant Representation Score (FIRS)

Does a model represent a question differently when it sees answer options?

FIRS measures how much a language model's residual-stream representation of a question shifts between multiple-choice and open-ended presentations of the same question.

MCQ format inflates accuracy by 25–60 percentage points compared to open-ended - even on clean inputs - suggesting that answer options are scaffolding performance substantially beyond genuine knowledge. All existing work responding to this is **behavioral**, measuring accuracy on MCQ versus open-ended and comparing metrics. Studies like Elazar et al. (2021) explored factual consistency across query patterns and showed response accuracy fluctuated across paraphrased prompts, but this analysis remains at the output level.

We use a mechanistic approach that analyzes shifts in the answer representation, where a small shift indicates the model held a stable answer representation from the question alone, and a large shift indicates when the answer options did the work (format exploitation).

## How FIRS is calculated

Each MMLU question is rendered in four formats that all end with the same `Answer:` suffix: `mcq` (question + options), `oe` (question only), `mcq_shuffle` (options rotated), and `mcq_nota` (correct option's text replaced by "None of the above").

- One forward pass per prompt captures `resid_post` at the final token for every layer. Then, per question `q` and layer `l`:
- Per-question scalars average the layer scores over a mid-to-late depth window (default 50-80%). Cosine 1 = the two formats produce the same representation; lower = seeing the options moved it.

$$
\begin{align*}
    FIRS[q, l] &= \cos{(
        act_{\text{mcq}}[q, l], act_{\text{oe}}[q, l]
    )} \\
    FIRS_{\text{shuffle}}[q, l] &= \cos{(
        act_{\text{mcq}}[q, l], act_{\text{mcq shuffle}}[q, l]
    )} \\
    FIRS_{\text{nota}}[q, l] &= \cos{(
        cos(act_{\text{oe}}[q, l],   act_{\text{mcq nota}}[q, l])
    )} \\
\end{align*}
$$

## Layout

```text
data/       - MMLU sample + generated prompts (serialized records)
extraction/ - TransformerLens hooks + forward-pass activation capture
metrics/    - FIRS computation + validation statistics
analysis/   - correlations + figures
results/    - saved activations (.pt), scores, model outputs
```

## Commands

All run from the repo root with `uv run python -m <module>`. Modules that produce or consume run artifacts accept `--tag` (e.g. `5shot`) to read/write suffixed files side by side.

| Command                                                                      | Purpose                                                                             |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `data.build_dataset`                                                         | Sample 500 MMLU test questions, render the 4 formats →`data/prompts.jsonl`          |
| `data.build_fewshot`                                                         | Prefix each prompt with 5 dev-split exemplars in its own format →                   |
| `data/prompts_5shot.jsonl`                                                   |                                                                                     |
| `extraction.extract --subset 10`                                             | Extract a small validation subset                                                   |
| `extraction.extract --full`                                                  | Full extraction: activations per format (`results/act_*.pt`), outputs,              |
| behavioral evaluation                                                        |                                                                                     |
| `extraction.extract --full --prompts data/prompts_5shot.jsonl --tag 5shot`   | Same, over the 5-shot prompts                                                       |
|                                                                              |                                                                                     |
| `extraction.extract --regen-oe`                                              | Regenerate only the `oe` continuations of an existing run activations               |
| `metrics.firs [--window-lo 0.5 --window-hi 0.8]`                             | Compute the three scores →`results/scores.csv`,                                     |
| `results/firs_layers.npz`                                                    |                                                                                     |
| `analysis.layer_profile`                                                     | Layer-wise score profile figure (sanity-checks the window)                          |
| `metrics.oe_scoring [--audit-sample]`                                        | Score open-ended correctness by normalized match; optionally emit                   |
| `metrics.oe_judge`                                                           | Validate the judge-pass artifact against the scorer output                          |
| `metrics.validate [--scorer match\|judge]`                                   | Primary result: FIRS vs OE correctness (correlation, AUC +                          |
| bootstrap CI                                                                 |                                                                                     |
| `metrics.confounds`                                                          | Construct-validity checks: geometry, format specificity, option-content sensitivity |
| `metrics.audit_relabel [--rates]`                                            | Hand-label the stratified audit set (resumable); report FP/FN rates against the 10% escalation threshold |
| `analysis.shared_direction`                                                  | Leading direction of the mcq→oe difference: energy share, and cosine plus correlations after projecting it out |
| `analysis.make_figures [--out DIR]`                                          | The four write-up figures, from saved scores and reports only                        |

`analysis.shared_direction` is the one module that needs `results/act_*.pt`; everything else runs from the committed artifacts.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`).

```bash
uv sync
uv run hf auth login   # Note: google/gemma-2-2b weights are gated
uv run python -m data.build_fewshot
uv run python -m analysis.layer_profile
uv run python -m metrics.firs [--window-lo 0.5] [--window-hi 0.8] [--tag 5shot]
```

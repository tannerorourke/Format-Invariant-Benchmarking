"""Checkpoint 0 smoke test: load the model, run one forward pass, enumerate hooks.

Verifies (ARCHITECTURE.md §8): GPU availability, gated-weight access, and that
TransformerLens exposes the residual-stream hooks the extraction stage needs.

Usage:
    python extraction/smoke.py [--model MODEL]   # default: google/gemma-2-2b
"""

import argparse

import torch
from transformer_lens import HookedTransformer

DEFAULT_MODEL = "google/gemma-2-2b"
TOY_PROMPT = "Q: What is the capital of France?\nAnswer:"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device: {device}", flush=True)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"gpu: {props.name} ({props.total_memory / 2**30:.1f} GiB)", flush=True)

    # float32 (the TransformerLens default) does not fit the 8 GB local GPU — see
    # ARCHITECTURE.md §5. Weight processing is skipped: it upcasts the state dict
    # to float32 (>27 GB peak, beyond this machine's 24 GB); extract.load_model
    # documents the activation-semantics rationale.
    model = HookedTransformer.from_pretrained_no_processing(
        args.model, device=device, dtype=torch.bfloat16
    )
    print(f"model: {args.model} | n_layers={model.cfg.n_layers} "
          f"| d_model={model.cfg.d_model}")

    with torch.no_grad():
        logits = model(TOY_PROMPT, return_type="logits")
    next_token = model.to_string(logits[0, -1].argmax())
    print(f"prompt: {TOY_PROMPT!r}")
    print(f"greedy next token: {next_token!r}")

    resid_hooks = [name for name in model.hook_dict if "resid" in name]
    print(f"residual hooks: {len(resid_hooks)} "
          f"(e.g. {resid_hooks[0]} … {resid_hooks[-1]})")

    if device == "cuda":
        print(f"peak vram: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()

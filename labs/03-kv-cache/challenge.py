"""Five independent requests for the Lab 3 CPU challenge."""

from pathlib import Path
from statistics import median
from time import perf_counter

import torch


def five_prompts():
    """Return the full prompt text, keyed by request ID."""
    folder = Path(__file__).parent
    code = (folder / "smollm.py").read_text(encoding="utf-8")
    edited = code.replace("range(length + 1, length + steps + 1)", "range(length + 1, length + steps)")
    meeting = (folder / "meeting.txt").read_text(encoding="utf-8")
    return {
        "A": code + "\n# How does the benchmark measure prefill time?\n#",
        "B": meeting + "\nWhat did the team decide about the venue?\nAnswer:",
        "C": code + "\n# What errors could make the timing comparison unfair?\n#",
        "D": meeting + "\nWho still needs to do what before Friday?\nAnswer:",
        "E": edited + "\n# How many decode steps does measure actually run?\n#",
    }


@torch.inference_mode()
def race(prompts, generate, serve):
    """Time complete batches. Validate every run outside the timed region."""
    n_new = 16

    def baseline(batch, count):
        return {key: generate(ids, count) for key, ids in batch.items()}

    def check(outputs):
        if not isinstance(outputs, dict) or outputs.keys() != prompts.keys():
            raise ValueError("Return a dictionary with one output for each of A, B, C, D and E.")
        for key, ids in outputs.items():
            if not isinstance(ids, torch.Tensor) or ids.shape != (1, n_new) or ids.dtype != torch.long:
                raise ValueError(f"{key}: expected a [1, {n_new}] tensor of token IDs (torch.long).")
            if not torch.equal(ids, expected[key]):
                index = (ids != expected[key]).nonzero()[0, 1].item()
                raise ValueError(f"{key}: first mismatch at generated token {index + 1}.")

    # Warm both paths. Each call starts with empty caches.
    expected = baseline(prompts, n_new)
    check(expected)
    check(serve(prompts.copy(), n_new))

    samples = {"baseline": [], "pair": []}
    methods = [("baseline", baseline), ("pair", serve)]
    for _ in range(3):
        for name, method in methods:
            batch = prompts.copy()
            start = perf_counter()
            outputs = method(batch, n_new)
            samples[name].append(perf_counter() - start)
            check(outputs)
        methods.reverse()

    base = median(samples["baseline"])
    pair = median(samples["pair"])
    print(f"All 80 tokens match.  Baseline {base:.3f} s  |  Your time {pair:.3f} s  |  Speedup {base / pair:.2f}×")

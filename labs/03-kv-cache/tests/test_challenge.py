"""The challenge checks need neither weights nor a running model."""

import importlib.util
from pathlib import Path

import pytest
import torch

path = Path(__file__).resolve().parents[1] / "challenge.py"
spec = importlib.util.spec_from_file_location("challenge", path)
challenge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(challenge)


def test_questions_share_documents_and_one_edit():
    texts = challenge.five_prompts()
    assert list(texts) == list("ABCDE")
    assert len(set(texts.values())) == 5
    documents = {key: text.rsplit("\n", 2)[0] for key, text in texts.items()}
    assert documents["A"] == documents["C"]
    assert documents["B"] == documents["D"]
    assert documents["A"] != documents["B"]
    original = documents["A"].splitlines()
    edited = documents["E"].splitlines()
    assert sum(a != b for a, b in zip(original, edited, strict=True)) == 1


def generate(ids, count):
    return ids.repeat(1, count)


def reverse_order(batch, count):
    return {key: generate(batch[key], count) for key in reversed(batch)}


PROMPTS = {key: torch.tensor([[i]]) for i, key in enumerate("ABCDE")}


def test_race_checks_by_id_and_reports_median_speedup(monkeypatch, capsys):
    # Three alternating rounds. One slow run on each side.
    times = iter([0, 4, 4, 6, 6, 26, 26, 66, 66, 70, 70, 72])
    monkeypatch.setattr(challenge, "perf_counter", lambda: next(times))
    challenge.race(PROMPTS, generate, reverse_order)
    assert "Speedup 2.00×" in capsys.readouterr().out


@pytest.mark.parametrize("failure,match", [
    ("missing", "one output"),
    ("short", "C: expected"),
    ("swapped", "C: first mismatch"),
    ("last", "C: first mismatch at generated token 16"),
])
def test_rejects_bad_timed_run_after_correct_warmup(failure, match):
    calls = 0

    def serve(batch, count):
        nonlocal calls
        calls += 1
        result = reverse_order(batch, count)
        if calls == 2:
            if failure == "missing":
                del result["C"]
            elif failure == "short":
                result["C"] = result["C"][:, :-1]
            elif failure == "swapped":
                result["C"] = result["A"]
            else:
                result["C"][0, -1] += 1
        return result

    with pytest.raises(ValueError, match=match):
        challenge.race(PROMPTS, generate, serve)

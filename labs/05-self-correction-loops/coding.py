"""Run supplied Python patches and ask the CPU model to choose among them."""
import random
import torch

from bugs import BUGS

LABELS = "ABCD"
MODEL = "LiquidAI/LFM3-1.7B"
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"


def questions(start, count):
    return BUGS[start:start + count]


def run_case(question, answer, case):
    args, expected = case
    try:
        actual = question.run(answer, *args)
    except (IndexError, ValueError, ZeroDivisionError) as error:
        return False, type(error).__name__
    return actual == expected, repr(actual)


def grade(question, answer):
    return all(run_case(question, answer, case)[0] for case in question.cases)


def check(question, answer):
    case = question.cases[0]
    args, expected = case
    passed, actual = run_case(question, answer, case)
    call = question.name + "(" + ", ".join(map(repr, args)) + ")"
    if passed:
        return f"Passed: {call} returned {actual}."
    return f"Failed: {call} expected {expected!r}, got {actual}."


def followup(question, draft, feedback):
    return f"{question.prompt()}\nDraft {draft}: {question.line(draft)}\n{feedback}\nFinal letter?"


class Reader:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32
        ).cpu().eval()
        ids = [self.tokenizer.encode(" " + x, add_special_tokens=False) for x in LABELS]
        assert all(len(x) == 1 for x in ids)
        self.ids = [x[0] for x in ids]

    def render(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False
        ) + "\nAnswer:"

    def cost(self, prompt):
        return len(self.tokenizer.encode(self.render(prompt), add_special_tokens=False)) + 1

    def output_weights(self):
        """Isolate the four output rows, even when input and output weights are tied."""
        return self.model.get_output_embeddings().weight.detach()[self.ids].clone()

    def revision_scores(self, prompts):
        """Save the last vector that the model uses to score each reply."""
        vectors = []

        def capture(module, inputs):
            vectors.append(inputs[0][:, -1, :].detach().clone())

        hook = self.model.get_output_embeddings().register_forward_pre_hook(capture)
        try:
            scores = self.logits(prompts)
        finally:
            hook.remove()
        features = torch.cat(vectors)
        torch.testing.assert_close(features @ self.output_weights().T, scores,
                                   atol=1e-4, rtol=1e-5)
        return scores, features

    @torch.inference_mode()
    def logits(self, prompts):
        scores = []
        for offset in range(0, len(prompts), 8):
            texts = [self.render(p) for p in prompts[offset:offset + 8]]
            batch = self.tokenizer(texts, padding=True, add_special_tokens=False,
                                   return_tensors="pt")
            out = self.model(**batch, use_cache=False, logits_to_keep=1)
            scores.append(out.logits[:, -1, self.ids])
        return torch.cat(scores)


def draw(scores, seed, temperature=1.0):
    probs = (scores / temperature).softmax(-1).tolist()
    return [random.Random(seed + i).choices(LABELS, weights=row)[0]
            for i, row in enumerate(probs)]

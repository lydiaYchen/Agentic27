# Lab 1: From tokens to tool calls

Open [lab.ipynb](lab.ipynb). It follows a tool call from start to finish:
how a model picks its next token, how a chat template turns messages and
tool descriptions into a single prompt, how the model writes a call, how we
parse and check that call, and how to score a model on a small sample from
the Berkeley Function Calling Leaderboard (BFCL).

There are four exercises. Start with a short warm-up on next-token
probabilities. In Exercise 2 you'll write a parser in [lab_support.py](lab_support.py).
Back in the notebook, you'll check the arguments against a schema and
write the scorer for all 24 benchmark requests. The notebook supplies
the model calls and plots. The experiments on tool probabilities and
tool order are optional. Running the tools is left for Lab 2.

After Exercise 3, pairs spend ten minutes on **Can you fool the model?** They
write short requests and predict the right call, or explain why no tool is
needed. Each pair brings its shortest clear counterexample to the class
discussion.

## Setup

In **VS Code**, open the repository root, install the recommended Python and
Jupyter extensions, and run:

```sh
uv sync --frozen --python 3.12
```

Open `lab.ipynb`, choose **Select Kernel → Python Environments** (it may be
under **Select Another Kernel**) and select this repository's `.venv`. See the
[shared setup guide](../README.md) for troubleshooting. To use a browser
instead, run `uv run jupyter lab`. If you had a kernel running before syncing,
restart it so that it loads the Transformers version that supports LFM3.

The lab uses [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)
at a fixed revision, loaded with Transformers so that Exercise 1 can read the
model's raw scores (logits). The first run downloads about 3.5 GB of weights,
plus the tokenizer and benchmark files. No API key is needed. On a CPU the
model runs in float32, which needs about 6.9 GB for the weights alone, so
leave extra RAM free. On CUDA it uses 16-bit weights. The benchmark section
runs 24 requests one at a time.

## Settings and their limits

The notebook turns LFM3's thinking mode off (`enable_thinking=False`) to get
short answers, and uses greedy decoding with no constraints on the output.
The model can still add explanations around its calls. These settings differ
from Liquid AI's recommended sampling settings. The scores come from a small
BFCL sample and a simplified checker, so they are not comparable with the
public leaderboard. Git ignores the downloads and generated outputs.

## The parser exercise

First implement `_parse_call` to turn one function into a dictionary. Then
implement `parse_tool_calls` to read a whole reply. How should you handle
two calls in the same reply? What if the second one is incomplete?

The notebook has a check after each part. Save `lab_support.py` before
running the check. It reloads the helper without reloading the model.
You can also run the helper tests offline from the repository root.

```sh
uv run pytest labs/01-tool-use-and-function-calling/tests
```

The first check works as soon as Exercise 2a is complete. The full suite
needs both parts. It covers multiple calls, dotted names, nested JSON,
string parameters and malformed tags.

## Instructor files

When present, the local instructor files are `lab_solved.ipynb` and
`lab_support_solved.py`. Git ignores them, so they are not part of the student
checkout. The instructor notebook imports the solved helper, includes answers,
common mistakes and hints after each exercise, and saves its outputs to
`outputs/instructor/`, separately from student results. To test the solved
helper:

```sh
uv run pytest labs/01-tool-use-and-function-calling/tests --solution
```

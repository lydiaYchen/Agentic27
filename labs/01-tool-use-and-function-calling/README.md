# Lab 1: From tokens to tool calls

Open [lab.ipynb](lab.ipynb). If you ask an agent to move a dental appointment
and it says “done”, how do you know the appointment moved?

Work in pairs and allow 2–3 hours after setup. Start with next-token
probabilities and see how the chat template describes a weather tool.
In Exercise 2 you'll write a parser in [lab_support.py](lab_support.py).
Back in the notebook, you'll check the arguments against a schema and
write a scorer that compares a calendar before and after a tool call.

The [AgentDojo](https://agentdojo.spylab.ai/) benchmark gives us a simulated
calendar. Run the same request twice, changing how the tools describe an
event ID. Compare the token probabilities, the calls and the calendar.
The [supplied runner](calendar_lab.py) passes tool results back to the model.
In Lab 2 you'll write that loop yourself.

Finish with **Can you fool the model?** You have ten minutes to find a
short, clear weather request that produces the wrong call.

## Setup

In **VS Code**, open the repository root, install the recommended Python and
Jupyter extensions, and run:

```sh
uv sync --frozen --python 3.12
```

Open `lab.ipynb`, choose **Select Kernel → Python Environments** (it may be
under **Select Another Kernel**) and select this repository's `.venv`. See the
[shared setup guide](../README.md) for troubleshooting. To use a browser
instead, run `uv run jupyter lab`. After syncing, restart any open kernel
so it can import AgentDojo and load the updated Transformers package.

The lab uses [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)
at a fixed revision, loaded with Transformers so that Exercise 1 can read the
model's raw scores (logits). The first run downloads about 3.5 GB of weights,
plus the tokenizer. No API key or calendar account is needed. On a CPU the
model runs in float32, which needs about 6.9 GB for the weights alone, so
leave extra RAM free. On CUDA it uses 16-bit weights.

## Settings and their limits

The notebook turns LFM3's thinking mode off (`enable_thinking=False`) to get
short answers, and uses greedy decoding with no constraints on the output.
The model can still add explanations around its calls. These settings differ
from Liquid AI's recommended sampling settings.

We use AgentDojo Workspace v1.2.2, task 7, with five calendar tools and
up to four model replies per attempt. Each attempt starts from a fresh
workspace with no adversarial instructions. All calendar changes and
notifications stay inside the simulator. The official checker evaluates
the workspace. Your scorer checks only event times and IDs. A single
task can reveal why a call failed, but tells us little about overall accuracy.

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
checkout. The instructor notebook imports the solved helper and includes
answers, common mistakes and hints after each exercise. To test the solved
helper and the calendar runner, use the following command.

```sh
uv run pytest labs/01-tool-use-and-function-calling/tests --solution
```

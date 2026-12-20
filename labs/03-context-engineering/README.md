# Lab 3 · What should a coding agent remember?

Open [lab.ipynb](lab.ipynb). In Lab 2 you watched your agent print tool
calls and observations as it worked. Now you'd like to run it quietly.
You ask a coding agent to add a `--quiet` flag. While it's editing, you
change a file yourself and send one more instruction. Then the conversation
fills up. What does the agent need to know to continue?

Work in pairs through five exercises and one ungraded challenge. Write
your code in the notebook. The agent works on fresh copies of a small
[runner](runner/) that replays a recorded Lab 2 session.

## Setup

1. From the repository root, run `uv sync --frozen --python 3.12`. Select
   the course `.venv` as your [notebook kernel](../README.md).
2. Install the [llama CLI from Lab 2](../02-agentic-harness-engineering/README.md#2-install-using-llamaapp)
   and check `llama --version` in a new terminal. Restart Jupyter if the
   notebook cannot find the command.

The notebook starts and stops its own local CPU server. The first model run
downloads about 1.1 GB of [LFM3-1.7B Q4_K_M](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
into the Hugging Face cache, separately from Lab 2. The [runner](coding_agent.py)
checks the weights and uses four CPU threads. The first attempt uses
greedy decoding with seed 42.
Results can vary with the machine and llama build.

## What's running?

The [setup code](refactor.py) runs the program, reads the source and adds a
command-line option. It then applies your edit to `report.py` and runs the
partly updated program. Everyone starts from the same interruption. The
traceback comes from running that code on your machine.

The [coding agent](coding_agent.py) now takes over. It decides whether to
reopen the file or use a cached copy. A small menu of editor operations
lets it change the Python code in `recorder.py` and `report.py`. The model
can change what the program prints and what gets saved. Each patch runs
on two recordings, both with and without the new flag. You can inspect
the prompts, the diff, the terminal output and five independent checks.

The server has room for 8,192 tokens. We impose a **512-token window**
for the experiments, except for the full-history reference. Before each
call the harness applies the server's chat template and counts the tokens.
The input plus the maximum reply must fit, even for a summary or reflection.
Peak and total input counts include the summary. The cost of writing a
reflection is shown separately from the retry.

## Three experiments

1. **Continue an interrupted attempt.** Compare the full conversation,
   its last two messages, masked tool results and a handoff summary.
   Use a missed requirement to improve the summary instructions. This
   follows [NTU's context engineering lecture](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf#page=5),
   [The Complexity Trap](https://arxiv.org/abs/2508.21433) and
   [ACON](https://proceedings.mlr.press/v306/kang26b.html).
2. **Try the same task again.** Start each retry from the same files
   and retained conversation. Compare an independent retry, the previous
   choices and test feedback, and a model-written reflection. The retries
   use temperature 0.6 and seed 43. [Reflexion](https://arxiv.org/abs/2303.11366)
   gives the agent a written account of a previous attempt.
3. **Start a new task.** Add `--json` in a new session. Compare runs
   with and without memory. The [local store](session_memory.py) borrows
   the two Markdown files and fixed session snapshot from
   [Hermes](https://hermesagent.com/docs/user-guide/features/memory).
   The notebook uses its own files and a small searchable archive.
   You don't need Hermes or any personal memory files.

## Pair challenge

Everyone adds `--errors-only`. The agent can use up to 240 characters of
memory, including a recalled note. A failed patch gets one retry. Count
the checks passed by the last patch out of five. If the prompt overflows,
shorten it and try again. Nothing is submitted.

After a restart, run the setup cell and use `rounds = lab.results()` to
reopen the first completed round. The notebook saves the score in
`outputs/refactor/round/score.json`. All working files, logs and model
responses stay under this lab's ignored `outputs/` directory.

## Offline checks

From the repository root, run
`.venv/bin/python -m pytest -q labs/03-context-engineering/tests`.
These tests use scripted responses and require no weights or server.

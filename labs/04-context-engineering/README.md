# Lab 4 · What should a coding agent remember?

Open [lab.ipynb](lab.ipynb). A user wants a Python program to print the
name of each open issue. A later comment asks for the ID instead. How much
of the terminal log can the agent discard and still make the right edit?

There are five exercises, all in the notebook. You'll decide when to shorten
the log, use feedback on an earlier patch to infer a sorting rule and save
that rule for a new session. In the pair challenge you'll try all three
ideas together on three new patches.

## Setup

1. From the repository root, run `uv sync --frozen --python 3.12`. Select
   the course `.venv` as your [notebook kernel](../README.md).
2. Install the [llama CLI from Lab 2](../02-agentic-harness-engineering/README.md#2-install-using-llamaapp)
   and check `llama --version` in a new terminal. Restart Jupyter if the
   notebook cannot find the command.

The notebook starts and stops its own local CPU server. The first model run
downloads about 1.1 GB of [LFM3-1.7B Q4_K_M](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
into the Hugging Face cache, separately from Lab 2. The [runner](coding_agent.py)
checks the weights, uses four CPU threads and runs greedy decoding with seed 42.
Results can vary with the machine and llama build.

## What the agent does

The [harness](queues.py) creates a fresh folder for each run. It reads files
and runs the viewer with the notebook's Python interpreter. We fix the command
sequence so every pair sees the same evidence. The model chooses among three
valid Python expressions for each function. The harness writes the patch to
disk and runs `python -m unittest -v test_viewer` on new rows. You can inspect
the prompts, the actual diff and the test output. There is one attempt per
patch. Lab 5 will explore when to revise an answer.

## The three experiments

1. **Compaction.** Compare the full log with a fixed interval and a model
   decision at the same checkpoints. [SelfCompact, Algorithm 1](https://arxiv.org/pdf/2606.23525#page=4)
   motivates the timing rule. Both policies keep two lines of output per
   summary. Check which tests pass and measure peak and total input tokens,
   including the cost of deciding when to compact.
2. **Reflection.** Turn reviewed attempts into reusable lessons. The design
   draws on [Experiential Reflective Learning](https://arxiv.org/pdf/2603.24639#page=2)
   and [ReasoningBank](https://arxiv.org/pdf/2509.25140#page=4).
   Compare each lesson with its source evidence and with no extra guidance,
   following [Useful Memories Become Faulty, §4.2](https://arxiv.org/pdf/2605.12978#page=7).
   Only the sort function changes. All three runs see the full current log.
3. **Memory.** Manage preferences in `USER.md`, conventions in `MEMORY.md`
   and previous reviews in a searchable archive. Work out which note to
   recall when a search finds older preferences and mentions in other projects. The [local implementation](session_memory.py)
   borrows the frozen session snapshot from [Hermes](https://hermesagent.com/docs/user-guide/features/memory).
   It uses a simple text search and smaller limits. No Hermes installation
   or access to personal memory files is needed.

## Pair challenge

Everyone gets the same three new issues and three fresh reviews. Write one
note per review. You can add up to 360 characters of memory to each session,
including anything you recall. Shorten the log at least once before reading
the source. Each passing test earns one point, up to nine across the three
patches. The challenge is ungraded. Be ready to show the class a prompt
that explains a surprising edit.

Practice can be repeated. The first completed class score stays in
`outputs/round/score.json`. To recover it after a restart, run the notebook
setup cell and use `rounds = lab.results()`. Prompts, session files, server
logs and scores stay under this lab's ignored `outputs/` directory. Nothing is
submitted.

## Offline checks

From the repository root, run
`.venv/bin/python -m pytest -q labs/04-context-engineering/tests`.
These tests use scripted responses and require no weights or server.

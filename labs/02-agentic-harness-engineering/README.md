# Lab 2 · Build an agent loop

Open [lab.ipynb](lab.ipynb). In Lab 1 a supplied runner handled the
calendar tools. Here you'll write the program that runs a tool and sends
the result back to the model.
Your first task is to help the model find a delivery code in one file,
copy it to another and check that the copy is right.

Read the notebook as a guide. Write your code in [agent.py](agent.py)
and run the commands and tests in a terminal. Allow 3–4 hours after
setup. You'll need basic Python and the tool calls you saw in Lab 1.

There are six exercises. By the end of Exercise 2 you'll have a working
loop. You'll decide when to stop, how to handle several calls in one reply
and how to count requests. Then you'll report errors to the model, compare the
shell with three file tools and let a user redirect the agent before it
acts. In the pair challenge you'll see how many of five tasks the agent
can solve on its own.

The supplied [lab_support.py](lab_support.py) runs shell commands and creates
the small task files. [run_agent.py](run_agent.py) connects your functions to
the model and saves each run. When present, the local instructor files are
`agent_solved.py` and `lab_solved.ipynb`. The instructor notebook adds the
solutions, common mistakes and hints after each exercise. Git ignores these
files, and instructor runs write to `outputs/instructor/`.

## Terminal setup

You need Linux, macOS or WSL, with Bash and the llama.app CLI. Run the model
server and the agent on the same machine. On a teaching server, use the
provided environment. On a personal machine, use a disposable VM or account
with no credentials or valuable files. The agent runs real Bash commands
written by the model. Neither the starting folder nor the system prompt limits
what those commands can reach.

### 1. Python environment

From the course repository root:

```sh
uv sync --frozen --python 3.12
```

See the [shared setup guide](../README.md) if you need help with the environment.
Stop the Lab 1 kernel to free its memory. Lab 2's notebook is only a guide, so
it doesn't need a kernel. The agent talks to the local model server through
the `openai` Python package, because llama.cpp offers the same API as OpenAI.
You don't need an OpenAI account or key.

### 2. Install using llama.app

Follow [llama.app](https://llama.app/) for your platform. For a terminal
installation on Linux/macOS, the site provides:

```sh
curl -LsSf https://llama.app/install.sh | sh
```

Open a new terminal if needed, then check `llama --help`. No source build is
needed. On Windows, use WSL for the Bash exercises and install the CLI there.

### 3. Host the model

Check `llama --version`. [LFM3 Q4_K_M](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
requires llama.cpp build b11960 or newer. In one terminal, start the server.

```sh
llama serve \
  -hf LiquidAI/LFM3-1.7B-GGUF:Q4_K_M \
  --alias lab2-lfm3 \
  --jinja --reasoning off \
  --ctx-size 8192 \
  --host 127.0.0.1 \
  --port 8080
```

Leave this terminal open while you work. Press `Ctrl-c` when you are ready to
stop the server. Llama.app's [server guide](https://llama.app/docs/serve)
describes the CLI options.

The first run downloads about 1.1 GB of weights. This is a quantized
(compressed) version of the model, separate from the Lab 1 download. Note the
model, quantization and server version, in case you need to report a problem.
`--jinja` makes the server use the model's own chat template, which is needed
for tool calls. `--reasoning off` turns off thinking mode so replies fit the
runner's 512-token limit. A long reply can still be cut off. Add
`--gpu-layers 0` to run on the CPU only.

Once the model has loaded, check it from a second terminal:

```sh
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/v1/models
```

The command above uses port 8080, which matches the agent runner. The llama.app
desktop service normally uses 9931. If you use that service instead, pass its
address with `--base-url` and the installed model's API ID with `--model`.
The `/v1/models` endpoint lists the available IDs. With Remote SSH, run the
agent on the server too: `127.0.0.1` refers to the machine running the Python
process.

#### Optional: compare with a larger model

The runner works with any OpenAI-compatible server that returns structured
tool calls. If you have access to a GPU with about 30 GB free, you can serve a
larger model with [vLLM](https://docs.vllm.ai/) and repeat a task with it:

```sh
vllm serve unsloth/Qwen3.8-27B-NVFP4 --served-model-name lab2-qwen \
  --host 127.0.0.1 --port 8000 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --max-model-len 16384
uv run python run_agent.py --task-id copy \
  --base-url http://127.0.0.1:8000/v1 --model lab2-qwen
```

The tool-call parser must match the model's output format; check the model
card. Thinking is disabled so replies fit the runner's 512-token limit. Only
the model changes: the loop, tools, and system instruction stay the same.

### 4. Work in the agent terminal

In the second terminal, change from the repository root to the lab directory:

```sh
cd labs/02-agentic-harness-engineering
uv run python run_agent.py --smoke-test
```

The smoke test requests a `pwd` call and prints it without executing it. Once
that works, follow the notebook and fill in `agent.py`. The notebook tells you
when each command is ready to run:

```sh
uv run python run_agent.py --one-step --task "Use shell to run pwd. Tell me the directory."
uv run python run_agent.py --task-id copy
uv run python run_agent.py --tools files --task-id copy
uv run python run_agent.py --tools files --steer --task-id copy
```

`--tools` chooses which tools the agent can use. Shell is the default. `files`
selects the three file tools, and `web` adds web search for the extra exercise,
which needs internet access. Steering is off unless you add `--steer`.

For **Whose agent is best?**, run `uv run python run_agent.py --challenge 1`
after Exercise 6. Repeat with 2 through 5. The runner supplies fresh files,
turns off steering and prints `answer.txt`. Check it against the notebook.

By default, each invocation creates a fresh task directory under
`outputs/student/` and prints its path. Open the resulting files and
`trace.json` to check the agent's work, then write your findings in the
notebook. `events.jsonl` records responses
and tool results as they arrive, so it remains useful if a run raises an error.

Add `--steer` to pause before each batch of tool calls, with either tool set.
At the pause, press Enter to allow the calls, type a correction to cancel them
and redirect the model, or type `/stop` to end the run. The pause happens
before the calls run. It can't interrupt a command that is already running or
undo earlier changes.

Use `--task "your instruction"` to try your own task on the supplied files.
To try files from your own PC, first create a practice folder and put copies
of a few files in it. Then use:

```sh
uv run python run_agent.py --workspace "$HOME/agent-practice" --steer --task "List the five largest files and their sizes. Do not change anything."
```

The folder must already exist. The runner does not add the lab's task files
there, and saves the conversation separately under `outputs/student/`. A
workspace sets the starting directory. Bash can still access files outside it.
The notebook suggests tasks for notes, duplicate files, filenames, and CSVs.
Choose one and decide how you will check the result before running it.

Use `--help` to see the runner's options. If the local instructor implementation
is present, add `--solution` to use it.

## Troubleshooting

- If the connection is refused, inspect the server terminal and wait for loading
  to finish. Check the port, and pass `--base-url` if you changed it.
- If you receive plain text instead of `tool_calls`, check `--jinja`, the
  selected chat format, and the llama.cpp version. Keep the original response.
  The model can also choose not to call a tool, so retry the explicit `pwd`
  smoke test. Do not execute prose or code blocks, or add the Lab 1 parser.
  This lab relies on the server to return structured calls.
- For template or parser errors, save the server logs and model/version details
  and check them with the instructor before running live tasks. You can still
  use the scripted tests without a server.
- A `truncated` result means the loop stopped before executing the incomplete
  response's calls. Inspect the output before increasing `max_tokens` in the
  runner.
- If the context fills up, start a fresh task. This loop does not compress
  history. Lab 4 covers context engineering.
- A `step_limit` result means the run exhausted its budget. Check how much of
  the task was completed rather than treating the stop as success.
- Each shell call starts a fresh Bash process. If a later call needs a directory
  change or variable from an earlier call, combine the commands in one call or
  refer to files by relative paths.

## Run the tests

Run the six core exercises' tests from the lab directory.

```sh
uv run pytest tests --ignore=tests/test_web.py
```

For the optional web exercise, run `uv run pytest tests/test_web.py`.
The tests import your functions from `agent.py` and use scripted model responses
and temporary task directories. They need neither an API server nor a model
download. Unfinished exercises will fail with their `NotImplementedError`s.
The notebook gives narrower test commands to use as you work.

If you have the local instructor files, check them with:

```sh
uv run pytest tests --solution
```

These checks cover message ordering, call IDs, execution, error feedback,
stopping rules, file paths, cancellation, and custom workspaces. They do not measure LFM3's tool
use or verify server compatibility. Before teaching the lab, also complete the
live smoke test and task runs.

The notebook links to the course materials on agent workflows, tool use and evaluation.

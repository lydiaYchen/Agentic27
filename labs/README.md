# Labs

See the [course schedule](../README.md#Detailedschedule) for quizzes and project deadlines.

| Lab | Week | Topic |
| --- | --- | --- |
| 1 | 3 (Mar 8) | [Tool Use & Function Calling Benchmarking](01-tool-use-and-function-calling/) |
| 2 | 4 (Mar 15) | [Agentic Harness Engineering](02-agentic-harness-engineering/) |
| 3 | 5 (Mar 22) | [Context Engineering](03-context-engineering/lab.ipynb) |
| 4 | 7 (Apr 5) | [Project Benchmark](../project.md) · Submission 1 |
| 5 | 8 (Apr 12) | [Self-Correction Loops](05-self-correction-loops/lab.ipynb) |
| 6 | 10 (Apr 26) | [Self-Evolving Architectures](06-self-evolving-architectures/) |
| 7 | 11 (May 3) | [Adversarial Attacks](07-adversarial-attacks/) · [Submission 2](../project.md#Submissions) |
| 8 | 12 (May 10) | [Defenses & Guardrails](08-defenses-and-guardrails/) |

Labs 1, 3 and 5 run in Jupyter. In Lab 2 you follow the notebook, write code
in `agent.py` and run the agent in a terminal. For Lab 4, see the
[project requirements](../project.md#Submissions).
Labs 6–8 are placeholders.

Models:

- **Labs 1 and 5** load LFM3-1.7B with Transformers, so you can inspect the model's
  token probabilities directly. [AgentDojo](https://agentdojo.spylab.ai/)
  supplies a simulated calendar for Lab 1. Lab 5 runs Python patches against local tests.
- **Labs 2 and 3** use a quantized (compressed) LFM3-1.7B served by the
  [llama CLI](02-agentic-harness-engineering/README.md#2-install-using-llamaapp).
  In Lab 2 you start the server yourself. The Lab 3 notebook starts its own
  server on the CPU and downloads its own copy of the weights.

All labs share the repository-level `pyproject.toml`, `uv.lock`, and `.venv`.

## VS Code notebooks

The kernel instructions below apply to Labs 1, 3 and 5. For Lab 2, open the notebook to
read and write notes, then follow its terminal instructions.

1. Open the **repository root folder** in VS Code.
2. Install the recommended **Python** and **Jupyter** extensions when prompted.
   With Remote SSH or WSL, install them in the remote workspace.
3. In the integrated terminal, run:

```sh
uv sync --frozen --python 3.12
```

   Alternatively, use **Terminal → Run Task → Labs: sync Python environment**.
   Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first
   if the command is not available.

4. Open a lab's `.ipynb`, then choose **Select Kernel → Select Another Kernel →
   Python Environments** and select the repository's `.venv`.
   Its executable is `.venv/bin/python` on Linux/macOS or
   `.venv\Scripts\python.exe` on Windows.
5. Run cells with **Shift+Enter**. Exercise cells raise `NotImplementedError`
   until you replace the `TODO` with your code. That error is expected.

The workspace defaults to `.venv` and runs notebooks from the repository root.
VS Code may remember a previously selected interpreter or notebook kernel;
select `.venv` explicitly if necessary. No Jupyter server command or global
kernel registration is needed. See the
[VS Code kernel guide](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)
for the kernel picker.

If imports fail, run `import sys; print(sys.executable)` in a cell and check
that it points inside this repository's `.venv`. After syncing dependencies,
restart the notebook kernel. If the environment is missing from the picker,
run **Developer: Reload Window** and select it again.

## Browser alternative

After syncing, run `uv run jupyter lab` from the repository root.

Each lab documents its model and data requirements. Dependencies can be
extended as later labs are developed.

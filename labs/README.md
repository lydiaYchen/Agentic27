# Labs

Each lab has its own numbered directory:

1. [Tool Use & Function Calling Benchmarking](01-tool-use-and-function-calling/)
2. [Agentic Harness Engineering](02-agentic-harness-engineering/)
3. [Context Engineering](03-context-engineering/)
4. [Self-Correction Loops](04-self-correction-loops/)
5. [Self-Improving Systems](05-self-improving-systems/)
6. [Self-Evolving Architectures](06-self-evolving-architectures/)

Labs 1 and 2 have Jupyter notebooks. In Lab 1, you run the exercises in the
notebook. In Lab 2, the notebook is a guide and a place for observations: you
write Python files and run the agent in a separate terminal. Lab 2 uses
llama.app for local inference, starts with a shell tool, and adds file tools
and user steering. Its setup guide is in the lab directory. Labs 3 to 6 are
placeholders.

All labs share the repository-level `pyproject.toml`, `uv.lock`, and `.venv`.

## VS Code notebooks

The kernel instructions below apply to Lab 1. For Lab 2, open the notebook to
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
5. Run cells with **Shift+Enter**. Complete the exercise `TODO`s as you go;
   their `NotImplementedError`s are intentional.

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

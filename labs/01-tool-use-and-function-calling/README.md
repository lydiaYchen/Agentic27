# Lab 1: From tokens to tool calls

Open [lab.ipynb](lab.ipynb). The notebook introduces token probabilities, chat
templates, tool descriptions, generated calls, parsing, and a small evaluation
adapted from BFCL. Students complete four coding exercises and analyze their
results using supplied exploration and reporting code. Extra experiments on
tool probabilities and tool order are optional. Three functions are in the notebook; the parsing exercise has two
TODOs in [lab_support.py](lab_support.py). Building an agent loop is reserved
for Lab 2.

After Exercise 3, spend ten minutes in pairs on **Can you fool the model?**
Agree on the expected call first. Bring your shortest clear counterexample
to the class discussion.

Local instructor files, when present, are `lab_solved.ipynb` and
`lab_support_solved.py`. Git ignores these files; they are not part of the
student checkout. The instructor notebook imports the solved helper and saves
generated files to `outputs/instructor/`, separately from student results.

For **VS Code**, open the repository root, install the recommended Python and
Jupyter extensions, and run:

```sh
uv sync --frozen --python 3.12
```

Open `lab.ipynb` and use **Select Kernel → Python Environments** (under
**Select Another Kernel** if needed) to select this repository's `.venv`.
See the [shared setup guide](../README.md) for troubleshooting.
For a browser instead, run `uv run jupyter lab`.

The model is
`LiquidAI/LFM2.5-1.2B-Instruct`, at a fixed revision. The first run downloads
approximately 2.4 GB of model weights, plus tokenizer files and small benchmark
files. No API key is needed. CUDA uses 16-bit weights; CPU uses float32 and is
slower. Allow more memory than the weights alone require. A 6 GB GPU is a
reasonable target, not a measured minimum. The default evaluation has 24 short
examples, processed one at a time.

The notebook uses unconstrained greedy decoding to expose errors. It does not
reproduce Liquid AI's published decoding configuration or the official BFCL
leaderboard. Downloaded data and generated outputs are ignored by Git.

For Exercise 2, complete `_parse_call` in `lab_support.py`. Marker extraction,
AST parsing, unsupported-syntax checks, dotted function names, and JSON-value
checks are supplied. Students extract the function name and literal arguments.
After saving the file, run the notebook's parser-check cell to reload it without
reloading the model. Run the full helper checks from the repository root:

```sh
uv run pytest labs/01-tool-use-and-function-calling/tests
```

Parser tests will fail until the student TODOs are complete. If the local
instructor helper is present, check it instead with:

```sh
uv run pytest labs/01-tool-use-and-function-calling/tests --solution
```

Both commands use the same tests. They cover multiple calls, nested literal
arguments, dotted names, malformed output, and expressions that must not be
executed. The tests do not load the model or access the network.

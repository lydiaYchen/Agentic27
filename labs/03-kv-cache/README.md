# Lab 3 · Build a KV cache

Open [lab.ipynb](lab.ipynb) in the [course Python environment](../README.md#vs-code-notebooks). Implement and test the cache in the notebook, then measure decode time and memory use. Allow about two hours.

The first model load downloads about 257 MiB of weights for SmolLM2-135M. A CPU is sufficient. If the model is already on your machine, enter its directory in the setup cell.

Save 15–20 minutes for the five-prompt challenge. In pairs, serve five requests
in any order. Compare your time with a fresh cache per request on the same CPU.
All 80 generated tokens must match.

[smollm.py](smollm.py) supplies the model operations and timing experiment.
[challenge.py](challenge.py) builds the requests from that file and
[meeting.txt](meeting.txt). The local instructor copy is `lab_solved.ipynb`.

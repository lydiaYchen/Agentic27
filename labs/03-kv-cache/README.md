# Lab 3 · Build a KV cache

Open [lab.ipynb](lab.ipynb) in the [course Python environment](../README.md#vs-code-notebooks).
Students build a key-value (KV) cache, the store that lets a model avoid
reprocessing the whole text for every new token. They check that it gives
exactly the same output as the uncached model, then measure how much decode
time it saves and how much memory it uses. Allow about two hours.

The first model load downloads about 257 MiB of weights for SmolLM2-135M. A
CPU is enough. If the model is already on your machine, enter its folder as
`MODEL_DIR` in the setup cell.

Save 15–20 minutes at the end for the five-prompt race. Each pair serves five
requests, in any order they choose, by reusing cached work where prompts share
a beginning. Their time is compared with a baseline that uses a fresh cache
for every request, on the same CPU. All 80 generated tokens (16 per request)
must match the baseline exactly.

[smollm.py](smollm.py) supplies the model operations and the timing
benchmark. [challenge.py](challenge.py) builds the five requests from that
file and from [meeting.txt](meeting.txt). The local instructor copy,
`lab_solved.ipynb`, includes the solutions, common mistakes and hints after
each exercise.

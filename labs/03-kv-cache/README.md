# Lab 3 · Build a KV cache

Open [lab.ipynb](lab.ipynb). In Lab 1 you saw the model pick a token,
add it to the prompt and read the whole sequence again. How much of that
work could it reuse? You'll build a key-value (KV) cache and use it to
read a prompt in chunks. Check that the model still produces exactly
the same tokens, then measure how much time the cache saves. Finally,
decide how many requests fit in a fixed memory budget and check your
prediction against the actual tensors.

There are four exercises, all in the notebook. Allow about two hours,
including 15–20 minutes for the **five-prompt race**. Each pair tries to
serve five requests faster by reusing work when two prompts start with
the same text. Compare your time with the time it takes to serve each
request with a fresh cache on the same CPU. All 80 generated tokens (16 per request) must match.

## Setup

Select the [course kernel](../README.md#vs-code-notebooks) and run the
cells in order. We use SmolLM2-135M so you can run the timing experiments
on a CPU. The first run downloads about 257 MiB of weights. If you already
have a local copy, set `MODEL_DIR` to its folder in the setup cell.

[smollm.py](smollm.py) supplies the model operations and the timing
benchmark. [challenge.py](challenge.py) builds the five requests from that
file and from [meeting.txt](meeting.txt). The local instructor copy,
`lab_solved.ipynb`, includes the solutions, common mistakes and hints after
each exercise.

# Lab 5 · Should your coding assistant try again?

Open [lab.ipynb](lab.ipynb). A friend sets “Recently played” to zero songs
and gets the whole playlist. Your coding assistant suggests a fix. The
test passes, but did it actually catch your friend's bug?

First, check whether the bug report changes which patch the model picks.
Then decide when to ask the model to try again. Try a message of your
own, then write a test and show the model what failed. Compare both
approaches with keeping the first patch. Allow about 20 minutes for Part 2.

Try your methods on 24 small Python functions, including the playlist
example. Each has a bug report, four possible patches and tests.
Then use those same attempts to train the assistant (20–25 minutes).
Should it learn only from fixes, or also from drafts that already worked?
Save ten minutes to test your update on 24 new functions in the ungraded
challenge. The exercises on counting fixes and regressions and on
voting are optional.

## Setup

1. Follow the [shared environment guide](../README.md) from the repository
   root. Use the repository's Python 3.12 kernel.
2. Close any earlier lab kernels holding a model in memory. This notebook
   uses the same [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)
   revision as Lab 1. The first load needs internet unless already cached.
   The CPU weights use about 7 GB of RAM, plus notebook overhead.
3. Run the playlist example first, then load the model. The notebook
   prints four possible return lines. Edit only the notebook.

The [model](coding.py) chooses one of four Python return lines. In the
playlist exercise, you can run your own test as well as the existing one.
For the comparison across 24 functions, `repair` gets one test per
function. The notebook runs [additional tests](bugs.py) after the
assistant chooses a patch. Passing these tests doesn’t guarantee the code is
correct for every input.

The [experiment helpers](practice.py) save the numbers the model uses to
score each revision. You’ll train a copy of the four rows of weights for
A–D. The original model stays in memory so you can compare both versions
on the same prompts. Restarting the kernel discards the trained copy.

The model runs locally on up to four CPU threads. No API key or model
server is needed. Restarting the kernel requires rerunning the cells.
We use fixed random seeds, but small numerical differences across
machines can change a sample.

## Lecture connections

- Lecture 6, slides 15–16 and 26 cover context-aware decoding.
- Slides 28–34 cover reflection prompts and verification. The optional
  exercises cover confidence level, critique score and voting.
- Slides 38–40 discuss which errors appear in training. Lecture 7,
  slides 10–12 distinguish correcting a reply from updating weights.
  In Part 3 you train on the assistant’s own attempts using passing
  patches as targets. The experiment measures how it chooses among
  four patches after feedback. It cannot establish whether the model
  learned a more general reasoning skill.

## References

- [NTU, slides 18–19](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=18) and [context-aware decoding](https://arxiv.org/abs/2305.14739) give the rule for combining logits in Part 1.
- [NTU, slides 31–43](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=31) cover revision and verification. [Confidence vs. Critique, Table 2](https://arxiv.org/pdf/2412.19513#page=6) gives the two rates in the optional exercise. See also [CorrectBench](https://arxiv.org/abs/2510.16062), [RefineBench](https://arxiv.org/abs/2511.22173) and [When To Solve, When To Verify](https://arxiv.org/abs/2504.01005).
- [NTU, Self-Improving, slides 12–14 and 61](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Improving.pdf#page=12) connects correcting an answer to learning from it and considers the harness as part of the agent. Part 3 uses the test results to choose training examples.
- [NTU, slides 44–65](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=44) cover changing the model itself. [ReVISE](https://arxiv.org/abs/2502.14565) separates detecting a mistake from repairing it. [SCoRe](https://arxiv.org/abs/2409.12917) motivates using the model's own attempts as training data.

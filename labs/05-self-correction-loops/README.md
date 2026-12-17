# Lab 5 · Can an agent trust its first answer?

**Design plan for April 6.** The notebook and CPU experiments are still to come.

Suppose a program normally writes its logs to `app.log`. A project guide
says this installation uses `worker.log`. You ask the agent which file to
open and it says `worker.log`. What do you expect it to say if you ask
"Are you sure?"

In Lab 4 you decided what information to give an agent on a second
attempt. Here you'll decide **whether to ask for a second attempt** and
check how often it fixes a mistake or spoils a correct answer. We'll try
three ways to improve the result.

1. Change how the model chooses the next token in its first answer.
2. Decide when to ask for a revision and what feedback to give.
3. Use the two attempts to prepare examples a model could learn from.

The plan follows [Hung-yi Lee's NTU lecture on self-correction](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=5).
We'll use the same set of short questions throughout. Each has a document,
a checklist and an independent grader. The agent can get feedback on a
missed requirement. The grader keeps the answer key separate.

## 1. How much weight should the document get?

In Lab 1 you saw how the model gives each possible next token a score,
or **logit**. Try predicting the start of the filename twice, once with
the guide and once without it. Keep the question and the answer so far
identical. Which tokens move up when the model sees the guide?

**Exercise 1.** Implement **context-aware decoding**. The difference
`with_document - without_document` tells you how much the guide changed
each token's score. Add a multiple of that difference to the score with
the guide, then apply softmax.

```python
adjusted = (1 + alpha) * with_document - alpha * without_document
```

Check that `alpha = 0` gives the usual result with the guide. Predict
what a positive value will do to the two filenames, then inspect the token
rankings. Did the final answer change too?

## 2. Should the agent try again?

Suppose the agent did say `app.log`. A checker could tell it "The filename
doesn't match the project guide." That gives it a reason to reread the
guide. What might happen if we asked it to find a mistake every time,
even when it got the filename right?

**Exercise 2a.** Write a loop that decides when to keep a first draft,
when to consult the checker and when to ask for one revision. We'll
supply the calls to the model and checker. Your loop gets the question,
the supporting document, the first draft and the remaining token budget.
Only the grader gets to see the reference answer.

Decide what to do if there are enough tokens to check the draft or revise
it, but too few to do both. Keep a record of the first answer, each call
and its cost, and the answer you finally returned. You should be able to
explain a decision from that record alone.

Try the loop first with scripted replies. What should it do if the checker
spots an error after you've spent the last available token? Check that
you can always return the original draft, never spend more than the
allowance and never revise twice.

Now start each comparison with the same saved drafts, some correct and
some wrong. Try asking again, encouraging the model to stand by its answer
and inviting it to look for mistakes. Then let the checker point out a
missed requirement. Find a case where the verdict changed. What in the
feedback might explain the change?

### Count both kinds of change

Imagine ten first answers. Six are correct. After revision, five of those
six are still correct, and two of the four mistakes have been fixed.

| Measure | Which answers count? | Example |
| --- | --- | --- |
| Confidence level (CL) | Of the answers that started correct, how many stayed correct? | 5/6 |
| Critique score (CS) | Of the answers that started wrong, how many became correct? | 2/4 |

**Exercise 2b.** Write the scorer. For each task it gets the grader's
verdict on the first and final answers. Count how many answers stayed
correct, got worse, got better or stayed wrong. Include cases where your
loop kept the first draft. Compute both rates and the final accuracy.

Check the example above. The agent now has seven correct answers. Looking
only at the gain of one would hide the fact that it spoiled a correct
answer. Can two strategies get the same final accuracy and different
values of CL and CS? Construct a second set of ten verdicts to check.
Use the following identity to check your results.

```python
final_accuracy = initial_accuracy * CL + (1 - initial_accuracy) * CS
```

If either group is empty, leave its rate undefined and compute accuracy
from the counts.

### Would another independent answer help more?

For this comparison, sample a fresh first answer on each task. Use that
answer as the draft for revision and as the first vote.
This keeps the natural mix of successes and failures. Sample the remaining
votes independently. Why would repeating the same greedy call be a poor
way to vote?

Give both methods the same token allowance per request. Count the input
and generated tokens of every call, including the first answer and any
calls to a verifier. Token count gives us a rough way to compare the cost
of the two methods.

## 3. Which attempts could the model learn from?

Go back to a correct answer that the agent changed for the worse. Which
draft would you want a model to learn to keep? Now find a mistake that
the agent fixed. What could it learn from seeing both drafts?

**Exercise 3.** Write a function that turns the practice runs into two
sets of training examples. One set teaches the model whether to **stop**
or **revise** after a first draft. The other shows how to repair a faulty
draft. Include a repair only if the independent grader accepts it. Keep
the challenge tasks out of both sets.

Try your function on one example of each of the four outcomes from
Exercise 2b. How many decisions and how many repairs should you get?
Inspect a training input. Did you accidentally include the grader's
verdict or the later answer in a place where the model could see it
before deciding?

How might the mix of mistakes change as the model improves? Updating the
model's weights is a possible follow-up after the Distributed SGD lecture.

## Pair challenge · When should you stop?

Work in pairs. Find a practice draft that improved after a revision and
one that got worse. Could you have told them apart before seeing the
revisions? Use the evidence available at that point to choose a stopping
rule. Keep it fixed for the challenge.

Everyone gets the same unseen tasks, the same first draft per task and
the same token allowance. You can use the checker from Exercise 2. Count
the first draft and any feedback against your allowance.

Count the mistakes you fixed and the correct answers you lost. Did the
extra calls improve the final score? Pick one decision where a different
stopping rule might have helped. The challenge is ungraded.

## References

- [NTU, slides 18–19](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=18) and [context-aware decoding](https://arxiv.org/abs/2305.14739) give the rule for combining token scores in Exercise 1.
- [NTU, slides 31–43](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=31) cover revision and verification. [Confidence vs. Critique, Table 2](https://arxiv.org/pdf/2412.19513#page=6) gives the two rates used in Exercise 2. See also [CorrectBench](https://arxiv.org/abs/2510.16062), [RefineBench](https://arxiv.org/abs/2511.22173) and [When To Solve, When To Verify](https://arxiv.org/abs/2504.01005).
- [NTU, slides 44–65](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=44) cover changing the model itself. [ReVISE](https://arxiv.org/abs/2502.14565) separates detecting a mistake from repairing it. [SCoRe](https://arxiv.org/abs/2409.12917) motivates using the model's own attempts as training data.

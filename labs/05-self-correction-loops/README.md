# Lab 5 · Can an agent trust its first answer?

**Design plan for April 12.** The notebook and CPU experiments are still to come.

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
3. Learn when to revise from earlier attempts and test that rule on new questions.

The plan follows [Hung-yi Lee's NTU lecture on self-correction](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=5).
We'll reuse the same practice questions throughout the exercises and
reserve a separate set for the challenge. Each question has a document
and a checklist. The checker can flag a missed requirement. Only the
independent grader sees the answer key.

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

Save the checker comparison for Exercise 3. Use the same revision prompt
and enough tokens to check and revise every practice draft, even when
your loop would have stopped. Otherwise, how would you find out what a
revision would have done in those cases? Save both answers, the checker
feedback, the grader's verdicts and the token counts.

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

## 3. Can the agent learn when to revise?

Find a mistake the checker helped fix and a correct answer the revision
spoiled. Cover up the revisions and grades. What could you have spotted
before asking for a second answer?

**Exercise 3.** Use the saved practice runs from Exercise 2. First write
your own rule for deciding whether to revise. Each partner should try
one idea. Agree on a rule to keep for the challenge.

Now let the agent learn a rule from the same runs. Give both rules the
same information available after the check, such as the draft length and
the number of requirements the checker flagged. Keep the revision and
both grades out of the inputs.

1. Compute the gain from revising each draft. Subtract the first grade
   from the revised grade, counting a correct answer as 1 and a wrong
   answer as 0. Check all four outcomes from Exercise 2b. A fix should
   score +1, a spoiled answer −1 and either unchanged grade 0.
2. Use the supplied code to fit a shallow regression tree on the practice
   runs. Each leaf predicts the average gain for drafts that reach it.
   Follow one draft through the tree and check the average by hand.
3. Revise only when the predicted gain is positive. Find a draft where
   the two rules disagree, if any. Which decision would you trust on a
   new question?

The language model stays fixed. What has the agent learned that it can
carry over to the next task? We'll return to this question in next week's
lecture on self-improvement.

## Pair challenge · Can the learned rule beat yours?

Freeze both rules. Predict which of four strategies will get the most
answers right on unseen questions. Compare always revising, never
revising, following your handwritten rule and following the tree.

Everyone gets the same saved first drafts, checker feedback and token
allowance per question. The notebook records all four decisions before
revealing the saved revision and grades. Charge every strategy for the
draft and check, and charge for the revision only when taken. The
allowance covers all three calls. Replay requires no new model calls.

Use your Exercise 2b scorer to count final correct answers, fixes and
spoiled answers. If two strategies tie on correct answers, which used
fewer tokens? This challenge is ungraded.

Show of hands. Whose tree beat their handwritten rule? Who did best by
never revising? Walk us through one decision that surprised you.

## References

- [NTU, slides 18–19](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=18) and [context-aware decoding](https://arxiv.org/abs/2305.14739) give the rule for combining token scores in Exercise 1.
- [NTU, slides 31–43](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=31) cover revision and verification. [Confidence vs. Critique, Table 2](https://arxiv.org/pdf/2412.19513#page=6) gives the two rates used in Exercise 2. See also [CorrectBench](https://arxiv.org/abs/2510.16062), [RefineBench](https://arxiv.org/abs/2511.22173) and [When To Solve, When To Verify](https://arxiv.org/abs/2504.01005).
- [NTU, Self-Improving, slides 12–14 and 61](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Improving.pdf#page=12) connects correcting an answer to learning from it and considers the harness as part of the agent. Exercise 3 applies this idea to the decision to revise.
- [NTU, slides 44–65](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf#page=44) cover changing the model itself. [ReVISE](https://arxiv.org/abs/2502.14565) separates detecting a mistake from repairing it. [SCoRe](https://arxiv.org/abs/2409.12917) motivates using the model's own attempts as training data.

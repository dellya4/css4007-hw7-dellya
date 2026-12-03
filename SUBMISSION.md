# HW7 submission — Blackjack

## AI-use declaration

Which tools did you use, and for what?

I used Chat-GPT for understanding and debugging 

## Setup and reproduction

Record dependency versions, installation steps and exact commands for the
paper replay, training and frozen-policy evaluation.

## Part A — Count states and actions

Link your paper answers and comparison table for Blackjack, Durak, tic-tac-toe
and Nim. Show formulas, assumptions, example legal actions and hidden information.

![01.jpg](paper/part_a/01.jpg)
![02.jpg](paper/part_a/02.jpg)
![03.jpg](paper/part_a/03.jpg)
![04.jpg](paper/part_a/04.jpg)
![05.jpg](paper/part_a/05.jpg)

## Part B — Paper calculations

Link scans/photos of all four methods. Commit the original paper work before
implementing learners. Keep originals alongside any corrections.

![01.jpg](paper/part_b/01.jpg)
![02.jpg](paper/part_b/02.jpg)
![03.jpg](paper/part_b/03.jpg)
![04.jpg](paper/part_b/04.jpg)
![05.jpg](paper/part_b/05.jpg)
![06.jpg](paper/part_b/06.jpg)
![07.jpg](paper/part_b/07.jpg)
![08.jpg](paper/part_b/08.jpg)

## Part C — Reproduce the calculations

Link the fixed-history replay output in outputs/paper-replay/.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |

## Part D — Simulated games

### Fixed-policy value estimates

Link the shared logs, checkpoint value tables and visit counts. Explain
missing states and differences among model-based, Monte Carlo and TD estimates.

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |

### Plots and learned policies

Link training curves, Q-tables, hit/stick policy tables and state-action counts.
Separate usable-ace and no-usable-ace results.

### Explain your results

Address prediction versus control, terminal updates, usable aces, exploration,
coverage, variation across seeds and whether the learned policy improved.

# HW7 submission — Blackjack

## AI-use declaration

Which tools did you use, and for what?

I used ChatGPT to understand the learning algorithms, assist with Python implementation, debug calculations, and prepare the report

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

I implemented four learning algorithms using exactly the supplied `data/paper-games.csv` and `data/states.csv` histories. No random Gymnasium games were used in Part C. The parameters are discount factor γ = 1.0, learning rate α = 0.1, and zero-initialized value/Q tables.

**Reproduction command:** `python paper_replay.py`

**Full output:** [run_log.txt](outputs/paper-replay/run_log.txt)

**Complete paper-versus-program comparison:** [paper_comparison.csv](outputs/paper-replay/paper_comparison.csv). It contains 57 comparisons (both model-based sweeps, Monte Carlo estimates, all TD and Q updates, and final Q-values). The comparison uses reference results from the Part B worked calculations, which should be checked against the original photos.

| Method            | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation                     |
|-------------------|----------------|-----------------------|-------------:|---------------:|-----------:|---------------------------------|
| Model-Based       | A              | Sweep 1               |         -1/3 |           -1/3 |          0 | Two observed A→B and one A→END  |
| Model-Based       | A              | Sweep 2               |         -1/3 |           -1/3 |          0 | Synchronous policy evaluation   |
| Direct Evaluation | A              | 1 pass                |         -1/3 |           -1/3 |          0 | Mean of +1, -1, -1              |
| TD(0)             | A              | Pass 2 final          |     -0.14003 |       -0.14003 |          0 | Sequential bootstrapped updates |
| TD(0)             | B              | Pass 2 final          |      -0.0181 |        -0.0181 |          0 | Terminal reward updates         |
| Q-Learning        | A / hit        | Pass 2 final          |     -0.13922 |       -0.13922 |          0 | Max over both successor actions |
| Q-Learning        | B / stick      | Pass 2 final          |      -0.0181 |        -0.0181 |          0 | Includes win and loss           |

**Saved output tables:** [Model counts and probabilities](outputs/paper-replay/model_transitions.csv), [Unobserved model actions](outputs/paper-replay/model_unobserved.csv), [Policy-evaluation sweeps](outputs/paper-replay/model_sweeps.csv), [Monte Carlo returns](outputs/paper-replay/mc_visits.csv), [Monte Carlo estimates](outputs/paper-replay/mc_summary.csv), [TD updates](outputs/paper-replay/td_updates.csv), [TD final values](outputs/paper-replay/td_summary.csv), [Q updates](outputs/paper-replay/q_updates.csv), and [Q table and greedy actions](outputs/paper-replay/q_final.csv).

**Discrepancies and interpretation:** The 57 comparisons match the worked Part B references, with zero computational differences. This is not an independent OCR verification of the handwritten photos; any different handwritten value should be documented as a correction while preserving the original image. The values learned by different methods are not required to agree after only four games and a limited number of updates. Model-based learning estimates transitions and rewards and evaluates the fixed policy. Monte Carlo averages complete returns. TD(0) updates state values after each transition. Q-learning updates action values using the maximum next-action value. Unobserved action estimates remain initialized at zero and must not be interpreted as evidence of good play. Replaying these histories tests arithmetic and update order, not exploration or learned action selection.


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

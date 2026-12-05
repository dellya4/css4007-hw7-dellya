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

I used Gymnasium Blackjack-v1 with the fixed policy: **hit below 20, stick at 20 or 21**.

Parameters: γ = 1.0, α = 0.1. I collected 10,000 games for each seed (11, 22, 33), with 30,000 games in total.

The same saved game histories were replayed using Model-Based Learning, Every-Visit Monte Carlo, and TD(0). Results were saved after 100, 1,000, and 10,000 games.

**Checkpoint results:**

| Seed | Observed states (100 / 1k / 10k) | Model sweeps (100 / 1k / 10k) | Converged | Cut-offs |
|------|----------------------------------|-------------------------------|-----------|----------|
| 11   | 96 / 243 / 280                   | 6 / 12 / 11                   | Yes       | 0        |
| 22   | 116 / 245 / 280                  | 6 / 10 / 11                   | Yes       | 0        |
| 33   | 118 / 247 / 280                  | 5 / 11 / 11                   | Yes       | 0        |

All 30,000 games completed successfully. Model-Based evaluation converged at every checkpoint with tolerance 0.000001.

**Comparison of frequent and rare states:**

The following values are shown as **Model-Based / Monte Carlo / TD(0)**.

| Seed | Observation | Visits | Values after 10,000 games   |
|------|-------------|-------:|-----------------------------|
| 11   | (20, 10, 0) |    606 | 0.4158 / 0.4158 / 0.4393    |
| 11   | (19, 10, 0) |    447 | −0.7285 / −0.7360 / −0.7231 |
| 11   | (4, 6, 0)   |      1 | −0.6928 / −1.0000 / 0.0000  |
| 22   | (20, 10, 0) |    633 | 0.4171 / 0.4171 / 0.0936    |
| 33   | (20, 10, 0) |    616 | 0.4545 / 0.4545 / 0.4926    |
| 33   | (4, 4, 0)   |      3 | −0.3545 / −1.0000 / −0.0781 |

**Interpretation:**

- Model-Based Learning estimates transition probabilities and rewards, then evaluates the fixed policy.
- Monte Carlo averages complete episode returns.
- TD(0) updates state values after every transition using bootstrapping.
- Frequently visited states generally have more data, while rare states can have very different estimates.
- TD(0) uses a constant learning rate, so its estimates remain sensitive to recent transitions.
- Unobserved states and state-action pairs are marked as missing, not treated as known zero values.
- Convergence of the estimated model does not prove that the values match the true Blackjack probabilities.

All three methods evaluate the **same fixed policy**, rather than learning new actions.

**Saved results:**

- [Full experiment summary](outputs/part-d/fixed-policy/summary.md)
- [Complete state comparison](outputs/part-d/fixed-policy/comparison.csv)
- [State values at all checkpoints](outputs/part-d/fixed-policy/state_values.csv)
- [Value tables separated by usable ace](outputs/part-d/fixed-policy/value_tables_10000.md)
- [Observed and unobserved state-action pairs](outputs/part-d/fixed-policy/model_action_coverage.csv)
- [All fixed-policy outputs](outputs/part-d/fixed-policy/)

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |

### Plots and learned policies

Link training curves, Q-tables, hit/stick policy tables and state-action counts.
Separate usable-ace and no-usable-ace results.

### Explain your results

Address prediction versus control, terminal updates, usable aces, exploration,
coverage, variation across seeds and whether the learned policy improved.

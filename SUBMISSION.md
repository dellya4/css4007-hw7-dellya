# HW7 submission — Blackjack

## AI-use declaration

Which tools did you use, and for what?

I used ChatGPT to understand the learning algorithms, assist with Python implementation, debug calculations, and prepare the report

## Setup and reproduction

**Environment:** Python 3 with Gymnasium Blackjack-v1 (`natural=False`, `sab=False`).

**Dependencies (`requirements.txt`):**
```text
gymnasium>=1.1,<2
matplotlib>=3.8,<4
```

**Installation:**
```bash
python -m pip install -r requirements.txt
```

**Part C — Paper replay:**
```bash
python paper_replay.py
```
Results: `outputs/paper-replay/`

**Part D.1 — Fixed-policy learning:**
```bash
python fixed_policy.py
```
Runs 10,000 games for each seed (11, 22, 33).

Results: `outputs/part-d/fixed-policy/`

**Part D.2 — Q-learning:**
```bash
python q_learning.py
```
Trains 50,000 games per seed for ε = 0.2 and ε = 0.0, then evaluates the frozen Q-tables and baseline on 10,000 new games per evaluation seed.

Results: `outputs/part-d/q-learning/`

**Tests:**
```bash
python -m unittest discover -s tests -v
```

**Installed versions:**

- Python: Python 3.12.0
- Gymnasium: 1.4.0
- Matplotlib: 3.11.2

All experiments use the specified random seeds for reproducibility. No API keys or GPU are required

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

I implemented tabular Q-learning using Gymnasium `Blackjack-v1` with `natural=False` and `sab=False`.

**Training settings:**

- Training seeds: 11, 22, 33
- Training games: 50,000 per seed and epsilon
- Epsilon: 0.2 and 0.0
- Learning rate: α = 0.1
- Discount factor: γ = 1.0
- Total training games: 300,000

With ε = 0.2, the agent sometimes chooses a random action. With ε = 0, it uses greedy action selection, but ties are still resolved randomly.

I evaluated each trained Q-table on 10,000 new games using seeds 1011, 1022 and 1033. Evaluation used frozen Q-tables, without exploration or learning.

**Evaluation results:**

| Train seed | Policy / ε | Eval seed | Wins | Losses | Draws | Cut-offs | Mean reward |
|------------|------------|-----------|-----:|-------:|------:|---------:|------------:|
| 11         | Baseline   | 1011      | 2962 |   6462 |   576 |        0 |     -0.3500 |
| 11         | Q / 0.2    | 1011      | 4260 |   4819 |   921 |        0 |     -0.0559 |
| 11         | Q / 0.0    | 1011      | 4120 |   4853 |  1027 |        0 |     -0.0733 |
| 22         | Baseline   | 1022      | 2935 |   6481 |   584 |        0 |     -0.3546 |
| 22         | Q / 0.2    | 1022      | 4209 |   4881 |   910 |        0 |     -0.0672 |
| 22         | Q / 0.0    | 1022      | 4187 |   4903 |   910 |        0 |     -0.0716 |
| 33         | Baseline   | 1033      | 2950 |   6496 |   554 |        0 |     -0.3546 |
| 33         | Q / 0.2    | 1033      | 4211 |   4945 |   844 |        0 |     -0.0734 |
| 33         | Q / 0.0    | 1033      | 4174 |   4909 |   917 |        0 |     -0.0735 |

The baseline results are the same for both epsilon experiments because the same evaluation seeds and baseline policy were used.

**Improvement over baseline:**

| Seed | ε = 0.2 | ε = 0.0 |
|------|--------:|--------:|
| 11   | +0.2941 | +0.2767 |
| 22   | +0.2874 | +0.2830 |
| 33   | +0.2812 | +0.2811 |

The average mean rewards across the three seeds were:

- Baseline: **-0.3531**
- Q-learning, ε = 0.2: **-0.0655**
- Q-learning, ε = 0.0: **-0.0728**

**Q-learning improved over the baseline for every seed in both experiments.** The ε = 0.2 experiment also performed slightly better than ε = 0 across all three evaluation seeds, although the differences were small for seeds 22 and 33.

All evaluation games completed successfully, with **zero cut-offs**.

[Full evaluation results](outputs/part-d/q-learning/evaluation.csv)

### Plots and learned policies

I saved training mean rewards in blocks of 1,000 games, learned Q-values, state-action visit counts and greedy HIT/STICK policies.

**State-action coverage:**

| Seed | Epsilon | States visited | Both actions tried | Untried state-action pairs |
|------|--------:|---------------:|-------------------:|---------------------------:|
| 11   |     0.2 |            280 |                280 |                        160 |
| 22   |     0.2 |            280 |                280 |                        160 |
| 33   |     0.2 |            280 |                280 |                        160 |
| 11   |     0.0 |            280 |                259 |                        181 |
| 22   |     0.0 |            280 |                261 |                        179 |
| 33   |     0.0 |            280 |                258 |                        182 |

With ε = 0.2, both actions were tried in all 280 visited states. Without the exploration branch, some visited states had only one action tried.

Untried actions have Q = 0 only because of initialization. This does not prove that these actions are good.

Q-values and policies are shown separately for usable ace = 0 and usable ace = 1.

**Saved outputs:**

- [Training reward plot](outputs/part-d/q-learning/training_mean_reward.png)
- [Training reward blocks](outputs/part-d/q-learning/training_blocks.csv)
- [Q-values and action visits](outputs/part-d/q-learning/q_values.csv)
- [Greedy policy coverage](outputs/part-d/q-learning/greedy_policies.csv)
- [Q-value tables](outputs/part-d/q-learning/q_tables.md)
- [HIT/STICK policy tables](outputs/part-d/q-learning/policy_tables.md)
- [Evaluation results](outputs/part-d/q-learning/evaluation.csv)
- [Cut-off records](outputs/part-d/q-learning/cutoffs.csv)
- [Full Q-learning summary](outputs/part-d/q-learning/summary.md)

### Explain your results

**Learning methods:** Model-Based Learning estimates transition probabilities and rewards. Monte Carlo and TD(0) learn state values under a fixed policy. Q-learning learns action values and can improve action selection.

**Terminal states:** When a game ends, the Q-learning target equals the immediate reward. No future value is added.

**Usable ace:** The usable-ace flag is part of the observation because an ace can count as 11 or 1. The agent may learn different actions for hands with the same sum but different ace status.

**Exploration:** Epsilon-greedy exploration helps the agent try both HIT and STICK. The ε = 0.2 experiment had better state-action coverage than ε = 0.

**Limited visits:** Rare states and untried actions have less reliable estimates. Initialized zero Q-values are not evidence of good decisions.

**Evaluation:** Q-learning achieved higher mean rewards than the fixed baseline in all six trained-policy evaluations. However, training results varied across seeds, and limited training does not guarantee an optimal policy or improvement in every future run.

**Conclusion:** Q-learning successfully learned a better policy than the hit-below-20 baseline in these experiments. Exploration with ε = 0.2 provided better action coverage and slightly higher evaluation mean rewards than ε = 0 in the tested runs.
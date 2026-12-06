# Part D.2 — Q-learning results

Training: 50000 games per seed / epsilon; evaluation: 10000 games per policy.
Seeds: (11, 22, 33); evaluation seeds: {11: 1011, 22: 1022, 33: 1033}; epsilon: (0.2, 0.0).
Gamma=1.0, alpha=0.1, training blocks=1000.
Evaluation uses frozen Q-tables and greedy action selection, with seeded random tie-breaking.
Baseline and learned policies start new environments with the same evaluation seed.

## Evaluation (new games, not training data)

| Train seed | Epsilon | Eval seed | Policy | Wins | Losses | Draws | Cut-offs | Mean reward |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 11 | 0.2 | 1011 | q-learning | 4260 | 4819 | 921 | 0 | -0.05590 |
| 11 | 0.2 | 1011 | baseline | 2962 | 6462 | 576 | 0 | -0.35000 |
| 22 | 0.2 | 1022 | q-learning | 4209 | 4881 | 910 | 0 | -0.06720 |
| 22 | 0.2 | 1022 | baseline | 2935 | 6481 | 584 | 0 | -0.35460 |
| 33 | 0.2 | 1033 | q-learning | 4211 | 4945 | 844 | 0 | -0.07340 |
| 33 | 0.2 | 1033 | baseline | 2950 | 6496 | 554 | 0 | -0.35460 |
| 11 | 0.0 | 1011 | q-learning | 4120 | 4853 | 1027 | 0 | -0.07330 |
| 11 | 0.0 | 1011 | baseline | 2962 | 6462 | 576 | 0 | -0.35000 |
| 22 | 0.0 | 1022 | q-learning | 4187 | 4903 | 910 | 0 | -0.07160 |
| 22 | 0.0 | 1022 | baseline | 2935 | 6481 | 584 | 0 | -0.35460 |
| 33 | 0.0 | 1033 | q-learning | 4174 | 4909 | 917 | 0 | -0.07350 |
| 33 | 0.0 | 1033 | baseline | 2950 | 6496 | 554 | 0 | -0.35460 |

## Learned minus baseline mean reward

| Seed | Epsilon | Delta | Interpretation |
|---:|---:|---:|---|
| 11 | 0.2 | +0.29410 | Higher |
| 22 | 0.2 | +0.28740 | Higher |
| 33 | 0.2 | +0.28120 | Higher |
| 11 | 0.0 | +0.27670 | Higher |
| 22 | 0.0 | +0.28300 | Higher |
| 33 | 0.0 | +0.28110 | Higher |

## Coverage

| Seed | Epsilon | States visited | Both actions tried | Untried state-action pairs |
|---:|---:|---:|---:|---:|
| 11 | 0.2 | 280 | 280 | 160 |
| 22 | 0.2 | 280 | 280 | 160 |
| 33 | 0.2 | 280 | 280 | 160 |
| 11 | 0.0 | 280 | 259 | 181 |
| 22 | 0.0 | 280 | 261 | 179 |
| 33 | 0.0 | 280 | 258 | 182 |

Unexpected cut-offs: 0 (details: [cutoffs.csv](cutoffs.csv)).
Cut-offs are excluded from win/loss/draw and mean reward.
Online Q-learning retains observed nonterminal updates before a cut-off, if any.
Q-values of untried actions are initialized zeros, not evidence of quality.

## Output files

- [Training reward blocks](training_blocks.csv)
- [Training chart](training_mean_reward.png)
- [Frozen-policy evaluation](evaluation.csv)
- [Q-values and state-action visits](q_values.csv)
- [Greedy policy and coverage](greedy_policies.csv)
- [Q-value matrices by usable-ace flag](q_tables.md)
- [Hit/stick matrices by usable-ace flag](policy_tables.md)
- [Cut-offs](cutoffs.csv)

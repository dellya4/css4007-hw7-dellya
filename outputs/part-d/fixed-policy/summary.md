# Part D.1 — Fixed-policy results

**Policy:** hit below 20, stick at 20 or 21. **Seeds:** 11, 22, 33.
**Methods:** estimated model + synchronous fixed-policy evaluation, every-visit MC, TD(0).

A `value` cell is blank when the state has not been observed. A model value is also
blank when it depends on missing successor information; initialized zero is not
presented as an observed estimate. The same saved games are replayed for each learner.

Cut-off episodes are excluded from **all three** learners (they have no complete return).

## Checkpoints

| Seed | Games | Complete | Cut-offs excluded | Observed states | Model sweeps | Converged? | Missing successor states |
|---:|---:|---:|---:|---:|---:|---|---:|
| 11 | 100 | 100 | 0 | 96 | 6 | yes | 0 |
| 11 | 1000 | 1000 | 0 | 243 | 12 | yes | 0 |
| 11 | 10000 | 10000 | 0 | 280 | 11 | yes | 0 |
| 22 | 100 | 100 | 0 | 116 | 6 | yes | 0 |
| 22 | 1000 | 1000 | 0 | 245 | 10 | yes | 0 |
| 22 | 10000 | 10000 | 0 | 280 | 11 | yes | 0 |
| 33 | 100 | 100 | 0 | 118 | 5 | yes | 0 |
| 33 | 1000 | 1000 | 0 | 247 | 11 | yes | 0 |
| 33 | 10000 | 10000 | 0 | 280 | 11 | yes | 0 |

## Comparison: frequently and rarely visited states

Cell format below is `model-based / MC / TD(0)`; missing estimates are `—`.

| Seed | Group | Observation (sum, dealer, ace) | Checkpoint | Visits | Model / MC / TD |
|---:|---|---|---:|---:|---|
| 11 | frequent | (20, 10, 0) | 100 | 6 | +0.3333 / +0.3333 / +0.1729 |
| 11 | frequent | (20, 10, 0) | 1000 | 60 | +0.4667 / +0.4667 / +0.5111 |
| 11 | frequent | (20, 10, 0) | 10000 | 606 | +0.4158 / +0.4158 / +0.4393 |
| 11 | frequent | (19, 10, 0) | 100 | 7 | -0.2952 / -0.2857 / -0.2795 |
| 11 | frequent | (19, 10, 0) | 1000 | 61 | -0.6650 / -0.6885 / -0.7754 |
| 11 | frequent | (19, 10, 0) | 10000 | 447 | -0.7285 / -0.7360 / -0.7231 |
| 11 | frequent | (18, 10, 0) | 100 | 6 | -0.1778 / +0.0000 / -0.1615 |
| 11 | frequent | (18, 10, 0) | 1000 | 43 | -0.6472 / -0.5814 / -0.8187 |
| 11 | frequent | (18, 10, 0) | 10000 | 415 | -0.7589 / -0.7373 / -0.9427 |
| 11 | rare | (4, 6, 0) | 100 | 0 | — / — / — |
| 11 | rare | (4, 6, 0) | 1000 | 1 | -0.6199 / -1.0000 / +0.0000 |
| 11 | rare | (4, 6, 0) | 10000 | 1 | -0.6928 / -1.0000 / +0.0000 |
| 11 | rare | (4, 9, 0) | 100 | 0 | — / — / — |
| 11 | rare | (4, 9, 0) | 1000 | 1 | -0.6530 / +1.0000 / +0.0000 |
| 11 | rare | (4, 9, 0) | 10000 | 1 | -0.4883 / +1.0000 / +0.0000 |
| 11 | rare | (12, 4, 1) | 100 | 0 | — / — / — |
| 11 | rare | (12, 4, 1) | 1000 | 0 | — / — / — |
| 11 | rare | (12, 4, 1) | 10000 | 1 | -0.6660 / -1.0000 / -0.0745 |
| 22 | frequent | (20, 10, 0) | 100 | 4 | +0.5000 / +0.5000 / +0.1729 |
| 22 | frequent | (20, 10, 0) | 1000 | 65 | +0.4000 / +0.4000 / +0.2852 |
| 22 | frequent | (20, 10, 0) | 10000 | 633 | +0.4171 / +0.4171 / +0.0936 |
| 22 | frequent | (18, 10, 0) | 100 | 4 | -1.0000 / -1.0000 / -0.3439 |
| 22 | frequent | (18, 10, 0) | 1000 | 43 | -0.7693 / -0.7907 / -0.8362 |
| 22 | frequent | (18, 10, 0) | 10000 | 444 | -0.7193 / -0.7162 / -0.7817 |
| 22 | frequent | (19, 10, 0) | 100 | 2 | -0.2500 / -0.5000 / -0.0810 |
| 22 | frequent | (19, 10, 0) | 1000 | 46 | -0.8259 / -0.8043 / -0.9286 |
| 22 | frequent | (19, 10, 0) | 10000 | 441 | -0.7742 / -0.7800 / -0.8323 |
| 22 | rare | (4, 2, 0) | 100 | 0 | — / — / — |
| 22 | rare | (4, 2, 0) | 1000 | 0 | — / — / — |
| 22 | rare | (4, 2, 0) | 10000 | 2 | -0.5218 / -1.0000 / -0.0816 |
| 22 | rare | (4, 7, 0) | 100 | 0 | — / — / — |
| 22 | rare | (4, 7, 0) | 1000 | 0 | — / — / — |
| 22 | rare | (4, 7, 0) | 10000 | 2 | -0.6173 / +0.0000 / -0.0979 |
| 22 | rare | (12, 3, 1) | 100 | 1 | +0.0000 / +0.0000 / +0.0000 |
| 22 | rare | (12, 3, 1) | 1000 | 1 | +0.8000 / +0.0000 / +0.0000 |
| 22 | rare | (12, 3, 1) | 10000 | 2 | +0.1799 / -0.5000 / -0.0258 |
| 33 | frequent | (20, 10, 0) | 100 | 5 | +0.8000 / +0.8000 / +0.3285 |
| 33 | frequent | (20, 10, 0) | 1000 | 70 | +0.3714 / +0.3714 / +0.5188 |
| 33 | frequent | (20, 10, 0) | 10000 | 616 | +0.4545 / +0.4545 / +0.4926 |
| 33 | frequent | (19, 10, 0) | 100 | 4 | -0.5500 / -0.5000 / -0.2268 |
| 33 | frequent | (19, 10, 0) | 1000 | 49 | -0.6762 / -0.6531 / -0.6877 |
| 33 | frequent | (19, 10, 0) | 10000 | 496 | -0.7478 / -0.7379 / -0.7858 |
| 33 | frequent | (16, 10, 0) | 100 | 5 | -0.6400 / -0.6000 / -0.3439 |
| 33 | frequent | (16, 10, 0) | 1000 | 37 | -0.6836 / -0.7297 / -0.6228 |
| 33 | frequent | (16, 10, 0) | 10000 | 447 | -0.7454 / -0.7427 / -0.4341 |
| 33 | rare | (5, 3, 0) | 100 | 0 | — / — / — |
| 33 | rare | (5, 3, 0) | 1000 | 0 | — / — / — |
| 33 | rare | (5, 3, 0) | 10000 | 2 | -0.6725 / -1.0000 / -0.1194 |
| 33 | rare | (4, 4, 0) | 100 | 0 | — / — / — |
| 33 | rare | (4, 4, 0) | 1000 | 1 | -0.4952 / -1.0000 / -0.0018 |
| 33 | rare | (4, 4, 0) | 10000 | 3 | -0.3545 / -1.0000 / -0.0781 |
| 33 | rare | (4, 6, 0) | 100 | 0 | — / — / — |
| 33 | rare | (4, 6, 0) | 1000 | 1 | -0.6335 / -1.0000 / -0.0008 |
| 33 | rare | (4, 6, 0) | 10000 | 3 | -0.4608 / -0.3333 / -0.0888 |

For complete numerical details, see [comparison.csv](comparison.csv).
The 10,000-game value matrices are in [value_tables_10000.md](value_tables_10000.md).
All 100/1,000/10,000 checkpoints are in [state_values.csv](state_values.csv).
Observed and UNOBSERVED state-action pairs are listed in
[model_action_coverage.csv](model_action_coverage.csv).

**Interpretation:** Model-based evaluates a model fitted from observed transitions;
Monte Carlo averages complete returns; TD(0) bootstraps after every transition.
Small samples and rare observations can produce different estimates.
No exact reference value is supplied by the assignment. The three methods
evaluate the *same* fixed policy, not a learned policy.

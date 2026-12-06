"""
Run: python q_learning.py
Smoke: python q_learning.py --train-games 200 --eval-games 100 --block-size 100 --output outputs/part-d/q-learning-smoke
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping

ALPHA = 0.1
GAMMA = 1.0
EPSILONS = (0.2, 0.0)
TRAINING_SEEDS = (11, 22, 33)
EVALUATION_SEEDS = {11: 1011, 22: 1022, 33: 1033}
TRAIN_GAMES = 50_000
EVAL_GAMES = 10_000
BLOCK_SIZE = 1_000
MAX_ACTIONS = 100
ACTIONS = (0, 1)
SUMS = range(4, 22)
DEALER_CARDS = range(1, 11)
State = tuple[int, int, int]
Key = tuple[State, int]


@dataclass(frozen=True)
class Episode:
    status: str
    reward: float | None
    steps: int
    exploratory_actions: int = 0
    last_state: State | None = None


def observation_state(observation) -> State:
    """Gymnasium observation only, never env.unwrapped.player/dealer."""
    if len(observation) != 3:
        raise ValueError(f"Expected a 3-item Blackjack observation, got: {observation!r}")
    return int(observation[0]), int(observation[1]), int(bool(observation[2]))


def baseline_action(state: State) -> int:
    return 1 if state[0] < 20 else 0


def select_action(q: Mapping[Key, float], state: State, epsilon: float,
                  rng: random.Random) -> tuple[int, bool]:
    """epsilon-greedy; both random exploration and greedy ties use the seeded RNG."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")
    if rng.random() < epsilon:
        return rng.choice(ACTIONS), True
    best = max(q.get((state, action), 0.0) for action in ACTIONS)
    tied = [action for action in ACTIONS if q.get((state, action), 0.0) == best]
    return rng.choice(tied), False


def update_q(q: dict[Key, float], state: State, action: int, reward: float,
             next_state: State | None, terminated: bool,
             alpha: float = ALPHA, gamma: float = GAMMA) -> dict[str, float]:
    """Ordinary online tabular Q update. Terminal successor has zero continuation."""
    if action not in ACTIONS:
        raise ValueError("Blackjack action must be 0 or 1")
    if not terminated and next_state is None:
        raise ValueError("Nonterminal transition must provide a successor observation")
    old_q = q.get((state, action), 0.0)
    max_next = 0.0 if terminated else max(q.get((next_state, a), 0.0) for a in ACTIONS)
    target = float(reward) + (0.0 if terminated else gamma * max_next)
    error = target - old_q
    new_q = old_q + alpha * error
    q[(state, action)] = new_q
    return {"old_q": old_q, "max_next_q": max_next, "target": target,
            "error": error, "new_q": new_q}


def play_game(env, *, q: Mapping[Key, float] | dict[Key, float] | None,
              rng: random.Random, epsilon: float = 0.0,
              learn: bool = False, visits: Counter | None = None,
              baseline: bool = False, reset_seed: int | None = None,
              max_actions: int = MAX_ACTIONS) -> Episode:
    """Play one game; during evaluation q is read-only and is never updated."""
    if learn and (q is None or baseline or visits is None):
        raise ValueError("Training requires Q-table, visit counter and non-baseline mode")
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    obs, _ = env.reset(seed=reset_seed) if reset_seed is not None else env.reset()
    state = observation_state(obs)
    total = 0.0
    exploratory = 0
    for step in range(1, max_actions + 1):
        if baseline:
            action = baseline_action(state)
            explored = False
        else:
            if q is None:
                raise ValueError("Q-table required for learned policy")
            action, explored = select_action(q, state, epsilon, rng)
        exploratory += int(explored)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        terminated = bool(terminated)
        truncated = bool(truncated)
        cutoff = truncated or (step == max_actions and not terminated)
        total += float(reward)
        if learn:
            visits[(state, action)] += 1
            if not cutoff:
                successor = None if terminated else observation_state(next_obs)
                update_q(q, state, action, float(reward), successor, terminated)
        if cutoff:
            return Episode("cutoff", None, step, exploratory, state)
        if terminated:
            outcome = {1.0: "win", -1.0: "loss", 0.0: "draw"}.get(total)
            if outcome is None:
                raise ValueError(f"Unexpected completed game reward {total!r}")
            return Episode(outcome, total, step, exploratory, state)
        state = observation_state(next_obs)
    raise AssertionError("Action-limit logic must stop the episode")


def new_environment():
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit("Install dependencies: python -m pip install -r requirements.txt") from exc
    return gym.make("Blackjack-v1", natural=False, sab=False)


def train_one(seed: int, epsilon: float, games: int, block_size: int,
              env_factory: Callable = new_environment,
              max_actions: int = MAX_ACTIONS):
    """Fresh Q-table for each seed/epsilon. Seed the environment only once."""
    q: dict[Key, float] = {}
    visits: Counter = Counter()
    rng = random.Random(seed)
    blocks: list[dict] = []
    cutoffs: list[dict] = []
    block_outcomes: Counter = Counter()
    block_explore = 0
    env = env_factory()
    try:
        for game in range(1, games + 1):
            result = play_game(env, q=q, rng=rng, epsilon=epsilon, learn=True,
                               visits=visits, reset_seed=seed if game == 1 else None,
                               max_actions=max_actions)
            block_outcomes[result.status] += 1
            block_explore += result.exploratory_actions
            if result.status == "cutoff":
                cutoffs.append({"phase": "train", "epsilon": epsilon,
                                "training_seed": seed, "evaluation_seed": "",
                                "policy": "q-learning", "game": game,
                                "steps": result.steps, "last_state": str(result.last_state)})
            if game % block_size == 0 or game == games:
                completed = sum(block_outcomes[s] for s in ("win", "loss", "draw"))
                mean = ((block_outcomes["win"] - block_outcomes["loss"]) / completed
                        if completed else None)
                blocks.append({"epsilon": epsilon, "training_seed": seed,
                               "block": len(blocks)+1,
                               "games_start": game - sum(block_outcomes.values()) + 1,
                               "games_end": game, "completed": completed,
                               "cutoffs": block_outcomes["cutoff"],
                               "wins": block_outcomes["win"],
                               "losses": block_outcomes["loss"],
                               "draws": block_outcomes["draw"],
                               "mean_reward": "" if mean is None else mean,
                               "random_exploration_actions": block_explore})
                block_outcomes.clear()
                block_explore = 0
    finally:
        env.close()
    return q, visits, blocks, cutoffs


def evaluate_one(training_seed: int, evaluation_seed: int, epsilon: float,
                 q: Mapping[Key, float], policy: str, games: int,
                 env_factory: Callable = new_environment,
                 max_actions: int = MAX_ACTIONS):
    """Frozen, greedy policy vs fixed baseline; same environment seed for each."""
    if policy not in ("q-learning", "baseline"):
        raise ValueError(f"Unknown policy: {policy}")
    frozen = MappingProxyType(dict(q))
    rng = random.Random(evaluation_seed)
    counts: Counter = Counter()
    cutoffs: list[dict] = []
    env = env_factory()
    try:
        for game in range(1, games + 1):
            result = play_game(env, q=frozen, rng=rng, epsilon=0.0,
                               baseline=(policy == "baseline"), learn=False,
                               reset_seed=evaluation_seed if game == 1 else None,
                               max_actions=max_actions)
            counts[result.status] += 1
            if result.status == "cutoff":
                cutoffs.append({"phase": "evaluation", "epsilon": epsilon,
                                "training_seed": training_seed, "evaluation_seed": evaluation_seed,
                                "policy": policy, "game": game,
                                "steps": result.steps, "last_state": str(result.last_state)})
    finally:
        env.close()
    completed = counts["win"] + counts["loss"] + counts["draw"]
    mean = (counts["win"] - counts["loss"]) / completed if completed else None
    return {"training_seed": training_seed, "epsilon": epsilon,
            "evaluation_seed": evaluation_seed, "policy": policy,
            "wins": counts["win"], "losses": counts["loss"],
            "draws": counts["draw"], "cutoffs": counts["cutoff"],
            "completed": completed, "mean_reward": "" if mean is None else mean}, cutoffs


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def all_states():
    for ace in (0, 1):
        for total in SUMS:
            for dealer in DEALER_CARDS:
                yield total, dealer, ace


def greedy_label(q: Mapping[Key, float], state: State, visits: Counter) -> str:
    if visits[(state, 0)] + visits[(state, 1)] == 0:
        return "UNOBSERVED"
    stick, hit = q.get((state, 0), 0.0), q.get((state, 1), 0.0)
    return "STICK" if stick > hit else "HIT" if hit > stick else "TIE"


def make_tables(seed: int, epsilon: float, q: Mapping[Key, float], visits: Counter):
    q_rows, policy_rows = [], []
    for state in all_states():
        base = {"epsilon": epsilon, "training_seed": seed,
                "player_sum": state[0], "dealer_showing": state[1],
                "usable_ace": state[2]}
        total_visits = visits[(state, 0)] + visits[(state, 1)]
        for action in ACTIONS:
            n = visits[(state, action)]
            q_rows.append({**base, "action": action,
                           "action_name": "stick" if action == 0 else "hit",
                           "q_value": q.get((state, action), 0.0), "visits": n,
                           "source": "observed" if n else "initial_zero_unobserved"})
        policy_rows.append({**base, "stick_visits": visits[(state, 0)],
                            "hit_visits": visits[(state, 1)],
                            "total_state_visits": total_visits,
                            "q_stick": q.get((state, 0), 0.0),
                            "q_hit": q.get((state, 1), 0.0),
                            "greedy_action": greedy_label(q, state, visits)})
    return q_rows, policy_rows


def markdown_matrices(q_rows: list[dict], policy_rows: list[dict], kind: str) -> str:
    """Explicit separate matrices for usable-ace 0/1, all seeds, both epsilons."""
    lines = [f"# HW7 Part D.2 — {'Q-values' if kind == 'q' else 'Greedy hit/stick policies'}", ""]
    if kind == "q":
        lines.extend(["Cell format: `Q(stick) / Q(hit)`; `*` = unobserved action (initial zero).", ""])
    else:
        lines.extend(["H=hit, S=stick, T=tie, ?=unobserved state.", ""])
    for epsilon in EPSILONS:
        for seed in TRAINING_SEEDS:
            for ace in (0, 1):
                lines.extend([f"## epsilon={epsilon}, seed={seed}, usable_ace={ace}", "",
                              "| Player sum | " + " | ".join(map(str, DEALER_CARDS)) + " |",
                              "|---:|" + "---:|" * len(DEALER_CARDS)])
                if kind == "q":
                    look = {(r["player_sum"], r["dealer_showing"], r["usable_ace"], r["action"]): r
                            for r in q_rows if r["epsilon"] == epsilon and r["training_seed"] == seed
                            and r["usable_ace"] == ace}
                else:
                    look = {(r["player_sum"], r["dealer_showing"], r["usable_ace"]): r
                            for r in policy_rows if r["epsilon"] == epsilon and r["training_seed"] == seed
                            and r["usable_ace"] == ace}
                for total in SUMS:
                    cells = []
                    for dealer in DEALER_CARDS:
                        if kind == "q":
                            values = [look[(total, dealer, ace, action)] for action in ACTIONS]
                            cells.append(" / ".join(f'{r["q_value"]:+.3f}{"*" if not r["visits"] else ""}'
                                                    for r in values))
                        else:
                            label = look[(total, dealer, ace)]["greedy_action"]
                            cells.append({"HIT": "H", "STICK": "S", "TIE": "T", "UNOBSERVED": "?"}[label])
                    lines.append(f"| {total} | " + " | ".join(cells) + " |")
                lines.append("")
    return "\n".join(lines)


def save_training_plot(path: Path, blocks: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Matplotlib missing. Install: python -m pip install -r requirements.txt") from exc
    fig, ax = plt.subplots(figsize=(11, 6))
    for epsilon in EPSILONS:
        for seed in TRAINING_SEEDS:
            chosen = [r for r in blocks if r["epsilon"] == epsilon and r["training_seed"] == seed]
            ax.plot([r["games_end"] for r in chosen],
                    [float(r["mean_reward"]) if r["mean_reward"] != "" else float("nan") for r in chosen],
                    label=f"train seed={seed}, epsilon={epsilon}", linewidth=1.3)
    ax.axhline(0, linewidth=0.7, alpha=0.5)
    ax.set(xlabel="Training games", ylabel="Mean reward per training block",
           title="Blackjack: Q-learning training mean reward (not evaluation)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_summary(eval_rows: list[dict], policy_rows: list[dict], cutoff_rows: list[dict],
                 training_games: int, evaluation_games: int, block_size: int) -> str:
    lines = ["# Part D.2 — Q-learning results", "",
             f"Training: {training_games} games per seed / epsilon; evaluation: {evaluation_games} games per policy.",
             f"Seeds: {TRAINING_SEEDS}; evaluation seeds: {EVALUATION_SEEDS}; epsilon: {EPSILONS}.",
             f"Gamma={GAMMA}, alpha={ALPHA}, training blocks={block_size}.",
             "Evaluation uses frozen Q-tables and greedy action selection, with seeded random tie-breaking.",
             "Baseline and learned policies start new environments with the same evaluation seed.", "",
             "## Evaluation (new games, not training data)", "",
             "| Train seed | Epsilon | Eval seed | Policy | Wins | Losses | Draws | Cut-offs | Mean reward |",
             "|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    lookup = {}
    for r in eval_rows:
        mean = r["mean_reward"]
        v = "—" if mean == "" else f"{mean:+.5f}"
        lines.append(f'| {r["training_seed"]} | {r["epsilon"]} | {r["evaluation_seed"]} | '
                     f'{r["policy"]} | {r["wins"]} | {r["losses"]} | {r["draws"]} | '
                     f'{r["cutoffs"]} | {v} |')
        lookup[(r["training_seed"], r["epsilon"], r["policy"])] = r
    lines.extend(["", "## Learned minus baseline mean reward", "",
                  "| Seed | Epsilon | Delta | Interpretation |",
                  "|---:|---:|---:|---|"])
    for epsilon in EPSILONS:
        for seed in TRAINING_SEEDS:
            q = lookup[(seed, epsilon, "q-learning")]["mean_reward"]
            b = lookup[(seed, epsilon, "baseline")]["mean_reward"]
            if q == "" or b == "":
                delta, verdict = "—", "No complete evaluation games"
            else:
                diff = float(q)-float(b)
                delta = f"{diff:+.5f}"
                verdict = "Higher" if diff > 0 else "Lower" if diff < 0 else "Equal"
            lines.append(f"| {seed} | {epsilon} | {delta} | {verdict} |")
    lines.extend(["", "## Coverage", "",
                  "| Seed | Epsilon | States visited | Both actions tried | Untried state-action pairs |",
                  "|---:|---:|---:|---:|---:|"])
    for epsilon in EPSILONS:
        for seed in TRAINING_SEEDS:
            group = [r for r in policy_rows if r["epsilon"] == epsilon and r["training_seed"] == seed]
            visited = sum(1 for r in group if r["total_state_visits"])
            both = sum(1 for r in group if r["stick_visits"] and r["hit_visits"])
            untried = sum(int(r["stick_visits"] == 0)+int(r["hit_visits"] == 0) for r in group)
            lines.append(f"| {seed} | {epsilon} | {visited} | {both} | {untried} |")
    lines.extend(["", f"Unexpected cut-offs: {len(cutoff_rows)} (details: [cutoffs.csv](cutoffs.csv)).",
                  "Cut-offs are excluded from win/loss/draw and mean reward.",
                  "Online Q-learning retains observed nonterminal updates before a cut-off, if any.",
                  "Q-values of untried actions are initialized zeros, not evidence of quality.", "",
                  "## Output files", "",
                  "- [Training reward blocks](training_blocks.csv)",
                  "- [Training chart](training_mean_reward.png)",
                  "- [Frozen-policy evaluation](evaluation.csv)",
                  "- [Q-values and state-action visits](q_values.csv)",
                  "- [Greedy policy and coverage](greedy_policies.csv)",
                  "- [Q-value matrices by usable-ace flag](q_tables.md)",
                  "- [Hit/stick matrices by usable-ace flag](policy_tables.md)",
                  "- [Cut-offs](cutoffs.csv)", ""])
    return "\n".join(lines)


def run_experiments(train_games: int = TRAIN_GAMES, eval_games: int = EVAL_GAMES,
                    block_size: int = BLOCK_SIZE, output: Path | str = "outputs/part-d/q-learning",
                    env_factory: Callable = new_environment,
                    max_actions: int = MAX_ACTIONS):
    if train_games < 1 or eval_games < 1 or block_size < 1:
        raise ValueError("Counts must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    q_rows: list[dict] = []
    policy_rows: list[dict] = []
    block_rows: list[dict] = []
    evaluation_rows: list[dict] = []
    cutoff_rows: list[dict] = []
    for epsilon in EPSILONS:
        for seed in TRAINING_SEEDS:
            print(f"Training: epsilon={epsilon}, seed={seed}, games={train_games} ...", flush=True)
            q, visits, blocks, cutoffs = train_one(seed, epsilon, train_games, block_size,
                                                   env_factory, max_actions)
            block_rows.extend(blocks)
            cutoff_rows.extend(cutoffs)
            q_part, policy_part = make_tables(seed, epsilon, q, visits)
            q_rows.extend(q_part)
            policy_rows.extend(policy_part)
            eval_seed = EVALUATION_SEEDS[seed]
            for policy in ("q-learning", "baseline"):
                result, evaluation_cutoffs = evaluate_one(seed, eval_seed, epsilon, q, policy,
                                                           eval_games, env_factory, max_actions)
                evaluation_rows.append(result)
                cutoff_rows.extend(evaluation_cutoffs)
                print(f"  Evaluation ({policy}): seed={eval_seed}, "
                      f"W/L/D={result['wins']}/{result['losses']}/{result['draws']}, "
                      f"cutoffs={result['cutoffs']}, mean={result['mean_reward']}", flush=True)
    q_fields = ["epsilon", "training_seed", "player_sum", "dealer_showing", "usable_ace",
                "action", "action_name", "q_value", "visits", "source"]
    policy_fields = ["epsilon", "training_seed", "player_sum", "dealer_showing", "usable_ace",
                     "stick_visits", "hit_visits", "total_state_visits", "q_stick", "q_hit", "greedy_action"]
    block_fields = ["epsilon", "training_seed", "block", "games_start", "games_end",
                    "completed", "cutoffs", "wins", "losses", "draws", "mean_reward",
                    "random_exploration_actions"]
    eval_fields = ["training_seed", "epsilon", "evaluation_seed", "policy", "wins",
                   "losses", "draws", "cutoffs", "completed", "mean_reward"]
    cutoff_fields = ["phase", "epsilon", "training_seed", "evaluation_seed", "policy",
                     "game", "steps", "last_state"]
    write_csv(output / "q_values.csv", q_rows, q_fields)
    write_csv(output / "greedy_policies.csv", policy_rows, policy_fields)
    write_csv(output / "training_blocks.csv", block_rows, block_fields)
    write_csv(output / "evaluation.csv", evaluation_rows, eval_fields)
    write_csv(output / "cutoffs.csv", cutoff_rows, cutoff_fields)
    (output / "q_tables.md").write_text(markdown_matrices(q_rows, policy_rows, "q"), encoding="utf-8")
    (output / "policy_tables.md").write_text(markdown_matrices(q_rows, policy_rows, "policy"), encoding="utf-8")
    save_training_plot(output / "training_mean_reward.png", block_rows)
    (output / "summary.md").write_text(make_summary(evaluation_rows, policy_rows, cutoff_rows,
                                                       train_games, eval_games, block_size), encoding="utf-8")
    try:
        import gymnasium as gym
        gym_version = gym.__version__
    except ImportError:
        gym_version = "not installed (mock test)"
    try:
        import matplotlib
        matplotlib_version = matplotlib.__version__
    except ImportError:
        matplotlib_version = "not installed"
    metadata = {"python": platform.python_version(), "gymnasium": gym_version,
                "matplotlib": matplotlib_version, "environment": "Blackjack-v1",
                "natural": False, "sab": False, "gamma": GAMMA, "alpha": ALPHA,
                "epsilons": EPSILONS, "training_seeds": TRAINING_SEEDS,
                "evaluation_seeds": EVALUATION_SEEDS,
                "train_games_per_seed_and_epsilon": train_games,
                "evaluation_games_per_policy_and_seed_and_epsilon": eval_games,
                "training_reward_block_size": block_size,
                "max_player_actions_per_game": max_actions,
                "exploration": "uniform across 0=stick and 1=hit",
                "tie_breaking": "random among maximizers, seeded action RNG",
                "evaluation": "frozen Q, epsilon=0; baseline evaluated with same env seed",
                "cutoffs": "not wins/losses/draws; excluded from mean reward; no update at cutoff step"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved Part D.2 outputs to: {output.resolve()}")
    return evaluation_rows, cutoff_rows


def main():
    parser = argparse.ArgumentParser(description="HW7 Part D.2: Blackjack tabular Q-learning")
    parser.add_argument("--train-games", type=int, default=TRAIN_GAMES)
    parser.add_argument("--eval-games", type=int, default=EVAL_GAMES)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--output", default="outputs/part-d/q-learning")
    args = parser.parse_args()
    run_experiments(args.train_games, args.eval_games, args.block_size, args.output)


if __name__ == "__main__":
    main()

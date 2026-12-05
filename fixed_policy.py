from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GAMMA = 1.0
ALPHA = 0.1
SEEDS = (11, 22, 33)
CHECKPOINTS = (100, 1_000, 10_000)
MAX_ACTIONS = 100
TOL = 1e-6
MAX_SWEEPS = 10_000
ACTIONS = {0: "stick", 1: "hit"}
DISPLAY_SUMS = range(4, 22)


@dataclass(frozen=True)
class Transition:
    state: tuple[int, int, int]
    action: int
    reward: float
    next_state: tuple[int, int, int] | None
    terminal: bool


def as_state(obs) -> tuple[int, int, int]:
    """Accept only the Gymnasium observation triple, never internal cards."""
    assert len(obs) == 3
    return int(obs[0]), int(obs[1]), int(bool(obs[2]))


def fixed_action(state: tuple[int, int, int]) -> int:
    return 1 if state[0] < 20 else 0


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_games(
    log_path: Path, summary_path: Path, *, seeds=SEEDS,
    game_count: int = 10_000, max_actions: int = MAX_ACTIONS,
    env_factory: Callable | None = None,
) -> None:
    """Collect episodes ONCE for each seed, before any learner reads them."""
    if env_factory is None:
        try:
            import gymnasium as gym
        except ImportError as e:
            raise SystemExit("Install Gymnasium: python -m pip install 'gymnasium>=1.1,<2'") from e
        env_factory = lambda: gym.make("Blackjack-v1", natural=False, sab=False)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "seed", "game", "step", "player_sum", "dealer_showing", "usable_ace",
        "action", "reward", "next_player_sum", "next_dealer_showing",
        "next_usable_ace", "next_state", "terminated", "truncated", "cutoff",
    ]
    summaries = []
    with log_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for seed in seeds:
            env = env_factory()
            try:
                for game in range(1, game_count + 1):
                    observation, _ = (env.reset(seed=int(seed)) if game == 1 else env.reset())
                    state = as_state(observation)
                    game_reward = 0.0
                    status = None
                    for step in range(1, max_actions + 1):
                        action = fixed_action(state)
                        obs2, reward, terminated, truncated, _ = env.step(action)
                        terminated = bool(terminated)
                        truncated = bool(truncated)
                        cutoff = truncated or (step == max_actions and not terminated)
                        successor = as_state(obs2)
                        next_label = "CUTOFF" if cutoff else ("END" if terminated else "OBS")
                        writer.writerow({
                            "seed": seed, "game": game, "step": step,
                            "player_sum": state[0], "dealer_showing": state[1],
                            "usable_ace": state[2], "action": action, "reward": float(reward),
                            "next_player_sum": "" if next_label != "OBS" else successor[0],
                            "next_dealer_showing": "" if next_label != "OBS" else successor[1],
                            "next_usable_ace": "" if next_label != "OBS" else successor[2],
                            "next_state": next_label,
                            "terminated": int(terminated), "truncated": int(truncated),
                            "cutoff": int(cutoff),
                        })
                        game_reward += float(reward)
                        if cutoff:
                            status = "cutoff"
                            break
                        if terminated:
                            status = {1.0: "win", -1.0: "loss", 0.0: "draw"}.get(game_reward)
                            if status is None:
                                raise ValueError(f"Unexpected completed reward: {game_reward}")
                            break
                        state = successor
                    if status is None:
                        raise RuntimeError("Episode did not finish or reach the safety limit")
                    summaries.append({
                        "seed": seed, "game": game, "actions": step,
                        "status": status, "reward": "" if status == "cutoff" else game_reward,
                        "excluded_from_learning": int(status == "cutoff"),
                    })
            finally:
                env.close()
    write_csv(summary_path, ["seed", "game", "actions", "status", "reward", "excluded_from_learning"], summaries)


def load_complete_games(log_path: Path):
    """Replay SAVED rows, not re-simulated games. Exclude any truncated episode."""
    games = defaultdict(list)
    with log_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (int(row["seed"]), int(row["game"]))
            state = int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"])
            label = row["next_state"]
            successor = (int(row["next_player_sum"]), int(row["next_dealer_showing"]),
                         int(row["next_usable_ace"])) if label == "OBS" else None
            trans = Transition(state, int(row["action"]), float(row["reward"]),
                               successor, row["terminated"] == "1")
            games[key].append((int(row["step"]), trans, label))
    by_seed = defaultdict(list)
    excluded = Counter()
    for (seed, game), events in sorted(games.items()):
        events.sort(key=lambda item: item[0])
        if [i for i, _, _ in events] != list(range(1, len(events) + 1)):
            raise ValueError(f"Nonconsecutive steps: seed {seed}, game {game}")
        if events[-1][2] != "END":
            excluded[seed] += 1
            by_seed[seed].append(None)
            continue
        episode = [event[1] for event in events]
        if any(t.action != fixed_action(t.state) for t in episode):
            raise ValueError(f"Not a fixed-policy episode: seed {seed}, game {game}")
        if any(episode[i].next_state != episode[i+1].state for i in range(len(episode)-1)):
            raise ValueError("Episode contains inconsistent successor observations")
        by_seed[seed].append(episode)
    return dict(by_seed), excluded


class FixedPolicyLearners:
    def __init__(self, alpha=ALPHA, gamma=GAMMA):
        self.alpha, self.gamma = alpha, gamma
        self.visits = Counter()
        self.outcomes = Counter()  # (state, next_state, reward): count
        self.mc_sum = defaultdict(float)
        self.mc_visits = Counter()
        self.td_values = defaultdict(float)

    def observe_episode(self, episode: list[Transition]):
        for tr in episode:
            self.visits[tr.state] += 1
            self.outcomes[(tr.state, tr.next_state, tr.reward)] += 1
            old = self.td_values[tr.state]
            successor_value = 0.0 if tr.terminal else self.td_values[tr.next_state]
            target = tr.reward + self.gamma * successor_value
            self.td_values[tr.state] = old + self.alpha * (target - old)

        future_return = 0.0
        for tr in reversed(episode):
            future_return = tr.reward + self.gamma * future_return
            self.mc_visits[tr.state] += 1
            self.mc_sum[tr.state] += future_return

    def learned_model(self):
        """Empirical probabilities/rewards for observed FIXED-policy actions."""
        reward_groups = defaultdict(lambda: [0, 0.0])
        for (state, successor, reward), count in self.outcomes.items():
            reward_groups[(state, successor)][0] += count
            reward_groups[(state, successor)][1] += reward * count
        model = defaultdict(list)
        rows = []
        for (state, successor), (count, reward_sum) in sorted(
            reward_groups.items(), key=lambda x: (x[0][0], (x[0][1] is None), str(x[0][1]))
        ):
            total = self.visits[state]
            p = count / total
            mean_reward = reward_sum / count
            model[state].append((successor, p, mean_reward))
            rows.append({
                "player_sum": state[0], "dealer_showing": state[1], "usable_ace": state[2],
                "action": ACTIONS[fixed_action(state)],
                "next_state": "END" if successor is None else str(successor),
                "count": count, "total_state_action_count": total,
                "probability": p, "mean_reward": mean_reward,
            })
        return dict(model), rows

    def evaluate_model(self, tolerance=TOL, max_sweeps=MAX_SWEEPS):
        model, rows = self.learned_model()
        observed = set(model)
        missing = {s for s, edges in model.items()
                   if any(nxt is not None and nxt not in observed for nxt, _, _ in edges)}
        while True:
            expanded = missing | {s for s, edges in model.items()
                                  if any(nxt in missing for nxt, _, _ in edges if nxt is not None)}
            if expanded == missing:
                break
            missing = expanded
        known = observed - missing
        values = {s: 0.0 for s in known}
        if not known:
            return {}, rows, 0, 0.0, True, missing
        delta = float("inf")
        converged = False
        sweeps = 0
        for sweep in range(1, max_sweeps + 1):
            new = {s: sum(p * (reward + (self.gamma * values[nxt] if nxt is not None else 0))
                          for nxt, p, reward in model[s]) for s in known}
            delta = max(abs(new[s] - values[s]) for s in known)
            values = new
            sweeps = sweep
            if delta < tolerance:
                converged = True
                break
        return values, rows, sweeps, delta, converged, missing

    def value_for(self, method: str, state, model_values):
        if not self.visits[state]:
            return None
        if method == "model-based":
            return model_values.get(state)
        if method == "monte-carlo":
            return self.mc_sum[state] / self.mc_visits[state]
        if method == "td0":
            return self.td_values[state]
        raise KeyError(method)


def all_states():
    for ace in (0, 1):
        for total in DISPLAY_SUMS:
            for dealer in range(1, 11):
                yield total, dealer, ace


def fvalue(x, decimals=4):
    return "—" if x is None else f"{x:+.{decimals}f}"


def markdown_tables(rows):
    """Human-readable 10k checkpoint tables; each cell shows value and visits."""
    lines = ["# Fixed-policy state-value tables (10,000 games)",
             "Cell format: `value (n=visits)`. `—` means unobserved; `?` means missing successor information.",
             "The long-form CSV contains all seeds, methods and checkpoints.", ""]
    lookup = {(r["seed"], r["checkpoint"], r["method"], r["usable_ace"],
               r["player_sum"], r["dealer_showing"]): r for r in rows}
    for seed in SEEDS:
        for method in ("model-based", "monte-carlo", "td0"):
            for ace in (0, 1):
                lines += [f"## Seed {seed} — {method} — usable ace: {'yes' if ace else 'no'}", ""]
                lines.append("| Player sum | " + " | ".join(str(d) for d in range(1, 11)) + " |")
                lines.append("|---:|" + "---:|" * 10)
                for total in DISPLAY_SUMS:
                    cells = []
                    for dealer in range(1, 11):
                        row = lookup[seed, 10000, method, ace, total, dealer]
                        n = int(row["visits"])
                        cells.append((fvalue(float(row["value"]), 3) if row["value"] != ""
                                      else ("?" if n else "—")) + f" (n={n})")
                    lines.append(f"| {total} | " + " | ".join(cells) + " |")
                lines.append("")
    return "\n".join(lines) + "\n"


def run_analysis(log_path: Path, out: Path, *, seeds=SEEDS, checkpoints=CHECKPOINTS):
    episodes_by_seed, excluded = load_complete_games(log_path)
    model_rows, state_rows, metrics_rows, comparison_rows, coverage_rows = [], [], [], [], []
    snapshots = {}
    for seed in seeds:
        episodes = episodes_by_seed[seed]
        if len(episodes) < max(checkpoints):
            raise ValueError(f"Seed {seed} has only {len(episodes)} games")
        learner = FixedPolicyLearners()
        for game_num, episode in enumerate(episodes, 1):
            if episode is not None:
                learner.observe_episode(episode)
            if game_num not in checkpoints:
                continue
            values, transitions, sweeps, delta, converged, missing = learner.evaluate_model()
            for row in transitions:
                model_rows.append({"seed": seed, "checkpoint": game_num, **row})
            for state in all_states():
                for action in (0, 1):
                    count = learner.visits[state] if action == fixed_action(state) else 0
                    coverage_rows.append({
                        "seed": seed, "checkpoint": game_num,
                        "player_sum": state[0], "dealer_showing": state[1],
                        "usable_ace": state[2], "action": ACTIONS[action],
                        "is_fixed_policy_action": int(action == fixed_action(state)),
                        "count": count, "observed": int(count > 0),
                    })
            metrics_rows.append({
                "seed": seed, "checkpoint": game_num,
                "completed_games": game_num - sum(e is None for e in episodes[:game_num]),
                "excluded_cutoffs": sum(e is None for e in episodes[:game_num]),
                "model_observed_states": len(learner.visits),
                "model_sweeps": sweeps, "last_delta": delta,
                "model_converged": int(converged),
                "states_missing_successor_info": len(missing),
                "unobserved_grid_states": sum(s not in learner.visits for s in all_states()),
            })
            for state in all_states():
                for method in ("model-based", "monte-carlo", "td0"):
                    value = learner.value_for(method, state, values)
                    state_rows.append({
                        "seed": seed, "checkpoint": game_num, "method": method,
                        "player_sum": state[0], "dealer_showing": state[1], "usable_ace": state[2],
                        "visits": learner.visits[state],
                        "value": "" if value is None else value,
                        "status": "unobserved" if learner.visits[state] == 0 else (
                            "unknown_successor" if method == "model-based" and state in missing
                            else "observed"),
                    })
            snapshots[(seed, game_num)] = (learner.visits.copy(), dict(values),
                                           dict(learner.mc_sum), learner.mc_visits.copy(),
                                           dict(learner.td_values))
        counts = snapshots[(seed, max(checkpoints))][0]
        observed_states = [s for s, n in counts.items() if n]
        frequent = sorted(observed_states, key=lambda s: (-counts[s], s))[:3]
        rare = sorted(observed_states, key=lambda s: (counts[s], s))[:3]
        for kind, chosen in (("frequent", frequent), ("rare", rare)):
            for s in chosen:
                for checkpoint in checkpoints:
                    visits, mb, mc_sums, mc_n, td = snapshots[(seed, checkpoint)]
                    for method, val in (("model-based", mb.get(s)),
                                        ("monte-carlo", mc_sums.get(s, 0)/mc_n[s] if mc_n[s] else None),
                                        ("td0", td.get(s) if visits[s] else None)):
                        comparison_rows.append({
                            "seed": seed, "frequency_group": kind, "checkpoint": checkpoint,
                            "player_sum": s[0], "dealer_showing": s[1], "usable_ace": s[2],
                            "method": method, "visits": visits[s],
                            "value": "" if val is None else val,
                        })

    write_csv(out / "model_transitions.csv",
              ["seed", "checkpoint", "player_sum", "dealer_showing", "usable_ace",
               "action", "next_state", "count", "total_state_action_count", "probability", "mean_reward"], model_rows)
    write_csv(out / "model_action_coverage.csv",
              ["seed", "checkpoint", "player_sum", "dealer_showing", "usable_ace",
               "action", "is_fixed_policy_action", "count", "observed"], coverage_rows)
    write_csv(out / "state_values.csv",
              ["seed", "checkpoint", "method", "player_sum", "dealer_showing", "usable_ace",
               "visits", "value", "status"], state_rows)
    write_csv(out / "checkpoint_metrics.csv",
              ["seed", "checkpoint", "completed_games", "excluded_cutoffs",
               "model_observed_states", "model_sweeps", "last_delta", "model_converged",
               "states_missing_successor_info", "unobserved_grid_states"], metrics_rows)
    write_csv(out / "comparison.csv",
              ["seed", "frequency_group", "checkpoint", "player_sum", "dealer_showing",
               "usable_ace", "method", "visits", "value"], comparison_rows)
    if 10_000 in checkpoints and tuple(seeds) == SEEDS:
        (out / "value_tables_10000.md").write_text(markdown_tables(state_rows), encoding="utf-8")
    report = ["# Part D.1 — Fixed-policy results", "",
              "**Policy:** hit below 20, stick at 20 or 21. **Seeds:** 11, 22, 33.",
              "**Methods:** estimated model + synchronous fixed-policy evaluation, every-visit MC, TD(0).", "",
              "A `value` cell is blank when the state has not been observed. A model value is also",
              "blank when it depends on missing successor information; initialized zero is not",
              "presented as an observed estimate. The same saved games are replayed for each learner.", "",
              "Cut-off episodes are excluded from **all three** learners (they have no complete return).", "",
              "## Checkpoints", "",
              "| Seed | Games | Complete | Cut-offs excluded | Observed states | Model sweeps | Converged? | Missing successor states |",
              "|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in metrics_rows:
        report.append(f"| {r['seed']} | {r['checkpoint']} | {r['completed_games']} | "
                      f"{r['excluded_cutoffs']} | {r['model_observed_states']} | "
                      f"{r['model_sweeps']} | {'yes' if r['model_converged'] else 'NO'} | "
                      f"{r['states_missing_successor_info']} |")
    report.extend(["", "## Comparison: frequently and rarely visited states", "",
                   "Cell format below is `model-based / MC / TD(0)`; missing estimates are `—`.", "",
                   "| Seed | Group | Observation (sum, dealer, ace) | Checkpoint | Visits | Model / MC / TD |",
                   "|---:|---|---|---:|---:|---|"])
    for seed in seeds:
        counts = snapshots[(seed, max(checkpoints))][0]
        states = [s for s, n in counts.items() if n]
        frequent = sorted(states, key=lambda s: (-counts[s], s))[:3]
        rare = sorted(states, key=lambda s: (counts[s], s))[:3]
        for group, selected in (("frequent", frequent), ("rare", rare)):
            for state in selected:
                for cp in checkpoints:
                    visits, mb, mc_sums, mc_n, td = snapshots[(seed, cp)]
                    v_model = mb.get(state)
                    v_mc = mc_sums.get(state, 0) / mc_n[state] if mc_n[state] else None
                    v_td = td.get(state) if visits[state] else None
                    vals = " / ".join(fvalue(x) for x in (v_model, v_mc, v_td))
                    report.append(f"| {seed} | {group} | {state} | {cp} | {visits[state]} | {vals} |")
    report.extend(["", "For complete numerical details, see [comparison.csv](comparison.csv).",
                   "The 10,000-game value matrices are in [value_tables_10000.md](value_tables_10000.md).",
                   "All 100/1,000/10,000 checkpoints are in [state_values.csv](state_values.csv).",
                   "Observed and UNOBSERVED state-action pairs are listed in",
                   "[model_action_coverage.csv](model_action_coverage.csv).", "",
                   "**Interpretation:** Model-based evaluates a model fitted from observed transitions;",
                   "Monte Carlo averages complete returns; TD(0) bootstraps after every transition.",
                   "Small samples and rare observations can produce different estimates.",
                   "No exact reference value is supplied by the assignment. The three methods",
                   "evaluate the *same* fixed policy, not a learned policy.", ""])
    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    return metrics_rows


def main():
    parser = argparse.ArgumentParser(description="HW7 Part D.1: fixed-policy Blackjack learning")
    parser.add_argument("--games", type=int, default=10_000,
                        help="Games per seed; use 10000 for final assignment output")
    parser.add_argument("--output", default="outputs/part-d/fixed-policy")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = tuple(c for c in CHECKPOINTS if c <= args.games)
    if args.games not in checkpoints:
        checkpoints += (args.games,)
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit("Gymnasium missing. Install with: python -m pip install -r requirements.txt") from exc
    meta = {"python": platform.python_version(), "gymnasium": gym.__version__,
            "environment": "Blackjack-v1", "natural": False, "sab": False,
            "seeds": SEEDS, "games_per_seed": args.games,
            "checkpoints": checkpoints, "gamma": GAMMA, "alpha": ALPHA,
            "fixed_policy": "hit below 20; otherwise stick",
            "max_player_actions_per_game": MAX_ACTIONS,
            "model_tolerance": TOL, "model_max_sweeps": MAX_SWEEPS}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Step 1/2: collecting shared Gymnasium games...")
    collect_games(out / "game_logs.csv", out / "game_summary.csv", game_count=args.games)
    print("Step 2/2: replaying identical games through three learners...")
    rows = run_analysis(out / "game_logs.csv", out, checkpoints=checkpoints)
    for r in rows:
        print(f"Seed {r['seed']}: {r['checkpoint']:5d} games | completed={r['completed_games']:5d} | "
              f"cutoffs={r['excluded_cutoffs']} | states={r['model_observed_states']:3d} | "
              f"model sweeps={r['model_sweeps']:4d} | converged={bool(r['model_converged'])}")
    print(f"Saved Part D.1 results to: {out.resolve()}")


if __name__ == "__main__":
    main()

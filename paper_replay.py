from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs" / "paper-replay"
GAMMA = Fraction(1)
ALPHA = Fraction(1, 10)
ACTIONS = (0, 1)
ACTION_NAME = {0: "stick", 1: "hit"}


@dataclass(frozen=True)
class Transition:
    game: int
    step: int
    state: str
    action: int
    next_state: str
    reward: Fraction
    terminated: bool


def fraction(value: str | int | Fraction) -> Fraction:
    return Fraction(value)


def exact(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    denominator = value.denominator
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    if denominator == 1:
        with localcontext() as ctx:
            ctx.prec = 40
            return format(Decimal(value.numerator) / Decimal(value.denominator), "f")
    return f"{value.numerator}/{value.denominator}"


def approx(value: Fraction) -> str:
    with localcontext() as ctx:
        ctx.prec = 24
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def save_csv(name: str, rows: Iterable[dict], columns: list[str]) -> None:
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_inputs() -> tuple[dict[str, dict], list[list[Transition]]]:
    with (DATA / "states.csv").open(newline="", encoding="utf-8-sig") as f:
        state_rows = list(csv.DictReader(f))
    states = {row["label"]: row for row in state_rows}
    if set(states) != set("ABCDE"):
        raise ValueError(f"Expected exactly states A–E, found {sorted(states)}")

    with (DATA / "paper-games.csv").open(newline="", encoding="utf-8-sig") as f:
        history_rows = list(csv.DictReader(f))
    games_dict: dict[int, list[Transition]] = defaultdict(list)
    for row in history_rows:
        terminal = row["terminated"].lower() == "true"
        transition = Transition(
            game=int(row["game"]), step=int(row["step"]),
            state=row["state"], action=int(row["action"]),
            next_state=row["next_state"], reward=Fraction(row["reward"]),
            terminated=terminal,
        )
        if transition.action not in ACTIONS or transition.state not in states:
            raise ValueError(f"Invalid action or state: {transition}")
        if transition.terminated != (transition.next_state == "END"):
            raise ValueError(f"Inconsistent terminal transition: {transition}")
        if not terminal and transition.next_state not in states:
            raise ValueError(f"Unknown next state: {transition}")
        expected_action = 1 if int(states[transition.state]["player_sum"]) < 20 else 0
        if transition.action != expected_action:
            raise ValueError(f"Not a fixed-policy action: {transition}")
        games_dict[transition.game].append(transition)

    if sorted(games_dict) != [1, 2, 3, 4] or len(history_rows) != 8:
        raise ValueError("Part C must replay the original 4 games with exactly 8 transitions")
    games = [sorted(games_dict[g], key=lambda t: t.step) for g in range(1, 5)]
    for game in games:
        if [t.step for t in game] != list(range(1, len(game) + 1)):
            raise ValueError(f"Nonconsecutive steps in game {game[0].game}")
        if not game[-1].terminated or any(t.terminated for t in game[:-1]):
            raise ValueError(f"Invalid episode end in game {game[0].game}")
        for first, second in zip(game, game[1:]):
            if first.next_state != second.state:
                raise ValueError(f"Broken transition chain in game {first.game}")
    return states, games


def model_based(states: dict[str, dict], games: list[list[Transition]]):
    observations: dict[tuple[str, int, str], list[Fraction]] = defaultdict(list)
    action_counts: Counter = Counter()
    for game in games:
        for t in game:
            observations[(t.state, t.action, t.next_state)].append(t.reward)
            action_counts[(t.state, t.action)] += 1

    model = {}
    model_rows = []
    for state, action, next_state in sorted(observations):
        rewards = observations[(state, action, next_state)]
        p = Fraction(len(rewards), action_counts[(state, action)])
        mean_reward = sum(rewards, Fraction(0)) / len(rewards)
        model[(state, action, next_state)] = (p, mean_reward)
        model_rows.append({
            "state": state, "action": ACTION_NAME[action], "next_state": next_state,
            "outcome_count": len(rewards), "state_action_count": action_counts[(state, action)],
            "probability_exact": exact(p), "probability_decimal": approx(p),
            "observed_rewards": ";".join(exact(r) for r in rewards),
            "mean_reward_exact": exact(mean_reward), "mean_reward_decimal": approx(mean_reward),
        })

    unobserved = [
        {"state": state, "action": ACTION_NAME[action], "status": "UNOBSERVED"}
        for state in sorted(states) for action in ACTIONS if (state, action) not in action_counts
    ]
    save_csv("model_transitions.csv", model_rows, [
        "state", "action", "next_state", "outcome_count", "state_action_count",
        "probability_exact", "probability_decimal", "observed_rewards",
        "mean_reward_exact", "mean_reward_decimal",
    ])
    save_csv("model_unobserved.csv", unobserved, ["state", "action", "status"])

    old = {state: Fraction(0) for state in states}
    sweeps = {}
    sweep_rows = []
    for sweep in (1, 2):
        new = {}
        for state, info in sorted(states.items()):
            action = 1 if int(info["player_sum"]) < 20 else 0
            if (state, action) not in action_counts:
                raise ValueError(f"Policy action unobserved for {state}: don't invent model values")
            new[state] = sum((
                probability * (reward + GAMMA * (old[next_state] if next_state != "END" else 0))
                for (s, a, next_state), (probability, reward) in model.items()
                if s == state and a == action
            ), Fraction(0))
            sweep_rows.append({
                "sweep": sweep, "state": state, "policy_action": ACTION_NAME[action],
                "value_exact": exact(new[state]), "value_decimal": approx(new[state]),
            })
        sweeps[sweep] = new
        old = new
    save_csv("model_sweeps.csv", sweep_rows,
             ["sweep", "state", "policy_action", "value_exact", "value_decimal"])
    return model_rows, unobserved, sweeps


def direct_evaluation(states: dict[str, dict], games: list[list[Transition]]):
    returns: dict[str, list[Fraction]] = {s: [] for s in states}
    visit_rows = []
    for game in games:
        G = Fraction(0)
        recorded = []
        for t in reversed(game):
            G = t.reward + GAMMA * G
            recorded.append((t, G))
        for t, G in reversed(recorded):
            returns[t.state].append(G)
            visit_rows.append({
                "game": t.game, "step": t.step, "state": t.state,
                "return_exact": exact(G), "return_decimal": approx(G),
            })
    values = {}
    summary_rows = []
    for s in sorted(states):
        count = len(returns[s])
        value = sum(returns[s], Fraction(0)) / count if count else None
        values[s] = value
        summary_rows.append({
            "state": s, "visits": count,
            "all_returns_exact": ";".join(map(exact, returns[s])),
            "value_exact": exact(value) if value is not None else "UNOBSERVED",
            "value_decimal": approx(value) if value is not None else "",
        })
    save_csv("mc_visits.csv", visit_rows,
             ["game", "step", "state", "return_exact", "return_decimal"])
    save_csv("mc_summary.csv", summary_rows,
             ["state", "visits", "all_returns_exact", "value_exact", "value_decimal"])
    return visit_rows, summary_rows, values


def td_learning(states: dict[str, dict], games: list[list[Transition]]):
    values = {s: Fraction(0) for s in states}
    updates = []
    summary = {}
    for pass_num in (1, 2):
        update_number = 0
        for game in games:
            for t in game:
                update_number += 1
                old = values[t.state]
                next_value = Fraction(0) if t.terminated else values[t.next_state]
                target = t.reward + GAMMA * next_value
                error = target - old
                new = old + ALPHA * error
                values[t.state] = new
                updates.append({
                    "pass": pass_num, "update": update_number, "game": t.game,
                    "step": t.step, "state": t.state, "action": ACTION_NAME[t.action],
                    "next_state": t.next_state, "old_value": exact(old),
                    "reward": exact(t.reward), "successor_value": exact(next_value),
                    "target": exact(target), "td_error": exact(error),
                    "new_value": exact(new),
                })
        summary[pass_num] = dict(values)
    save_csv("td_updates.csv", updates, [
        "pass", "update", "game", "step", "state", "action", "next_state",
        "old_value", "reward", "successor_value", "target", "td_error", "new_value",
    ])
    save_csv("td_summary.csv", [
        {"pass": p, "state": s, "value_exact": exact(v), "value_decimal": approx(v)}
        for p, table in summary.items() for s, v in sorted(table.items())
    ], ["pass", "state", "value_exact", "value_decimal"])
    return updates, summary


def q_learning(states: dict[str, dict], games: list[list[Transition]]):
    q = {(state, action): Fraction(0) for state in states for action in ACTIONS}
    updates = []
    summary = {}
    for pass_num in (1, 2):
        update_number = 0
        for game in games:
            for t in game:
                update_number += 1
                old = q[(t.state, t.action)]
                best_next = Fraction(0) if t.terminated else max(q[(t.next_state, a)] for a in ACTIONS)
                target = t.reward + GAMMA * best_next
                error = target - old
                new = old + ALPHA * error
                q[(t.state, t.action)] = new
                updates.append({
                    "pass": pass_num, "update": update_number, "game": t.game,
                    "step": t.step, "state": t.state, "action": ACTION_NAME[t.action],
                    "next_state": t.next_state, "old_q": exact(old),
                    "reward": exact(t.reward), "max_next_q": exact(best_next),
                    "target": exact(target), "td_error": exact(error),
                    "new_q": exact(new),
                })
        summary[pass_num] = dict(q)
    save_csv("q_updates.csv", updates, [
        "pass", "update", "game", "step", "state", "action", "next_state",
        "old_q", "reward", "max_next_q", "target", "td_error", "new_q",
    ])
    visits = Counter((t.state, t.action) for game in games for t in game)
    final_rows = []
    for s in sorted(states):
        best = max(q[(s, action)] for action in ACTIONS)
        greedy = [ACTION_NAME[a] for a in ACTIONS if q[(s, a)] == best]
        for action in ACTIONS:
            val = q[(s, action)]
            final_rows.append({
                "state": s, "action": ACTION_NAME[action], "q_exact": exact(val),
                "q_decimal": approx(val), "visits_in_one_pass": visits[(s, action)],
                "total_replay_updates": 2 * visits[(s, action)],
                "observed": "yes" if visits[(s, action)] else "no (initial zero)",
                "greedy_actions": "/".join(greedy),
                "is_tie": "yes" if len(greedy) > 1 else "no",
            })
    save_csv("q_final.csv", final_rows, [
        "state", "action", "q_exact", "q_decimal", "visits_in_one_pass",
        "total_replay_updates", "observed", "greedy_actions", "is_tie",
    ])
    return updates, summary, final_rows


def compare_with_paper(sweeps, mc_values, td_updates, q_updates, final_q):
    paper_model = {s: (Fraction(-1, 3) if s == "A" else Fraction(0)) for s in "ABCDE"}
    paper_mc = dict(paper_model)
    paper_td = {
        1: ["0", "0.1", "-0.1", "0", "0", "0", "-0.08", "-0.01"],
        2: ["-0.073", "0.091", "-0.1657", "0", "0", "0", "-0.14003", "-0.0181"],
    }
    paper_q = {
        1: ["0", "0.1", "-0.1", "0", "0", "0", "-0.08", "-0.01"],
        2: ["-0.072", "0.091", "-0.1648", "0", "0", "0", "-0.13922", "-0.0181"],
    }
    paper_q_final = {
        ("A", 0): "0", ("A", 1): "-0.13922",
        ("B", 0): "-0.0181", ("B", 1): "0",
        ("C", 0): "0", ("C", 1): "0",
        ("D", 0): "0", ("D", 1): "0",
        ("E", 0): "0", ("E", 1): "0",
    }
    comparisons = []

    def add(method: str, state_action: str, step: str, paper: Fraction, calculated: Fraction):
        diff = calculated - paper
        comparisons.append({
            "method": method, "state_or_state_action": state_action,
            "sweep_pass_update": step, "paper_result": exact(paper),
            "program_result": exact(calculated), "difference": exact(diff),
            "explanation": "match" if diff == 0 else "DISCREPANCY: inspect paper and code",
        })

    for sweep in (1, 2):
        for s in "ABCDE":
            add("Model-Based", s, f"sweep {sweep}", paper_model[s], sweeps[sweep][s])
    for s in "ABCDE":
        add("Direct Evaluation", s, "one pass", paper_mc[s], mc_values[s])
    for method, updates, expected, target_field in (
        ("TD(0)", td_updates, paper_td, "new_value"),
        ("Q-Learning", q_updates, paper_q, "new_q"),
    ):
        for u in updates:
            reference = Fraction(expected[u["pass"]][u["update"] - 1])
            add(method, u["state"] + "/" + u["action"],
                f"pass {u['pass']}; game {u['game']}; update {u['update']}",
                reference, Fraction(u[target_field]))
    for row in final_q:
        key = (row["state"], 0 if row["action"] == "stick" else 1)
        add("Q-Learning final", row["state"] + "/" + row["action"],
            "pass 2 final", Fraction(paper_q_final[key]), Fraction(row["q_exact"]))

    save_csv("paper_comparison.csv", comparisons, [
        "method", "state_or_state_action", "sweep_pass_update", "paper_result",
        "program_result", "difference", "explanation",
    ])
    mismatches = [row for row in comparisons if row["difference"] != "0"]
    return comparisons, mismatches


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    states, games = read_inputs()
    model_rows, unobserved, sweeps = model_based(states, games)
    mc_visits, mc_rows, mc_values = direct_evaluation(states, games)
    td_updates, td_summary = td_learning(states, games)
    q_updates, q_summary, final_q = q_learning(states, games)
    comparisons, mismatches = compare_with_paper(
        sweeps, mc_values, td_updates, q_updates, final_q)

    report = []
    def show(line: str = ""):
        report.append(line)
        print(line)

    show("Blackjack histories")
    show("Parameters: gamma=1, alpha=0.1, initial V/Q=0, policy=hit below 20")
    show("Note: fractions are exact internally. Paper reference is the worked Part B transcription.")
    show("\n1. MODEL-BASED: counts, probabilities, rewards")
    for row in model_rows:
        show(f"  ({row['state']}, {row['action']}) -> {row['next_state']}: "
             f"count={row['outcome_count']}/{row['state_action_count']}, "
             f"P={row['probability_exact']}, mean_reward={row['mean_reward_exact']}, "
             f"rewards=[{row['observed_rewards']}]")
    show("  Unobserved state-actions: " + ", ".join(
        f"{r['state']}/{r['action']}" for r in unobserved))
    for p in (1, 2):
        show(f"  Synchronous policy evaluation sweep {p}: " + ", ".join(
            f"{s}={exact(sweeps[p][s])}" for s in "ABCDE"))
    show("\n2. EVERY-VISIT DIRECT EVALUATION: each observed return")
    for u in mc_visits:
        show(f"  Game {u['game']} step {u['step']}: V sample for {u['state']} = {u['return_exact']}")
    for row in mc_rows:
        show(f"  {row['state']}: returns=[{row['all_returns_exact']}], "
             f"visits={row['visits']}, average={row['value_exact']}")
    show("\n3. TD(0): every update, two passes")
    for u in td_updates:
        show(f"  Pass {u['pass']} G{u['game']} step {u['step']}: "
             f"{u['state']} -> {u['next_state']}; old={u['old_value']}, "
             f"r={u['reward']}, nextV={u['successor_value']}, "
             f"target={u['target']}, error={u['td_error']}, new={u['new_value']}")
    for p in (1, 2):
        show(f"  End of pass {p}: " + ", ".join(
            f"{s}={exact(td_summary[p][s])}" for s in "ABCDE"))
    show("\n4. Q-LEARNING: every update, two passes")
    for u in q_updates:
        show(f"  Pass {u['pass']} G{u['game']} step {u['step']}: "
             f"{u['state']}/{u['action']} -> {u['next_state']}; "
             f"oldQ={u['old_q']}, r={u['reward']}, maxNextQ={u['max_next_q']}, "
             f"target={u['target']}, error={u['td_error']}, newQ={u['new_q']}")
    show("  Final Q-values and greedy actions:")
    for s in "ABCDE":
        rows = [row for row in final_q if row["state"] == s]
        stick, hit = rows
        show(f"  {s}: stick={stick['q_exact']} ({stick['observed']}), "
             f"hit={hit['q_exact']} ({hit['observed']}), "
             f"greedy={stick['greedy_actions']}, tie={stick['is_tie']}")
    show("\n5. PAPER VS PROGRAM")
    show(f"  Compared {len(comparisons)} entries; discrepancies={len(mismatches)}")
    for row in mismatches:
        show(f"  DISCREPANCY: {row}")
    show("  See outputs/paper-replay/paper_comparison.csv for all comparisons.")
    show("  Confirm paper reference values against the original handwritten photos before submission.")
    show("  These limited histories cannot establish true Blackjack probabilities or optimal actions.")
    show("  Unobserved Q(s,a)=0 is an INITIALIZED value, not an observed good outcome.")
    show("  No action selection or exploration was tested: histories are replayed unchanged.")
    (OUTPUT / "run_log.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    if mismatches:
        raise AssertionError(f"{len(mismatches)} paper/program discrepancies detected")


if __name__ == "__main__":
    main()

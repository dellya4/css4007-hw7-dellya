import csv
import random
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q_learning as rl


class SimpleBlackjack:
    """Deterministic toy env implementing Gymnasium reset/step signatures."""
    def __init__(self):
        self.reset_calls = []
        self.done = True
        self.state = (16, 10, False)

    def reset(self, seed=None):
        self.reset_calls.append(seed)
        self.state = (16, 10, False)
        self.done = False
        return self.state, {}

    def step(self, action):
        if self.done:
            raise RuntimeError("step after terminal")
        if action == 0:  # stick, dealer busts
            self.done = True
            return self.state, 1.0, True, False, {}
        if self.state[0] == 16:
            self.state = (20, 10, False)
            return self.state, 0.0, False, False, {}
        self.done = True
        return (30, 10, False), -1.0, True, False, {}

    def close(self):
        pass


class EndlessBlackjack(SimpleBlackjack):
    def step(self, action):
        if self.done:
            raise RuntimeError("step after terminal")
        return self.state, 0.0, False, False, {}


class QLearningTests(unittest.TestCase):
    def test_baseline_policy_and_observation(self):
        self.assertEqual(rl.baseline_action((19, 10, 0)), 1)
        self.assertEqual(rl.baseline_action((20, 10, 1)), 0)
        self.assertEqual(rl.observation_state((17, 6, True)), (17, 6, 1))

    def test_target_uses_max_over_both_actions(self):
        s, next_s = (18, 6, 0), (20, 6, 0)
        q = {(s, 1): 2.0, (next_s, 0): -0.1}  # unobserved hit=0
        r = rl.update_q(q, s, 1, 0, next_s, False, alpha=0.1, gamma=1)
        self.assertEqual(r["max_next_q"], 0.0)
        self.assertAlmostEqual(q[(s, 1)], 1.8)

    def test_terminal_target_ignores_future_q(self):
        s, next_s = (19, 9, 0), (20, 9, 0)
        q = {(s, 1): 4.0, (next_s, 1): 100.0}
        r = rl.update_q(q, s, 1, -1, next_s, True, alpha=0.2, gamma=1)
        self.assertEqual(r["target"], -1.0)
        self.assertAlmostEqual(r["new_q"], 3.0)

    def test_greedy_ties_and_epsilon(self):
        s = (16, 7, 1)
        q = {(s, 0): 4, (s, 1): -2}
        for n in (0, 1, 10):
            action, explored = rl.select_action(q, s, epsilon=0, rng=random.Random(n))
            self.assertEqual(action, 0)
            self.assertFalse(explored)
        action, explored = rl.select_action(q, s, epsilon=1, rng=random.Random(19))
        self.assertIn(action, (0, 1))
        self.assertTrue(explored)
        a = [rl.select_action({}, s, 0, random.Random(i))[0] for i in range(100)]
        self.assertIn(0, a)
        self.assertIn(1, a)

    def test_seed_once_and_fresh_tables(self):
        envs = []
        def factory():
            e = SimpleBlackjack()
            envs.append(e)
            return e
        q, visits, blocks, cutoffs = rl.train_one(11, .2, 10, 5, factory)
        self.assertEqual(envs[0].reset_calls, [11] + [None] * 9)
        self.assertEqual(sum(b["completed"] + b["cutoffs"] for b in blocks), 10)
        self.assertEqual(len(cutoffs), 0)
        self.assertTrue(visits)
        self.assertTrue(q)
        self.assertEqual(len(blocks), 2)
        q2, visits2, _, _ = rl.train_one(11, .2, 10, 5, factory)
        self.assertEqual(q, q2)
        self.assertEqual(visits, visits2)

    def test_eval_does_not_modify_frozen_q(self):
        s = (16, 10, 0)
        q = {(s, 1): 0.2, (s, 0): -0.3}
        original = dict(q)
        q_result, _ = rl.evaluate_one(11, 1011, .2, q, "q-learning", 10,
                                      env_factory=SimpleBlackjack)
        base_result, _ = rl.evaluate_one(11, 1011, .2, q, "baseline", 10,
                                         env_factory=SimpleBlackjack)
        self.assertEqual(q, original)
        self.assertEqual(q_result["completed"], 10)
        self.assertEqual(base_result["completed"], 10)
        self.assertEqual(base_result["wins"], 10)

    def test_cutoff_excluded_from_outcome_and_last_transition_update(self):
        q = {}
        visits = rl.Counter()
        result = rl.play_game(EndlessBlackjack(), q=q, rng=random.Random(11),
                              learn=True, visits=visits, epsilon=0, max_actions=3,
                              reset_seed=11)
        self.assertEqual(result.status, "cutoff")
        self.assertIsNone(result.reward)
        self.assertEqual(result.steps, 3)
        self.assertEqual(sum(visits.values()), 3)
        self.assertFalse(any(abs(v) > 0 for v in q.values()))

    def test_smoke_experiment_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows, cutoffs = rl.run_experiments(6, 4, 3, out,
                                               env_factory=SimpleBlackjack)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(cutoffs), 0)
            for name in ("training_blocks.csv", "evaluation.csv", "q_values.csv",
                         "greedy_policies.csv", "q_tables.md", "policy_tables.md",
                         "training_mean_reward.png", "summary.md", "metadata.json",
                         "cutoffs.csv"):
                self.assertTrue((out / name).is_file(), name)
            with (out / "training_blocks.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 12)  # 2 blocks x 6 configs
            with (out / "q_values.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6 * 18 * 10 * 2 * 2)
            self.assertIn("usable_ace=1", (out / "policy_tables.md").read_text())


if __name__ == "__main__":
    unittest.main()

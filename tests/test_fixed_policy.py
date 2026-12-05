import csv
import tempfile
import unittest
from pathlib import Path

from fixed_policy import (
    FixedPolicyLearners, Transition, collect_games, fixed_action,
    load_complete_games, run_analysis,
)

A = (18, 6, 0)
B = (20, 6, 0)
C = (17, 6, 1)
D = (17, 6, 0)
E = (21, 6, 0)


def sample_episodes():
    return [
        [Transition(A, 1, 0, B, False), Transition(B, 0, +1, None, True)],
        [Transition(A, 1, -1, None, True)],
        [Transition(C, 1, 0, D, False), Transition(D, 1, 0, E, False), Transition(E, 0, 0, None, True)],
        [Transition(A, 1, 0, B, False), Transition(B, 0, -1, None, True)],
    ]


class FakeEnv:
    def __init__(self):
        self.started = 0
        self.step_index = 0
        self.first_seed = None
        self.episodes = [
            [(A, B, 0, False), (B, None, 1, True)],
            [(A, None, -1, True)],
            [(C, D, 0, False), (D, E, 0, False), (E, None, 0, True)],
            [(A, B, 0, False), (B, None, -1, True)],
        ]

    def reset(self, *, seed=None):
        if self.started == 0:
            self.first_seed = seed
        else:
            assert seed is None, "Do not reseed between games"
        self.current = self.episodes[self.started]
        self.started += 1
        self.step_index = 0
        return self.current[0][0], {}

    def step(self, action):
        s, nxt, reward, terminal = self.current[self.step_index]
        assert fixed_action(s) == action
        self.step_index += 1
        return nxt or s, float(reward), terminal, False, {}

    def close(self):
        return None


class PartD1Tests(unittest.TestCase):
    def test_policy_actions(self):
        self.assertEqual(fixed_action(A), 1)
        self.assertEqual(fixed_action(B), 0)
        self.assertEqual(fixed_action(E), 0)

    def test_transition_counts_and_rewards(self):
        l = FixedPolicyLearners()
        for episode in sample_episodes():
            l.observe_episode(episode)
        m, rows = l.learned_model()
        a_out = {nxt: (p, r) for nxt, p, r in m[A]}
        self.assertAlmostEqual(a_out[B][0], 2/3)
        self.assertAlmostEqual(a_out[None][0], 1/3)
        self.assertEqual(a_out[None][1], -1)
        self.assertEqual(m[B][0], (None, 1.0, 0.0))

    def test_mc_every_visit(self):
        l = FixedPolicyLearners()
        for episode in sample_episodes():
            l.observe_episode(episode)
        self.assertEqual(l.mc_visits[A], 3)
        self.assertEqual(l.mc_visits[B], 2)
        self.assertAlmostEqual(l.mc_sum[A] / l.mc_visits[A], -1/3)
        self.assertEqual(l.mc_sum[B], 0.0)

    def test_td_sequential(self):
        l = FixedPolicyLearners()
        for episode in sample_episodes():
            l.observe_episode(episode)
        self.assertAlmostEqual(l.td_values[A], -0.08)
        self.assertAlmostEqual(l.td_values[B], -0.01)
        for episode in sample_episodes():
            l.observe_episode(episode)
        self.assertAlmostEqual(l.td_values[A], -0.14003)
        self.assertAlmostEqual(l.td_values[B], -0.0181)

    def test_model_policy_evaluation(self):
        l = FixedPolicyLearners()
        for episode in sample_episodes():
            l.observe_episode(episode)
        vals, _, n, delta, converged, missing = l.evaluate_model()
        self.assertAlmostEqual(vals[A], -1/3)
        self.assertEqual(vals[B], 0.0)
        self.assertTrue(converged)
        self.assertFalse(missing)

    def test_missing_successor_not_zero(self):
        l = FixedPolicyLearners()
        l.observe_episode([Transition(A, 1, 0, B, False)])
        vals, _, _, _, _, missing = l.evaluate_model()
        self.assertIn(A, missing)
        self.assertNotIn(A, vals)

    def test_saved_histories_and_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            fake = FakeEnv()
            collect_games(out / "games.csv", out / "summary.csv",
                          seeds=(11,), game_count=4, env_factory=lambda: fake)
            self.assertEqual(fake.first_seed, 11)
            loaded, excluded = load_complete_games(out / "games.csv")
            self.assertEqual(len(loaded[11]), 4)
            self.assertEqual(excluded[11], 0)
            with (out / "games.csv").open(newline="") as f:
                logs = list(csv.DictReader(f))
            self.assertEqual(len(logs), 8)
            self.assertEqual(logs[1]["next_state"], "END")
            self.assertEqual(logs[1]["next_player_sum"], "")
            metrics = run_analysis(out / "games.csv", out, seeds=(11,), checkpoints=(4,))
            self.assertEqual(metrics[0]["completed_games"], 4)
            self.assertTrue((out / "model_action_coverage.csv").exists())
            self.assertTrue((out / "comparison.csv").exists())


if __name__ == "__main__":
    unittest.main()

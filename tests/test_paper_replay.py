import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_replay import (read_inputs, model_based, direct_evaluation,
                          td_learning, q_learning, compare_with_paper)


class TestPartC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.games = read_inputs()

    def test_exact_histories(self):
        self.assertEqual([len(g) for g in self.games], [2, 1, 3, 2])
        self.assertTrue(all(game[-1].terminated for game in self.games))

    def test_model_synchronous(self):
        transitions, unobserved, sweeps = model_based(self.states, self.games)
        self.assertEqual(sweeps[1]["A"], Fraction(-1, 3))
        self.assertEqual(sweeps[2]["A"], Fraction(-1, 3))
        self.assertEqual(len(transitions), 6)
        self.assertEqual(len(unobserved), 5)
        row = next(r for r in transitions if r["state"] == "B")
        self.assertEqual(row["observed_rewards"], "1;-1")
        self.assertEqual(row["mean_reward_exact"], "0")

    def test_monte_carlo(self):
        visits, summary, value = direct_evaluation(self.states, self.games)
        self.assertEqual(len(visits), 8)
        self.assertEqual(value["A"], Fraction(-1, 3))
        self.assertEqual(next(row["visits"] for row in summary if row["state"] == "A"), 3)

    def test_td_sequential(self):
        updates, summaries = td_learning(self.states, self.games)
        self.assertEqual(len(updates), 16)
        self.assertEqual(summaries[1]["A"], Fraction("-0.08"))
        self.assertEqual(summaries[2]["A"], Fraction("-0.14003"))
        self.assertEqual(summaries[2]["B"], Fraction("-0.0181"))

    def test_q_unseen_action_and_final(self):
        updates, summaries, final = q_learning(self.states, self.games)
        self.assertEqual(len(updates), 16)
        self.assertEqual(summaries[2][("A", 1)], Fraction("-0.13922"))
        self.assertEqual(summaries[2][("B", 0)], Fraction("-0.0181"))
        self.assertEqual(summaries[2][("B", 1)], 0)
        pass2_game1_A = next(u for u in updates if u["pass"] == 2 and u["update"] == 1)
        self.assertEqual(pass2_game1_A["max_next_q"], "0")
        self.assertTrue(any(r["state"] == "C" and r["is_tie"] == "yes" for r in final))

    def test_reference_comparisons(self):
        _, _, sweeps = model_based(self.states, self.games)
        _, _, mc_value = direct_evaluation(self.states, self.games)
        td_updates, _ = td_learning(self.states, self.games)
        q_updates, _, q_final = q_learning(self.states, self.games)
        comparisons, mismatches = compare_with_paper(
            sweeps, mc_value, td_updates, q_updates, q_final)
        self.assertEqual(len(comparisons), 57)
        self.assertFalse(mismatches, mismatches)


if __name__ == "__main__":
    unittest.main()

import unittest

from video_sorter.scoring import (
    aggregate_frame_scores,
    match_label,
    match_percent,
    score_from_percent,
    suggested_percent,
)


class ScoringTests(unittest.TestCase):
    def test_mostly_uses_the_strongest_frames(self):
        score = aggregate_frame_scores([0.1, 0.1, 0.9], "mostly")
        self.assertAlmostEqual(score, (0.1 + 0.1 + 0.9) / 3)

    def test_once_uses_the_strongest_single_frame(self):
        self.assertAlmostEqual(aggregate_frame_scores([0.1, 0.1, 0.9], "once"), 0.9)

    def test_empty_scores_are_zero(self):
        self.assertEqual(aggregate_frame_scores([], "mostly"), 0.0)
        self.assertEqual(aggregate_frame_scores([], "once"), 0.0)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_frame_scores([0.2], "sometimes")

    def test_percentages_rise_with_the_score(self):
        self.assertEqual(match_percent(0.0), 0)
        self.assertEqual(match_percent(1.0), 100)
        self.assertGreaterEqual(match_percent(0.31), 70)
        self.assertLessEqual(match_percent(0.16), 5)
        self.assertEqual(match_label(0.31), f"{match_percent(0.31)}%")
        self.assertEqual(match_percent(score_from_percent(82)), 82)
        self.assertEqual(match_percent(score_from_percent(0)), 0)
        self.assertEqual(match_percent(score_from_percent(100)), 100)

    def test_close_matches_are_selected_and_weak_ones_are_not(self):
        cutoff = suggested_percent([0.31, 0.29, 0.18])
        self.assertIsNotNone(cutoff)
        assert cutoff is not None
        self.assertGreaterEqual(match_percent(0.29), cutoff)
        self.assertLess(match_percent(0.18), cutoff)

    def test_nothing_is_selected_when_nothing_matches(self):
        self.assertIsNone(suggested_percent([0.20, 0.19]))
        self.assertIsNone(suggested_percent([]))

    def test_a_perfect_score_does_not_select_an_unrelated_video(self):
        cutoff = suggested_percent([1.0, 0.0])
        self.assertIsNotNone(cutoff)
        assert cutoff is not None
        self.assertGreaterEqual(match_percent(1.0), cutoff)
        self.assertLess(match_percent(0.0), cutoff)


if __name__ == "__main__":
    unittest.main()

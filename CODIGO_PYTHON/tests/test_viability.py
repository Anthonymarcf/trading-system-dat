import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import viability as v


class Viability(unittest.TestCase):
    def test_gold_one_ounce_minimum_abstains_and_explains(self):
        r = v.check(price=4000, min_units=1, stop_distance=40)
        self.assertEqual(r['decision'], 'ABSTAIN')
        self.assertTrue(any(x.startswith('NOTIONAL_MIN') for x in r['reasons']))
        self.assertTrue(any(x.startswith('PLANNED_LOSS_MIN') for x in r['reasons']))
        self.assertGreaterEqual(len(r['alternatives']), 3)

    def test_fractional_size_fits_both_limits(self):
        r = v.check(price=4000, min_units=0.01, stop_distance=15, cost_per_unit=0.5)
        self.assertEqual(r['decision'], 'FEASIBLE')
        self.assertLessEqual(r['min_size_notional_usd'], 70); self.assertLessEqual(r['min_size_planned_loss_usd'], 35)

    def test_never_relaxes_limits_and_rejects_bad_input(self):
        self.assertEqual(v.check(4000, 0.02, 15)['decision'], 'ABSTAIN')  # 80 notional
        self.assertEqual(v.check(float('nan'), 1, 1)['decision'], 'ABSTAIN')
        self.assertEqual(v.check(4000, 0.01, 0)['decision'], 'ABSTAIN')


if __name__ == '__main__':
    unittest.main()

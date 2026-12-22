import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from controlled_experiment import choose_threshold, metrics

class ThresholdSelection(unittest.TestCase):
    def test_matches_brute_force_and_tie_rule(self):
        rng=np.random.default_rng(9)
        for _ in range(10):
            y=np.r_[0,1,rng.integers(0,2,18)]
            p=np.round(rng.uniform(.01,.99,20),1)
            candidates=np.unique(p)
            def key(t):
                result=metrics(y,p,t)
                return result['f1'],-result['fpr'],t
            expected=max(candidates,key=key)
            self.assertEqual(choose_threshold(y,p),expected)

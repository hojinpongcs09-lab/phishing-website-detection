import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.optimize import check_grad
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from softmax_model import LogisticClassifier,SoftmaxClassifier

class LinearEquivalence(unittest.TestCase):
    def test_sigmoid_gradient(self):
        rng=np.random.default_rng(5);X=rng.normal(size=(20,4));y=rng.integers(0,2,20);t=rng.normal(size=5)
        model=LogisticClassifier(alpha=.1)
        self.assertLess(check_grad(lambda t:model._objective(t,X,y)[0],lambda t:model._objective(t,X,y)[1],t),1e-5)
    def test_matched_objective_and_predictions(self):
        rng=np.random.default_rng(4);X=rng.normal(size=(70,3));y=rng.integers(0,2,70);v=rng.normal(size=3);b=.4
        for alpha in [0,.01,.1]:
            logistic=LogisticClassifier(alpha=alpha);soft=SoftmaxClassifier(alpha=alpha,max_iter=5000);soft.n_features_in_=3
            theta=np.r_[np.column_stack([-v/2,v/2]).ravel(),[-b/2,b/2]]
            self.assertAlmostEqual(logistic._objective(np.r_[v,b],X,y)[0],soft._objective(theta,X,y)[0],places=12)
            logistic.fit(X,y);soft.fit(X,y)
            np.testing.assert_allclose(logistic.predict_proba(X),soft.predict_proba(X),atol=2e-5,rtol=0)

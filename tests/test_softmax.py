import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.optimize import check_grad
from sklearn.base import clone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from softmax_model import SoftmaxClassifier

class SoftmaxTests(unittest.TestCase):
    def test_gradients(self):
        rng=np.random.default_rng(7); X=rng.normal(size=(7,3)); y=np.array([0,1,0,1,0,1,0])
        for h in [0,4]:
            model=SoftmaxClassifier(hidden_units=h); model.n_features_in_=3
            n=3*h+h+h*2+2 if h else 8
            theta=rng.normal(size=n)
            err=check_grad(lambda t:model._objective(t,X,y)[0],lambda t:model._objective(t,X,y)[1],theta)
            self.assertLess(err,1e-5)
    def test_learns_and_probabilities(self):
        X=np.array([[-2,-1],[-1,-2],[1,2],[2,1]],dtype=float); y=np.array([0,0,1,1])
        for h in [0,4]:
            model=clone(SoftmaxClassifier(hidden_units=h)).fit(X,y)
            np.testing.assert_allclose(model.predict_proba(X).sum(axis=1),1)
            np.testing.assert_array_equal(model.predict(X),y)

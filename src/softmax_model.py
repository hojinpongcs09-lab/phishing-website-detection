"""小型雙類 softmax 分類器：線性或單 ReLU 隱藏層，交叉熵加 L2。"""
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class SoftmaxClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_units=0, alpha=0.001, max_iter=500, random_state=42):
        self.hidden_units=hidden_units
        self.alpha=alpha
        self.max_iter=max_iter
        self.random_state=random_state

    def _unpack(self, theta):
        d=self.n_features_in_; h=self.hidden_units
        if h:
            k=d*h; w1=theta[:k].reshape(d,h); b1=theta[k:k+h]
            return w1,b1,theta[k+h:k+h+h*2].reshape(h,2),theta[-2:]
        return None,None,theta[:-2].reshape(d,2),theta[-2:]

    def _objective(self, theta, X, y):
        w1,b1,w2,b2=self._unpack(theta)
        a=X@w1+b1 if self.hidden_units else None
        features=np.maximum(a,0) if self.hidden_units else X
        logits=features@w2+b2
        loss=np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y])
        # 線性雙輸出採 alpha*||W||²：中心化後等於 alpha/2*||w1-w0||²。
        # MLP 則採一般各層權重 alpha/2*||W||²，不宣稱與線性容量相等。
        penalty_factor = 1 if self.hidden_units else 2
        loss+=self.alpha/2*(penalty_factor*np.sum(w2*w2)+(np.sum(w1*w1) if w1 is not None else 0))
        delta=softmax(logits,axis=1); delta[np.arange(len(y)),y]-=1; delta/=len(y)
        gw2=features.T@delta+self.alpha*penalty_factor*w2; gb2=delta.sum(axis=0)
        if self.hidden_units:
            da=(delta@w2.T)*(a>0)
            grad=np.r_[(X.T@da+self.alpha*w1).ravel(),da.sum(axis=0),gw2.ravel(),gb2]
        else:
            grad=np.r_[gw2.ravel(),gb2]
        return loss,grad

    def fit(self,X,y):
        X,y=check_X_y(X,y,dtype=float)
        self.classes_,encoded=np.unique(y,return_inverse=True)
        if len(self.classes_)!=2: raise ValueError('需要兩個類別')
        self.n_features_in_=X.shape[1]
        rng=np.random.default_rng(self.random_state); d=X.shape[1]; h=self.hidden_units
        if h:
            initial=np.r_[rng.normal(0,np.sqrt(2/d),(d*h)),np.zeros(h),rng.normal(0,np.sqrt(1/h),h*2),np.zeros(2)]
        else:
            initial=np.zeros(d*2+2)
        result=minimize(self._objective,initial,args=(X,encoded),method='L-BFGS-B',jac=True,
                        options={'maxiter':self.max_iter,'gtol':1e-5 if h else 1e-7,'ftol':1e-9 if h else 1e-11})
        self.theta_=result.x; self.n_iter_=result.nit; self.converged_=result.success
        if not result.success: warnings.warn(str(result.message),ConvergenceWarning)
        return self

    def predict_proba(self,X):
        check_is_fitted(self,'theta_'); X=check_array(X,dtype=float)
        if X.shape[1]!=self.n_features_in_: raise ValueError('特徵數不符')
        w1,b1,w2,b2=self._unpack(self.theta_)
        features=np.maximum(X@w1+b1,0) if self.hidden_units else X
        return softmax(features@w2+b2,axis=1)

    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    """單一 logit：平均 BCE + alpha/2*||w||²；與線性 softmax 有效懲罰對齊。"""
    def __init__(self, alpha=0.001, max_iter=5000):
        self.alpha=alpha
        self.max_iter=max_iter

    def _objective(self,theta,X,y):
        from scipy.special import expit
        z=X@theta[:-1]+theta[-1]
        loss=np.mean(np.logaddexp(0,z)-y*z)+self.alpha/2*np.sum(theta[:-1]**2)
        error=(expit(z)-y)/len(y)
        return loss,np.r_[X.T@error+self.alpha*theta[:-1],error.sum()]

    def fit(self,X,y):
        X,y=check_X_y(X,y,dtype=float)
        self.classes_,encoded=np.unique(y,return_inverse=True)
        if len(self.classes_)!=2: raise ValueError('需要兩個類別')
        self.n_features_in_=X.shape[1]
        result=minimize(self._objective,np.zeros(X.shape[1]+1),args=(X,encoded),
                        method='L-BFGS-B',jac=True,
                        options={'maxiter':self.max_iter,'gtol':1e-7,'ftol':1e-11})
        self.theta_=result.x; self.n_iter_=result.nit; self.converged_=result.success
        if not result.success: warnings.warn(str(result.message),ConvergenceWarning)
        return self

    def predict_proba(self,X):
        from scipy.special import expit
        check_is_fitted(self,'theta_'); X=check_array(X,dtype=float)
        if X.shape[1]!=self.n_features_in_:raise ValueError('特徵數不符')
        p=expit(X@self.theta_[:-1]+self.theta_[-1])
        return np.column_stack([1-p,p])

    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]

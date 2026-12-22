"""固定既有群組切分的模型對照，僅評估 validation，不讀取 test 預測。"""
from pathlib import Path
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
from artifacts import verify_run, digest
from softmax_model import SoftmaxClassifier


def evaluate(y,p,t):
    pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),
            'recall':recall_score(y,pred),'f1':f1_score(y,pred),'fpr':float(fp/(fp+tn)),
            'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),
            'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]]}

def threshold_for(y,p):
    def key(t):
        m=evaluate(y,p,t)
        return m['f1'],-m['fpr'],t
    return float(max(np.unique(np.r_[0,p,0.5,1]),key=key))

def main():
    root=Path(__file__).resolve().parents[1]; base=root/'results/holdout80'
    provenance=verify_run(base,root/'data/phishing_dataset.csv')
    df=pd.read_csv(root/'data/phishing_dataset.csv'); X=df.drop(columns='Result'); y=1-df.Result
    splits=pd.read_csv(base/'splits.csv'); train=splits.loc[splits.split=='train','row_index'].to_numpy(); valid=splits.loc[splits.split=='validation','row_index'].to_numpy()
    groups=pd.factorize(pd.MultiIndex.from_frame(X),sort=True)[0]
    cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X.iloc[train],y.iloc[train],groups[train]))
    for a,b in cv:
        if set(groups[train[a]])&set(groups[train[b]]): raise ValueError('CV group overlap')
    out=root/'results/model_comparison'; out.mkdir(exist_ok=True)
    lr=joblib.load(base/'model.joblib')
    dummy=DummyClassifier(strategy='most_frequent').fit(X.iloc[train],y.iloc[train])
    dummy_probability=dummy.predict_proba(X.iloc[valid])[:,1]
    baseline={'model':'Dummy majority','threshold':0.5,**evaluate(y.iloc[valid],dummy_probability,0.5)}
    rows=[baseline, {'model':'L2 logistic regression','threshold':lr['threshold'],
            **evaluate(y.iloc[valid],lr['pipeline'].predict_proba(X.iloc[valid])[:,1],lr['threshold'])}]
    for name,widths in [('Linear softmax',[0]),('MLP softmax',[8,16])]:
        pipeline=Pipeline([('scale',StandardScaler()),('model',SoftmaxClassifier(max_iter=5000))])
        # 正則化係數使用平均交叉熵尺度，與 sklearn LR 的 C 不能直接比較。
        grid={'model__hidden_units':widths,'model__alpha':[0.0001,0.001,0.01]}
        start=time.perf_counter()
        print('Training',name,flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            search=GridSearchCV(pipeline,grid,scoring='average_precision',cv=cv,n_jobs=1,error_score='raise',return_train_score=True)
            search.fit(X.iloc[train],y.iloc[train])
        p=search.predict_proba(X.iloc[valid])[:,1]; threshold=threshold_for(y.iloc[valid],p)
        selected=search.best_estimator_.named_steps['model']
        row={'model':name,'best_params':search.best_params_,'cv_average_precision':search.best_score_,
             'threshold':threshold,'fit_seconds':time.perf_counter()-start,
             'convergence_warnings':sum(issubclass(w.category,ConvergenceWarning) for w in caught),
             'selected_converged':bool(selected.converged_),'selected_iterations':int(selected.n_iter_),
             **evaluate(y.iloc[valid],p,threshold)}
        rows.append(row)
        slug='linear_softmax' if widths==[0] else 'mlp_softmax'
        pd.DataFrame(search.cv_results_).to_csv(out/f'{slug}_search.csv',index=False)
        pd.DataFrame({'row_index':valid,'actual_phishing':y.iloc[valid].to_numpy(),'phishing_probability':p}).to_csv(out/f'{slug}_validation.csv',index=False)
        joblib.dump({'pipeline':search.best_estimator_,'threshold':threshold,'features':list(X.columns)},out/f'{slug}.joblib')
    report={'source_run_id':provenance['run_id'],'data_sha256':digest(root/'data/phishing_dataset.csv'),
            'split_sha256':digest(base/'splits.csv'),'seed':42,'test_evaluated':False,
            'source_sha256':digest(Path(__file__)), 'model_source_sha256':digest(root/'src/softmax_model.py'),
            'max_iter':5000, 'environment':provenance['environment'],
            'note':'Exploratory validation comparison; thresholds selected on this validation set; tuning budgets differ.',
            'models':rows}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    table=pd.DataFrame(rows); table.to_csv(out/'comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5)); names=[r['model'] for r in rows]
    for ax,metrics in zip(axes,[['average_precision','roc_auc'],['recall','precision','fpr']]):
        x=np.arange(len(names)); width=.22
        for j,metric in enumerate(metrics):
            ax.bar(x+(j-(len(metrics)-1)/2)*width,[r[metric] for r in rows],width,label=metric)
        ax.set(xticks=x,xticklabels=names,ylim=(0,1.06),ylabel='Validation score'); ax.legend(fontsize=8,loc='lower left'); ax.tick_params(axis='x',labelsize=8)
    fig.suptitle('Same group holdout: exploratory model comparison; FPR lower is better')
    fig.tight_layout(); fig.savefig(out/'model_comparison.png',dpi=170)
    print(table[['model','accuracy','recall','fpr','f1','average_precision']].to_string(index=False))

if __name__=='__main__': main()

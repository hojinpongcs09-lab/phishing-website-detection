"""驗證並補充既有對齊實驗的權重、固定門檻與 lambda 圖；不重訓或評估 test。"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from artifacts import digest, require_same_splits
from controlled_experiment import metrics


def main():
    root=Path(__file__).resolve().parents[1];out=root/'results/controlled_comparison'
    report=json.loads((out/'metrics.json').read_text())
    require_same_splits(root/'results/holdout80',out)
    if digest(root/'data/phishing_dataset.csv')!=report['data_sha256']:raise ValueError('資料變更')
    assignments=pd.read_csv(out/'cv_assignments.csv')
    splits=pd.read_csv(out/'splits.csv')
    train=set(splits.loc[splits.split=='train','row_index']);valid=set(splits.loc[splits.split=='validation','row_index'])
    assert set(assignments.row_index)==train and assignments.row_index.nunique()==len(assignments)
    frame=pd.read_csv(root/'data/phishing_dataset.csv')
    groups=pd.factorize(pd.MultiIndex.from_frame(frame.drop(columns='Result')),sort=True)[0]
    assert pd.DataFrame({'group':groups[assignments.row_index],'fold':assignments.evaluation_fold}).groupby('group').fold.nunique().max()==1
    norms=[];fixed=[]
    for row in report['linear_models']+report['mlp_seed_results']:
        name=row['model'];seed=row['seed'];slug=name.lower().replace(' ','_').replace('+','plus')
        pred=pd.read_csv(out/f'{slug}_{seed}_validation.csv')
        assert set(pred.row_index)==valid and len(pred)==len(valid)
        estimator=joblib.load(out/f'{slug}_{seed}.joblib')['pipeline'].named_steps['model']
        if row['hidden_units']==0:
            if row['kind']=='logistic':w=estimator.theta_[:-1]
            else:
                _,_,W,_=estimator._unpack(estimator.theta_);w=W[:,1]-W[:,0]
            norms.append({'model':name,'lambda':row['alpha'],'effective_weight_l2_norm':float(np.linalg.norm(w))})
        else:
            fixed.append({'seed':seed,**metrics(pred.y_phishing,pred.probability,.5)})
    equivalence=[]
    for a,b in [('logistic','softmax'),('logistic_plus_l2','softmax_plus_l2')]:
        aa=pd.read_csv(out/f'{a}_42_validation.csv').sort_values('row_index')
        bb=pd.read_csv(out/f'{b}_42_validation.csv').sort_values('row_index')
        diff=float(np.max(np.abs(aa.probability.to_numpy()-bb.probability.to_numpy())))
        equivalence.append({'pair':[a,b],'max_probability_difference':diff})
    pd.DataFrame(norms).to_csv(out/'linear_weight_norms.csv',index=False)
    pd.DataFrame(fixed).to_csv(out/'mlp_fixed_threshold.csv',index=False)
    (out/'supplement.json').write_text(json.dumps({'equivalence':equivalence,
        'mlp_fixed_0_5_summary':{k:{'mean':float(np.mean([m[k] for m in fixed])),
            'std':float(np.std([m[k] for m in fixed],ddof=1))} for k in ['accuracy','recall','fpr','f1']},
        'validation_predictions_only':True},indent=2)+'\n')
    cv=pd.read_csv(out/'cv_scores.csv')
    fig,ax=plt.subplots(figsize=(10,4.5))
    for kind,label,color in [('logistic','Logistic + L2','tab:blue'),('softmax','Softmax + L2','tab:orange')]:
        part=cv.loc[(cv.kind==kind)&(cv.hidden_units==0)&(cv.alpha>0)].groupby('alpha').average_precision.agg(['mean','std'])
        ax.errorbar(part.index,part['mean'],yerr=part['std'],fmt='o-',capsize=3,label=label,color=color)
    raw=cv.loc[(cv.kind=='logistic')&(cv.alpha==0)].average_precision.mean()
    ax.axhline(raw,ls='--',color='gray',label='Logistic without L2')
    ax.set(xscale='log',xlabel='Effective lambda (larger = stronger L2)',ylabel='5-fold AP',title='Matched effective L2 strengths: fold SD is not a confidence interval')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'matched_lambda.png',dpi=170)
    # 快照包含此輪所有結果與模型的雜湊；模型不提交，clone後需重訓。
    files={path.name:digest(path) for path in out.iterdir()
           if path.is_file() and path.name!='artifact_manifest.json'}
    (out/'artifact_manifest.json').write_text(json.dumps({
        'data_sha256':report['data_sha256'], 'split_sha256':report['split_sha256'],
        'training_source_sha256':report['source_sha256'],
        'model_source_sha256':report['model_sha256'],
        'summary_source_sha256':digest(Path(__file__)),
        'test_evaluated':False, 'artifacts':files},indent=2)+'\n')
    print('Validated split identity, group folds, validation rows; supplemental metrics saved')

if __name__=='__main__':main()

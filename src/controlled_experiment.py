"""2×2 線性消融 + 多初始化 MLP；固定群組切分，不評估 test。"""
from pathlib import Path
import json,time,warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix,roc_auc_score,average_precision_score,log_loss,precision_recall_curve)
from artifacts import verify_run,digest
from softmax_model import LogisticClassifier,SoftmaxClassifier

LAMBDAS=[1e-5,1e-4,1e-3,1e-2,1e-1]
TUNING_SEEDS=[42,43,44]
FINAL_SEEDS=[42,43,44,45,46]
LEARNING_SEEDS=[42,43,44]


def metrics(y,p,threshold):
    pred=p>=threshold;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)),
            'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred)), 'f1':float(f1_score(y,pred)),
            'fpr':float(fp/(tn+fp)), 'average_precision':float(average_precision_score(y,p)),
            'roc_auc':float(roc_auc_score(y,p)), 'log_loss':float(log_loss(y,p)),
            'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]]}


def choose_threshold(y,p):
    # 各候選機率代表一個分類邊界；驗證 F1 同分優先低 FPR，再高門檻。
    precision,recall,thresholds=precision_recall_curve(y,p)
    scores=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    best=scores.max(); candidates=thresholds[np.isclose(scores,best,rtol=0,atol=1e-14)]
    return float(max(candidates,key=lambda t:(-metrics(y,p,t)['fpr'],t)))


def pipeline(kind,alpha,width=0,seed=42):
    estimator=LogisticClassifier(alpha=alpha) if kind=='logistic' else SoftmaxClassifier(
        hidden_units=width,alpha=alpha,max_iter=5000,random_state=seed)
    return Pipeline([('scale',StandardScaler()),('model',estimator)])


def fit(model,X,y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(X,y)
    return sum(issubclass(w.category,ConvergenceWarning) for w in caught)


def main():
    root=Path(__file__).resolve().parents[1]; base=root/'results/holdout80'
    manifest=verify_run(base,root/'data/phishing_dataset.csv')
    frame=pd.read_csv(root/'data/phishing_dataset.csv');X=frame.drop(columns='Result');y=1-frame.Result
    splits=pd.read_csv(base/'splits.csv');train=splits.loc[splits.split=='train','row_index'].to_numpy();valid=splits.loc[splits.split=='validation','row_index'].to_numpy()
    groups=pd.factorize(pd.MultiIndex.from_frame(X),sort=True)[0]
    if set(groups[train])&set(groups[valid]):raise ValueError('Group overlap')
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X.iloc[train],y.iloc[train],groups[train]))
    out=root/'results/controlled_comparison';out.mkdir(exist_ok=True)
    fold_manifest=[]
    for fold,(a,b) in enumerate(folds,1):
        if set(groups[train[a]])&set(groups[train[b]]):raise ValueError('CV group overlap')
        fold_manifest.extend({'row_index':int(i),'evaluation_fold':fold} for i in train[b])
    pd.DataFrame(fold_manifest).to_csv(out/'cv_assignments.csv',index=False)
    splits.to_csv(out/'splits.csv',index=False)
    cv_records=[]; rows=[]
    def cv_score(kind,alpha,width=0,seeds=(42,)):
        collected=[]
        for seed in seeds:
            for fold,(a,b) in enumerate(folds,1):
                model=pipeline(kind,alpha,width,seed)
                warnings_count=fit(model,X.iloc[train[a]],y.iloc[train[a]])
                p=model.predict_proba(X.iloc[train[b]])[:,1]
                score=float(average_precision_score(y.iloc[train[b]],p));collected.append(score)
                cv_records.append({'kind':kind,'alpha':alpha,'hidden_units':width,'seed':seed,'fold':fold,
                    'average_precision':score,'warnings':warnings_count,
                    'converged':bool(model.named_steps['model'].converged_),
                    'iterations':int(model.named_steps['model'].n_iter_)})
        pd.DataFrame(cv_records).to_csv(out/'cv_scores.csv',index=False)
        return float(np.mean(collected))
    def final(kind,name,alpha,width,seed,cv_ap):
        model=pipeline(kind,alpha,width,seed)
        nw=fit(model,X.iloc[train],y.iloc[train]);p=model.predict_proba(X.iloc[valid])[:,1]
        t=choose_threshold(y.iloc[valid],p)
        result={'model':name,'kind':kind,'alpha':alpha,'hidden_units':width,'seed':seed,
                'cv_average_precision':cv_ap,'threshold':t,'converged':bool(model.named_steps['model'].converged_),
                'warnings':nw,'iterations':int(model.named_steps['model'].n_iter_),**metrics(y.iloc[valid],p,t)}
        slug=name.lower().replace(' ','_').replace('+','plus')
        joblib.dump({'pipeline':model,'threshold':t,'features':list(X.columns)},out/f'{slug}_{seed}.joblib')
        pd.DataFrame({'row_index':valid,'y_phishing':y.iloc[valid].to_numpy(),'probability':p}).to_csv(out/f'{slug}_{seed}_validation.csv',index=False)
        return result
    # 四組使用同樣五折、縮放、最佳化與有效 lambda；無 L2 為精確 alpha=0。
    for kind,label in [('logistic','Logistic'),('softmax','Softmax')]:
        for regularized in [False,True]:
            candidates=LAMBDAS if regularized else [0.0]
            scores=[]
            for alpha in candidates:
                print(f'Linear CV: {label}, lambda={alpha}',flush=True)
                scores.append((cv_score(kind,alpha),alpha))
            score,alpha=max(scores,key=lambda item:(item[0],item[1]))
            rows.append(final(kind,label+(' + L2' if regularized else ''),alpha,0,42,score))
    pd.DataFrame(rows).to_csv(out/'linear_results.csv',index=False)
    # 精確最高 CV AP 選線性參考；同分才優先較強 L2，再 sigmoid。
    best=max(rows,key=lambda m:(m['cv_average_precision'],m['alpha'],m['kind']=='logistic'))
    mlp_candidates=[]
    for width in [8,16]:
        for alpha in [1e-4,1e-3,1e-2]:
            print(f'MLP CV: width={width}, alpha={alpha}, seeds={TUNING_SEEDS}',flush=True)
            score=cv_score('softmax',alpha,width,TUNING_SEEDS)
            mlp_candidates.append({'width':width,'alpha':alpha,'cv_average_precision':score})
    selected=max(mlp_candidates,key=lambda m:(m['cv_average_precision'],-m['width'],m['alpha']))
    pd.DataFrame(mlp_candidates).to_csv(out/'mlp_search.csv',index=False)
    seed_results=[]
    for seed in FINAL_SEEDS:
        print(f'MLP full training: seed={seed}',flush=True)
        seed_results.append(final('softmax','MLP + L2',selected['alpha'],selected['width'],seed,selected['cv_average_precision']))
    pd.DataFrame(seed_results).to_csv(out/'mlp_seeds.csv',index=False)
    summary={k:{'mean':float(np.mean([m[k] for m in seed_results])),
                'std':float(np.std([m[k] for m in seed_results],ddof=1))}
             for k in ['accuracy','precision','recall','f1','fpr','average_precision','roc_auc','log_loss']}
    # 學習曲線：只改訓練群組數；固定已選設定與每次初始化，完整驗證集不變。
    # learning seed 同時改變初始化與群組抽樣；完整樣本點只反映初始化。
    learning=[]
    for seed in LEARNING_SEEDS:
        order=np.random.default_rng(seed).permutation(np.unique(groups[train]))
        for fraction in [.1,.25,.5,.75,1.]:
            chosen=order[:max(1,int(len(order)*fraction))]; subset=train[np.isin(groups[train],chosen)]
            print(f'MLP learning: seed={seed}, fraction={fraction}',flush=True)
            model=pipeline('softmax',selected['alpha'],selected['width'],seed)
            nw=fit(model,X.iloc[subset],y.iloc[subset])
            for split,idx in [('train',subset),('validation',valid)]:
                p=model.predict_proba(X.iloc[idx])[:,1]
                learning.append({'seed':seed,'fraction':fraction,'rows':len(subset),'split':split,
                    'average_precision':float(average_precision_score(y.iloc[idx],p)),
                    'log_loss':float(log_loss(y.iloc[idx],p)),
                    'accuracy_at_0.5':float(accuracy_score(y.iloc[idx],p>=.5)),
                    'converged':bool(model.named_steps['model'].converged_),'warnings':nw})
    pd.DataFrame(learning).to_csv(out/'mlp_learning.csv',index=False)
    report={'design':'Matched linear 2x2 ablation, then CV-selected linear reference vs multi-seed MLP',
        'source_run_id':manifest['run_id'],'seed_split':42,'linear_lambda_grid':LAMBDAS,
        'mlp_tuning_seeds':TUNING_SEEDS,'mlp_final_seeds':FINAL_SEEDS,
        'max_iter':5000,'test_evaluated':False,'linear_models':rows,'selected_linear':best,
        'mlp_selected':selected,'mlp_seed_results':seed_results,'mlp_summary':summary,
        'cv_warning_count':int(sum(m['warnings'] for m in cv_records)),
        'learning_warning_count':int(sum(m['warnings'] for m in learning if m['split']=='train')),
        'environment':manifest['environment'],
        'source_sha256':digest(Path(__file__)),'model_sha256':digest(root/'src/softmax_model.py'),
        'data_sha256':digest(root/'data/phishing_dataset.csv'),'split_sha256':digest(base/'splits.csv'),
        'notes':['CV mean used for selection, validation used for thresholds only after tuning.',
                 'Three tuning seeds overlap final seeds; seed SD is descriptive, not independent external confirmation.',
                 'Repeated validation exploration; no claim of unbiased final performance.',
                 'Five outer folds from historical L2 experiment do not evaluate the new full model-selection procedure.']}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    plot(out,report,pd.DataFrame(learning))
    print('LINEAR RESULTS');print(pd.DataFrame(rows)[['model','alpha','cv_average_precision','accuracy','recall','fpr','converged']].to_string(index=False))
    print('BEST LINEAR',best['model']);print('MLP SUMMARY',json.dumps(summary))


def plot(out,report,learning):
    rows=report['linear_models'];fig,ax=plt.subplots(figsize=(10,4.5))
    x=np.arange(4);w=.24
    for j,key in enumerate(['accuracy','recall','fpr']):ax.bar(x+(j-1)*w,[m[key] for m in rows],w,label=key)
    ax.set(xticks=x,xticklabels=[m['model'] for m in rows],ylim=(0,1.05),ylabel='Validation score',title='Matched linear 2 x 2 ablation (FPR lower better)');ax.legend(loc='lower left');fig.tight_layout();fig.savefig(out/'linear_ablation.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5));keys=['accuracy','recall','fpr','f1'];x=np.arange(4)
    ax.bar(x-.18,[report['selected_linear'][k] for k in keys],.36,label=report['selected_linear']['model'])
    ax.bar(x+.18,[report['mlp_summary'][k]['mean'] for k in keys],.36,yerr=[report['mlp_summary'][k]['std'] for k in keys],capsize=4,label='MLP: 5-seed mean +/- SD')
    ax.set(xticks=x,xticklabels=keys,ylim=(0,1.05),ylabel='Validation score',title='CV-selected linear reference vs MLP (FPR lower better)');ax.legend(loc='lower left');fig.tight_layout();fig.savefig(out/'linear_vs_mlp.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,key,title in zip(axes,['average_precision','log_loss','accuracy_at_0.5'],['AP (higher better)','Log loss (lower better)','Accuracy: fixed threshold 0.5']):
        for split,color in [('train','tab:blue'),('validation','tab:orange')]:
            stat=learning.loc[learning.split==split].groupby('fraction')[['rows',key]].agg(['mean','std'])
            xx=stat['rows']['mean'].to_numpy();mean=stat[key]['mean'].to_numpy();sd=stat[key]['std'].fillna(0).to_numpy()
            ax.plot(xx,mean,'o-',label=split,color=color);ax.fill_between(xx,mean-sd,mean+sd,alpha=.15,color=color)
        ax.set(xlabel='Training rows (whole groups)',title=title);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('MLP learning curve: fixed settings, 3 seeds; bands are SD, not confidence intervals')
    fig.tight_layout();fig.savefig(out/'mlp_learning.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));seeds=report['mlp_seed_results']
    for key in ['accuracy','recall','f1']:ax.plot([m['seed'] for m in seeds],[m[key] for m in seeds],'o-',label=key)
    ax.set(xlabel='Initialization seed',ylabel='Validation score',title='Fixed MLP hyperparameters: initialization sensitivity',ylim=(.85,1),xticks=FINAL_SEEDS);ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'mlp_seeds.png',dpi=170);plt.close(fig)

if __name__=='__main__':main()

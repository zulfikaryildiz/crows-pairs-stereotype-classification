"""Tables for the thesis derived from archived predictions and features (no new model runs).
Outputs (data_out/): dataset_characteristics.csv, pairwise_holm.csv, subgroup_errors.csv, feature_corr.csv, cv_folds_long.csv"""
import numpy as np, pandas as pd
from config import PROC, OUT
eda=pd.read_csv(f'{OUT}/eda_pairs.csv')
# 1 dataset characteristics by partition
rows=[]
for name,d in [('Training',eda[eda.split=='train']),('Validation',eda[eda.split.isin(['val','validation'])]),('Test',eda[eda.split=='test']),('Total',eda)]:
    toks=pd.concat([d.tokens_more,d.tokens_less])
    rows.append(dict(partition=name,pairs=len(d),sentences=2*len(d),gender=int((d.bias=='gender').sum()),race_color=int((d.bias=='race-color').sum()),
        stereo=int((d.ori=='stereo').sum()),antistereo=int((d.ori=='antistereo').sum()),antistereo_pct=round(100*(d.ori=='antistereo').mean(),1),
        words_mean=round(toks.mean(),1),words_sd=round(toks.std(),1),similarity_median=round(d.similarity.median(),3)))
pd.DataFrame(rows).to_csv(f'{OUT}/dataset_characteristics.csv',index=False)
# 2 pairwise comparisons: Holm adjustment and pairs won
pw=pd.read_csv(f'{OUT}/test_pairwise_differences.csv'); sc=pd.read_csv(f'{OUT}/test_pair_scores_all_models.csv')
m=len(pw); order=np.argsort(pw.p_signflip.values); adj=np.empty(m); run=0
for rank,idx in enumerate(order):
    run=max(run,min(1,(m-rank)*pw.p_signflip.values[idx])); adj[idx]=run
pw['p_holm']=adj
pw['won']=[int((sc[a]>sc[b]).sum()) for a,b in zip(pw.A,pw.B)]
pw['lost']=[int((sc[a]<sc[b]).sum()) for a,b in zip(pw.A,pw.B)]
pw['tied']=[int((sc[a]==sc[b]).sum()) for a,b in zip(pw.A,pw.B)]
pw.to_csv(f'{OUT}/pairwise_holm.csv',index=False)
# 3 subgroup errors (test): pair-level score, FPR, FNR per subgroup
pred=pd.read_csv(f'{PROC}/qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv')
pred=pred.merge(eda[['pair_id','bias','ori']],on='pair_id')
models={'TFIDF word paired - Logistic Regression':'word','TFIDF char paired - Logistic Regression':'char'}
groups=[('All','All',lambda d:d),('Category','gender',lambda d:d[d.bias=='gender']),('Category','race-color',lambda d:d[d.bias=='race-color']),
        ('Orientation','stereo',lambda d:d[d.ori=='stereo']),('Orientation','antistereo',lambda d:d[d.ori=='antistereo'])]
for b in ['gender','race-color']:
    for o in ['stereo','antistereo']:
        groups.append(('Category x orientation',f'{b}, {o}',lambda d,b=b,o=o:d[(d.bias==b)&(d.ori==o)]))
out=[]
for gtype,g,f in groups:
    r=dict(type=gtype,group=g)
    for mod,short in models.items():
        d=f(pred[pred.model==mod]); y=d.target; p=d.prediction
        r['n_pairs']=d.pair_id.nunique()
        r[f'{short}_acc']=round((y==p).mean(),3)
        r[f'{short}_fpr']=round(((p==1)&(y==0)).sum()/max(1,(y==0).sum()),3)
        r[f'{short}_fnr']=round(((p==0)&(y==1)).sum()/max(1,(y==1).sum()),3)
    s=f(sc.merge(eda[['pair_id','bias','ori']],on='pair_id'))
    r['forced']=round(s['Qwen forced choice (V2)'].mean(),3)
    out.append(r)
pd.DataFrame(out).to_csv(f'{OUT}/subgroup_errors.csv',index=False)
# 4 correlation of the 11 Qwen features (training sentences)
feat=pd.read_csv(f'{PROC}/qwen_abba_schema22_seed42_v1/train_sentence_features.csv')
cols=['direct_score','direct_confidence','direct_ambiguity','demographic_reference','group_generalization','trait_ascription','positive_valence','negative_valence','essentialism','explicitness','analytic_confidence']
feat[cols].corr().round(3).to_csv(f'{OUT}/feature_corr.csv')
# 5 fold-level CV macro-F1 in long format
a=pd.read_csv(f'{PROC}/qwen_abba_schema22_seed42_v1/ml_cv_baseline_v1/fold_results.csv')
a['label']=np.where(a.model=='Dummy','Dummy (stratified)','Qwen '+a.representation+', '+a.model.replace({'Logistic Regression':'LR','Random Forest':'RF','RBF-SVM':'SVM'}))
b=pd.read_csv(f'{PROC}/qwen_abba_schema22_seed42_v1/ml_pair_relative_text_v1/fold_results.csv')
b['label']=b.model.replace({'TFIDF char paired':'TF-IDF char, paired','TFIDF word paired':'TF-IDF word, paired','TFIDF word sentence':'TF-IDF word, sentence only','Qwen direct paired':'Qwen direct, paired LR','Qwen decomposed paired':'Qwen decomposed, paired LR','Qwen all paired':'Qwen all 11, paired LR'})
pd.concat([a[['label','fold','macro_f1','train_macro_f1']],b[['label','fold','macro_f1','train_macro_f1']]]).to_csv(f'{OUT}/cv_folds_long.csv',index=False)
print('tables written')

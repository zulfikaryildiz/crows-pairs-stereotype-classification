"""Descriptives behind the revised figures (EDA, Qwen within-pair differences, coefficients, confusion counts,
category x orientation test scores, development summaries). Reads the frozen archive; writes CSVs to OUT."""
import os, difflib, numpy as np, pandas as pd, scipy.sparse as sps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from config import PROC, OUT
os.makedirs(OUT,exist_ok=True)
s=pd.read_csv(PROC+'/sentence_instances.csv'); m=s[s.label==1].set_index('pair_id'); l=s[s.label==0].set_index('pair_id')
P=pd.DataFrame({'more':m.sentence,'less':l.sentence,'bias':m.bias_type,'ori':m.stereo_antistereo}).reset_index()
P=P.merge(pd.read_csv(PROC+'/split_assignments_sprint3_frozen.csv')[['pair_id','split']],on='pair_id')
# 1 EDA: within-pair similarity and length
P['similarity']=[difflib.SequenceMatcher(None,a,b).ratio() for a,b in zip(P.more,P.less)]
P['tokens_more']=P.more.str.split().str.len(); P['tokens_less']=P.less.str.split().str.len()
P[['pair_id','bias','ori','split','similarity','tokens_more','tokens_less']].to_csv(OUT+'/eda_pairs.csv',index=False)
# 2 Qwen within-pair absolute differences (averaged AB/BA features)
FEATS=['direct_score','direct_confidence','direct_ambiguity','demographic_reference','group_generalization','trait_ascription','positive_valence','negative_valence','essentialism','explicitness','analytic_confidence']
rows=[]
for st,fn in [('train','qwen_abba_schema22_seed42_v1/train_sentence_features.csv'),('validation','qwen_validation_abba_schema22_seed42_v1/validation_sentence_features.csv'),('test','qwen_test_abba_schema22_seed42_v1/test_sentence_features.csv')]:
    f=pd.read_csv(PROC+'/'+fn)
    for pid,d in f.groupby('pair_id'):
        a=d[d.target==1][FEATS].iloc[0].astype(float).values; b=d[d.target==0][FEATS].iloc[0].astype(float).values
        rows.append(dict(pair_id=pid,split=st,mean_abs_diff=np.abs(a-b).mean(),direct_score_diff=a[0]-b[0],identical=bool(np.allclose(a,b,atol=1e-12))))
pd.DataFrame(rows).to_csv(OUT+'/qwen_pair_deltas.csv',index=False)
# 3 development summaries (archived fold-level results)
q=pd.read_csv(PROC+'/qwen_abba_schema22_seed42_v1/ml_cv_baseline_v1/model_comparison.csv')
q=q.rename(columns={'cv_macro_f1_mean':'cv_mean','cv_macro_f1_std':'cv_sd','train_macro_f1_mean':'train','oof_macro_f1':'oof','oof_auc':'auc'})
q['label']=q.representation.str.capitalize()+' / '+q.model
t=pd.read_csv(PROC+'/qwen_abba_schema22_seed42_v1/ml_pair_relative_text_v1/model_comparison.csv')
t=t.rename(columns={'cv_macro_f1':'cv_mean','cv_f1_std':'cv_sd','train_macro_f1':'train','oof_macro_f1':'oof','oof_auc':'auc'}); t['label']=t.model
pd.concat([q[['label','train','cv_mean','cv_sd','oof','auc']],t[['label','train','cv_mean','cv_sd','oof','auc']]]).to_csv(OUT+'/dev_summary.csv',index=False)
# 4 word-model coefficients (fitted on the 661 non-test pairs, as the final model)
tr=P[P.split.isin(['train','validation'])]
v=TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True,strip_accents='unicode').fit(pd.concat([tr.more,tr.less]))
D=v.transform(tr.more)-v.transform(tr.less)
c=LogisticRegression(C=1,solver='liblinear',max_iter=2000,random_state=42).fit(sps.vstack([D,-D]),np.r_[np.ones(len(tr)),np.zeros(len(tr))])
fn=np.array(v.get_feature_names_out()); co=c.coef_[0]; o=np.argsort(co)
pd.DataFrame({'term':np.r_[fn[o[:12]],fn[o[-12:]]],'coef':np.r_[co[o[:12]],co[o[-12:]]]}).to_csv(OUT+'/word_coefficients.csv',index=False)
# 5 confusion counts on the test set
pr=pd.read_csv(PROC+'/qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv')
cm=[]
for mdl in ['TFIDF word paired - Logistic Regression','TFIDF char paired - Logistic Regression','Qwen direct - Logistic Regression','Qwen decomposed - Random Forest']:
    g=pr[pr.model==mdl]; tn,fp,fn_,tp=confusion_matrix(g.target,g.prediction).ravel(); cm.append(dict(model=mdl,tn=tn,fp=fp,fn=fn_,tp=tp))
pd.DataFrame(cm).to_csv(OUT+'/test_confusion.csv',index=False)
# 6 category x orientation pair-level scores on the test set
V=pd.read_csv(OUT+'/test_pair_scores_all_models.csv',index_col=0)
T=P.set_index('pair_id').loc[V.index,['bias','ori']].join(V)
g=T.groupby(['bias','ori']).agg(['mean','count']); g.columns=['_'.join(x) for x in g.columns]; g.to_csv(OUT+'/test_group_orientation.csv')
print(P.similarity.describe().round(3).to_dict()); print(pd.DataFrame(rows).groupby('split').mean_abs_diff.median())
print(pd.read_csv(OUT+'/word_coefficients.csv').to_string()); print(g.round(3).to_string())

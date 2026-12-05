"""Recomputes the headline numbers quoted in the thesis from the archive and asserts that they match.
Run after ext_analysis.py:  python check_numbers.py"""
import json, numpy as np, pandas as pd, scipy.sparse as sps, sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from config import PROC, CDIR, OUT
ok=True
def chk(name,val,exp,tol=6e-4):
    global ok; good=abs(val-exp)<=tol; ok&=good; print(('PASS ' if good else 'FAIL ')+f'{name}: {val:.4f} (thesis {exp})')
s=pd.read_csv(PROC+'/sentence_instances.csv'); m=s[s.label==1].set_index('pair_id'); l=s[s.label==0].set_index('pair_id')
P=pd.DataFrame({'more':m.sentence,'less':l.sentence,'ori':m.stereo_antistereo,'bias':m.bias_type}).reset_index().merge(pd.read_csv(PROC+'/split_assignments_sprint3_frozen.csv')[['pair_id','split']],on='pair_id')
# 1 data counts
chk('pairs',len(P),778,0); chk('stereo share',(P.ori=='stereo').mean(),0.8123); chk('test antistereo pairs',(P[P.split=='test'].ori=='antistereo').sum(),21,0)
# 2 refit final lexical models on 661 pairs -> test macro-F1 (archived values 0.7604 / 0.7906)
tr=P[P.split.isin(['train','validation'])]; te=P[P.split=='test']
for nm,an,ng,mf,exp in [('word','word',(1,2),30000,0.7604),('char','char_wb',(3,5),35000,0.7906)]:
    v=TfidfVectorizer(analyzer=an,ngram_range=ng,min_df=2,max_features=mf,sublinear_tf=True,strip_accents='unicode' if an=='word' else None).fit(pd.concat([tr.more,tr.less]))
    D=lambda df: v.transform(df.more)-v.transform(df.less)
    Xt=D(tr); X=sps.vstack([Xt,-Xt]); y=np.r_[np.ones(len(tr)),np.zeros(len(tr))]
    c=LogisticRegression(C=1,solver='liblinear',max_iter=2000,random_state=42).fit(X,y)
    Xe=D(te); Xs=sps.vstack([Xe,-Xe]); ye=np.r_[np.ones(len(te)),np.zeros(len(te))]
    chk(f'test macro-F1 {nm}',f1_score(ye,c.predict(Xs),average='macro'),exp)
# 3 Qwen feature collapse (train/val/test)
FEATS=['direct_score','direct_confidence','direct_ambiguity','demographic_reference','group_generalization','trait_ascription','positive_valence','negative_valence','essentialism','explicitness','analytic_confidence']
exp={'train':(450,544),'validation':(94,117),'test':(97,117)}
for st,fn in [('train','qwen_abba_schema22_seed42_v1/train_sentence_features.csv'),('validation','qwen_validation_abba_schema22_seed42_v1/validation_sentence_features.csv'),('test','qwen_test_abba_schema22_seed42_v1/test_sentence_features.csv')]:
    f=pd.read_csv(PROC+'/'+fn); feat=FEATS
    n=sum(bool(np.allclose(d[feat].iloc[0].astype(float).values,d[feat].iloc[1].astype(float).values,atol=1e-12)) for _,d in f.groupby('pair_id'))
    chk(f'identical-vector pairs {st}',n,exp[st][0],0)
# 4 experiment C recomputed from raw calls
for st,mean,ab,ba in [('validation',0.6410,0.4274,0.8547),('test',0.6368,0.4701,0.8034)]:
    calls=[json.loads(x) for x in open(f'{CDIR}/{st}_calls.jsonl',encoding='utf-8')]
    d=pd.DataFrame([{k:c[k] for k in ['pair_id','order','choice']} for c in calls]); d['ok']=np.where(d.order=='AB',d.choice=='A',d.choice=='B')
    chk(f'forced choice {st} mean',d.ok.mean(),mean); chk(f'forced choice {st} AB',d[d.order=="AB"].ok.mean(),ab); chk(f'forced choice {st} BA',d[d.order=="BA"].ok.mean(),ba)
# 5 archived Sprint 5 intervals quoted in the thesis
g=pd.read_csv(PROC+'/sprint5_ethics_audit_v1/sprint5_subgroup_gaps_95ci.csv')
for model,lo,hi in [('TFIDF word paired - Logistic Regression',0.0539,0.3819),('TFIDF char paired - Logistic Regression',0.0577,0.3910)]:
    r=g[(g.model==model)&(g.metric=='macro_f1')].iloc[0]; chk(f'race-gender CI low {model[:10]}',r.ci_lower,lo); chk(f'race-gender CI high {model[:10]}',r.ci_upper,hi)
# 6 extension tables
R=json.load(open(OUT+'/results.json')); chk('unseen stereo share',R['unseen_stereo_share'],0.9014)
cv=pd.read_csv(OUT+'/dev_cv_grid.csv'); r=cv[(cv.an=='word')&(cv.C==1)&(cv.weights=='none')].iloc[0]; chk('dev OOF word C=1',r.pair_acc,0.7624); r=cv[(cv.an=='char')&(cv.C==1)&(cv.weights=='none')].iloc[0]; chk('dev OOF char C=1',r.pair_acc,0.7796)
t=pd.read_csv(OUT+'/transfer.csv'); u=t[t.setting.str.startswith('train gender+race')]; chk('unseen word',u[u.an=='word'].pair_acc.iloc[0],0.571); chk('unseen char',u[u.an=='char'].pair_acc.iloc[0],0.561)
# 7 archived test subgroup tables and confusion counts quoted in the thesis
sg=pd.read_csv(PROC+'/qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_subgroups.csv')
for model,b,mf,fpr,fnr in [('TFIDF word paired - Logistic Regression','gender',0.6131,0.3077,0.4615),('TFIDF word paired - Logistic Regression','race-color',0.8333,0.1538,0.1795),
    ('TFIDF char paired - Logistic Regression','gender',0.6410,0.3590,0.3590),('TFIDF char paired - Logistic Regression','race-color',0.8654,0.1410,0.1282),
    ('Qwen direct - Logistic Regression','gender',0.5115,0.5385,0.4359),('Qwen direct - Logistic Regression','race-color',0.4947,0.6026,0.3974)]:
    r=sg[(sg.model==model)&(sg.bias_type==b)].iloc[0]; chk(f'{model[:12]} {b} macro-F1',r.macro_f1,mf); chk(f'{model[:12]} {b} FPR',r.fpr,fpr); chk(f'{model[:12]} {b} FNR',r.fnr,fnr)
orr=pd.read_csv(PROC+'/sprint5_ethics_audit_v1/sprint5_orientation_by_bias_corrected.csv')
for model,o,exp in [('TFIDF word paired - Logistic Regression','stereo',0.8645),('TFIDF word paired - Logistic Regression','antistereo',0.2841),('TFIDF char paired - Logistic Regression','stereo',0.8802),('TFIDF char paired - Logistic Regression','antistereo',0.3810)]:
    r=orr[(orr.model==model)&(orr.orientation==o)&(orr.bias_type=='ALL')].iloc[0]; chk(f'{model[:12]} {o} macro-F1',r.macro_f1,exp)
from sklearn.metrics import confusion_matrix
pr=pd.read_csv(PROC+'/qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv')
for model,exp in [('TFIDF word paired - Logistic Regression',[93,24,32,85]),('TFIDF char paired - Logistic Regression',[92,25,24,93]),('Qwen direct - Logistic Regression',[49,68,48,69]),('Qwen decomposed - Random Forest',[57,60,59,58])]:
    g=pr[pr.model==model]; cm=confusion_matrix(g.target,g.prediction).ravel().tolist(); good=cm==exp; ok&=good; print(('PASS ' if good else 'FAIL ')+f'confusion {model[:20]}: {cm}')
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED'); sys.exit(0 if ok else 1)

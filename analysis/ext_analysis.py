"""Extension analyses (a/b/c) for the thesis. Reads the frozen archive; writes CSV/JSON to ./out.
Run: python ext_analysis.py  (paths below point to the unzipped evidence archive)."""
import json, os, numpy as np, pandas as pd, scipy.sparse as sps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from config import EV, PROC, CDIR, OUT, SEED
os.makedirs(OUT,exist_ok=True)
rng=np.random.default_rng(SEED); R={}  # NB: results depend on the order of RNG calls; do not reorder the analyses
# ---------- data
s=pd.read_csv(PROC+'/sentence_instances.csv')
m=s[s.label==1].set_index('pair_id'); l=s[s.label==0].set_index('pair_id')
P=pd.DataFrame({'more':m.sentence,'less':l.sentence,'bias':m.bias_type,'ori':m.stereo_antistereo}).reset_index()
sp=pd.read_csv(PROC+'/split_assignments_sprint3_frozen.csv')[['pair_id','split']]
cv=pd.read_csv(PROC+'/cv_folds_sprint3_frozen.csv')
P=P.merge(sp,on='pair_id').merge(cv,on='pair_id',how='left')
# ---------- A. verify experiment C from raw calls
def load_calls(f): return [json.loads(x) for x in open(f,encoding='utf-8')]
def c_verify(stage):
    calls=load_calls(f'{CDIR}/{stage}_calls.jsonl'); d=pd.DataFrame([{k:c[k] for k in ['pair_id','order','choice','correct']} for c in calls])
    d['recomp']=np.where(d.order=='AB',d.choice=='A',d.choice=='B')
    assert (d.recomp==d.correct).all(), 'stored correctness mismatch'
    pv=d.pivot(index='pair_id',columns='order',values='recomp').astype(int)
    pv['score']=(pv.AB+pv.BA)/2
    pa=d.pivot(index='pair_id',columns='order',values='choice')
    pv['stable']=((pa.AB=='A')==(pa.BA=='B'))  # same original member chosen in both orders? AB:A=more ; BA:B=more
    pv['same_member']=((pa.AB=='A')&(pa.BA=='B'))|((pa.AB=='B')&(pa.BA=='A'))
    return d,pv
res={}
for st in ['validation','test']:
    d,pv=c_verify(st); pv=pv.reset_index().merge(P[['pair_id','bias','ori']],on='pair_id')
    res[st]=pv
    R[f'C_{st}']=dict(n=len(pv),mean=pv.score.mean(),AB=pv.AB.mean(),BA=pv.BA.mean(),A_rate=(d.choice=='A').mean(),
        same_member=pv.same_member.mean(),both_correct=int((pv.score==1).sum()),once=int((pv.score==.5).sum()),both_wrong=int((pv.score==0).sum()),
        by_bias=pv.groupby('bias').score.mean().to_dict(),by_ori=pv.groupby('ori').score.mean().to_dict(),n_ori=pv.ori.value_counts().to_dict())
def boot_ci(x,B=10000):
    x=np.asarray(x,float); n=len(x); idx=rng.integers(0,n,(B,n)); b=x[idx].mean(1); return np.percentile(b,[2.5,97.5])
def signflip_p(x,B=10000):
    x=np.asarray(x,float)-0.5; obs=abs(x.mean()); sg=rng.choice([-1,1],(B,len(x))); null=np.abs((sg*x).mean(1)); return (1+(null>=obs-1e-12).sum())/(B+1)
for st in res:
    R[f'C_{st}']['ci']=list(boot_ci(res[st].score)); R[f'C_{st}']['p']=signflip_p(res[st].score)
    for g,col in [('ori','ori'),('bias','bias')]:
        for k,gg in res[st].groupby(col): R[f'C_{st}'][f'ci_{k}']=list(boot_ci(gg.score))
# ---------- lexical models
def vec(an):
    return TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True,strip_accents='unicode') if an=='word' else TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=35000,sublinear_tf=True)
def fit_pred(tr,te,an,C=1.0,w=None):
    v=vec(an).fit(pd.concat([tr.more,tr.less]))
    def X(df):
        d=v.transform(df.more)-v.transform(df.less); return d
    Xt=X(tr); Xe=X(te)
    Xs=sps.vstack([Xt,-Xt]); ys=np.r_[np.ones(len(tr)),np.zeros(len(tr))]
    clf=LogisticRegression(C=C,solver='liblinear',max_iter=2000,random_state=42)
    clf.fit(Xs,ys,sample_weight=None if w is None else np.r_[w,w])
    dec=Xe@clf.coef_[0]; b=clf.intercept_[0]
    ps=np.r_[(dec+b>0),(-dec+b>0)].astype(int); ys_e=np.r_[np.ones(len(te)),np.zeros(len(te))]
    return dict(pair=((dec>0)+0.5*(dec==0)).astype(float),mf1=f1_score(ys_e,ps,average='macro'),clf=clf,vec=v)
def pair_metrics(pair,df):
    d=dict(n=len(df),pair_acc=float(np.mean(pair)))
    for o in ['stereo','antistereo']:
        k=(df.ori.values==o); d[f'{o}_acc']=float(np.mean(pair[k])) if k.any() else None; d[f'n_{o}']=int(k.sum())
    return d
# ---------- B1/B2 dev CV (frozen folds): weights + C grid
dev=P[P.split=='train'].copy(); rows=[]
for an in ['word','char']:
    for C in [0.1,0.3,1,3,10,30]:
        for wmode in ['none','antistereo_balanced']:
            pairs=np.full(len(dev),np.nan); mf=[]
            for k in [1,2,3,4,5]:
                tr=dev[dev.cv_fold!=k]; te=dev[dev.cv_fold==k]
                w=None
                if wmode!='none':
                    na=(tr.ori=='antistereo').sum(); ns=len(tr)-na; w=np.where(tr.ori=='antistereo',ns/na,1.0)
                r=fit_pred(tr,te,an,C,w); pairs[(dev.cv_fold==k).values]=r['pair']
            oof=dev[dev.cv_fold>0]; pr=pairs[(dev.cv_fold>0).values]
            mm=pair_metrics(pr,oof); mm.update(an=an,C=C,weights=wmode); rows.append(mm)
cvdf=pd.DataFrame(rows); cvdf.to_csv(OUT+'/dev_cv_grid.csv',index=False); print(cvdf.round(4).to_string())
# ---------- B3 transfer between categories (non-test pairs only) + within-category CV
nt=P[P.split.isin(['train','validation'])].reset_index(drop=True); trows=[]
for an in ['word','char']:
    for a,b in [('gender','race-color'),('race-color','gender')]:
        tr=nt[nt.bias==a]; te=nt[nt.bias==b]; r=fit_pred(tr,te,an); mm=pair_metrics(r['pair'],te)
        lo,hi=boot_ci(r['pair']); mm.update(an=an,setting=f'train {a} -> {b}',ci_lo=lo,ci_hi=hi,macro_f1=r['mf1']); trows.append(mm)
    for b in ['gender','race-color']:
        d=nt[nt.bias==b].reset_index(drop=True); pr=np.zeros(len(d))
        for tri,tei in KFold(5,shuffle=True,random_state=42).split(d):
            pr[tei]=fit_pred(d.iloc[tri],d.iloc[tei],an)['pair']
        mm=pair_metrics(pr,d); lo,hi=boot_ci(pr); mm.update(an=an,setting=f'within {b} (5-fold CV)',ci_lo=lo,ci_hi=hi,macro_f1=np.nan); trows.append(mm)
# ---------- B3b unseen categories (730 pairs never analysed before)
raw=pd.read_csv(EV+'/crows_pairs_anonymized.csv')
oth=raw[~raw.bias_type.isin(['gender','race-color'])].rename(columns={'sent_more':'more','sent_less':'less','stereo_antistereo':'ori','bias_type':'bias'})[['more','less','ori','bias']].reset_index(drop=True)
R['unseen_n']=len(oth); R['unseen_stereo_share']=float((oth.ori=='stereo').mean())
for an in ['word','char']:
    r=fit_pred(nt,oth,an); mm=pair_metrics(r['pair'],oth); lo,hi=boot_ci(r['pair']); mm.update(an=an,setting='train gender+race-color (661) -> 730 unseen-category pairs',ci_lo=lo,ci_hi=hi,macro_f1=r['mf1']); trows.append(mm)
    for b,g in oth.groupby('bias'):
        mm=pair_metrics(r['pair'][(oth.bias==b).values],g); mm.update(an=an,setting=f'  unseen: {b}',ci_lo=np.nan,ci_hi=np.nan,macro_f1=np.nan); trows.append(mm)
tdf=pd.DataFrame(trows); tdf.to_csv(OUT+'/transfer.csv',index=False); print(tdf.round(3).to_string())
# ---------- B4 test-set pair-level comparison incl. C
pred=pd.read_csv(PROC+'/qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv')
def pair_vec(model):
    q=pred[pred.model==model]; mo=q[q.target==1].set_index('pair_id').score; le=q[q.target==0].set_index('pair_id').score
    return ((mo>le)+0.5*(mo==le)).astype(float)
tp=P[P.split=='test'][['pair_id','bias','ori']].set_index('pair_id')
mods={'Word TF-IDF (paired LR)':'TFIDF word paired - Logistic Regression','Char TF-IDF (paired LR)':'TFIDF char paired - Logistic Regression','Qwen direct + LR':'Qwen direct - Logistic Regression','Qwen decomposed + RF':'Qwen decomposed - Random Forest'}
V=pd.DataFrame({k:pair_vec(v) for k,v in mods.items()}); V['Qwen forced choice (V2)']=res['test'].set_index('pair_id').score
V=V.loc[tp.index]; V.to_csv(OUT+'/test_pair_scores_all_models.csv')
rows=[]
for c in V.columns:
    x=V[c].values; lo,hi=boot_ci(x); rows.append(dict(model=c,mean=x.mean(),lo=lo,hi=hi,p_vs_chance=signflip_p(x),
        stereo=x[tp.ori.values=='stereo'].mean(),anti=x[tp.ori.values=='antistereo'].mean()))
cmp_=pd.DataFrame(rows); cmp_.to_csv(OUT+'/test_model_vs_chance.csv',index=False); print(cmp_.round(4).to_string())
dif=[]
for a,b in [('Word TF-IDF (paired LR)','Char TF-IDF (paired LR)'),('Word TF-IDF (paired LR)','Qwen forced choice (V2)'),('Char TF-IDF (paired LR)','Qwen forced choice (V2)'),('Qwen forced choice (V2)','Qwen direct + LR'),('Qwen forced choice (V2)','Qwen decomposed + RF'),('Word TF-IDF (paired LR)','Qwen direct + LR')]:
    d=(V[a]-V[b]).values; lo,hi=boot_ci(d); 
    sgn=rng.choice([-1,1],(10000,len(d))); null=np.abs((sgn*d).mean(1)); p=(1+(null>=abs(d.mean())-1e-12).sum())/10001
    dif.append(dict(A=a,B=b,diff=d.mean(),lo=lo,hi=hi,p_signflip=p))
pd.DataFrame(dif).to_csv(OUT+'/test_pairwise_differences.csv',index=False); print(pd.DataFrame(dif).round(4).to_string())
# word vs char exact McNemar (pair-level correct 0/1)
a=V['Word TF-IDF (paired LR)']==1; b=V['Char TF-IDF (paired LR)']==1; n01=int((~a&b).sum()); n10=int((a&~b).sum())
from scipy.stats import binomtest
R['mcnemar_word_char']=dict(n_word_only=n10,n_char_only=n01,p=binomtest(min(n01,n10),n01+n10,0.5).pvalue if n01+n10>0 else 1)
# reference levels
for nm,df in [('all778',P),('test',P[P.split=='test'])]:
    R[f'stereo_share_{nm}']=float((df.ori=='stereo').mean())
R['stereo_share_by_bias']=P.groupby('bias').ori.apply(lambda x:(x=='stereo').mean()).to_dict()
json.dump(R,open(OUT+'/results.json','w'),indent=1,default=float); print(json.dumps(R,indent=1,default=float))

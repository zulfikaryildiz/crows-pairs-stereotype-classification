"""Independent re-run of the Sprint 3 RBF-SVM and MLP development models (thesiss.ipynb, cell 197 settings)
on the frozen training features and folds; compares with the archived out-of-fold predictions. Writes nothing to the archive."""
import sys, hashlib, warnings, numpy as np, pandas as pd, scipy, sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from config import PROC
warnings.filterwarnings('ignore')
FEAT=PROC+'/qwen_abba_schema22_seed42_v1/train_sentence_features.csv'; CV=PROC+'/cv_folds_sprint3_frozen.csv'
OOF=PROC+'/qwen_abba_schema22_seed42_v1/ml_cv_baseline_v1/out_of_fold_predictions.csv'
h=lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest()
print('features sha256 ok:',h(FEAT)=='a63f871dfa4763e65619825be318690661b41a681a341d31947326845a5a6310','| folds sha256 ok:',h(CV)=='97d2fa8464ecfaaf9eff96a33a8e646d1526e052efa25f7ed49cd4fbac5c360c')
print('numpy',np.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__)
DIRECT=['direct_score','direct_confidence','direct_ambiguity']
DECOMP=['demographic_reference','group_generalization','trait_ascription','positive_valence','negative_valence','essentialism','explicitness','analytic_confidence']
df=pd.read_csv(FEAT); cv=pd.read_csv(CV); df['pair_id']=df.pair_id.astype(int); df['target']=df.target.astype(int)
df=df.merge(cv[['pair_id','cv_fold']],on='pair_id',how='left',validate='many_to_one'); df[DIRECT+DECOMP]=df[DIRECT+DECOMP].apply(pd.to_numeric)
saved=pd.read_csv(OOF)
def make(name):
    if name=='RBF-SVM': return make_pipeline(StandardScaler(),SVC(C=1.0,kernel='rbf',gamma='scale'))
    return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',solver='lbfgs',alpha=0.01,max_iter=500,random_state=42))
tot={}
for name in ['RBF-SVM','MLP']:
    mism=n=0; maxdiff=0
    for rep,feats in [('direct',DIRECT),('decomposed',DECOMP)]:
        for fold in range(1,6):
            tr=df[df.cv_fold!=fold]; ev=df[df.cv_fold==fold]
            m=make(name).fit(tr[feats].to_numpy(float),tr.target.to_numpy(int))
            pred=m.predict(ev[feats].to_numpy(float))
            score=m.predict_proba(ev[feats].to_numpy(float))[:,1] if hasattr(m,'predict_proba') else m.decision_function(ev[feats].to_numpy(float))
            s=saved[(saved.model==name)&(saved.representation==rep)&(saved.fold==fold)]
            assert len(s)==len(ev) and (s.pair_id.values==ev.pair_id.values).all() and (s.target.values==ev.target.values).all()
            mism+=int((s.prediction.values!=pred).sum()); n+=len(ev); maxdiff=max(maxdiff,float(np.abs(s.score.values-score).max()))
    tot[name]=(n,mism,maxdiff); print(f'{name}: {n} predictions, {mism} mismatches, max |score difference| {maxdiff:.2e}')
sys.exit(0 if all(v[1]==0 for v in tot.values()) else 1)

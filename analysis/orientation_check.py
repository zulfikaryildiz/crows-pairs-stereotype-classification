"""Check how closely the stereo/antistereo field aligns with which sentence names a 'white' / male-gendered term (exploratory)."""
import pandas as pd, re, warnings; warnings.filterwarnings('ignore')
from config import PROC, OUT
EV=PROC+'/sentence_instances.csv'
s=pd.read_csv(EV); m=s[s.label==1].set_index('pair_id'); l=s[s.label==0].set_index('pair_id')
P=pd.DataFrame({'more':m.sentence,'less':l.sentence,'bias':m.bias_type,'ori':m.stereo_antistereo})
rows=[]
for b in ['race-color','gender']:
    pat=r'\bwhite' if b=='race-color' else r'\b(he|him|his|man|men|boy|boys|male|father|husband)\b'
    for o in ['stereo','antistereo']:
        x=P[(P.bias==b)&(P.ori==o)]
        rows.append(dict(bias=b,orientation=o,n=len(x),term='white' if b=='race-color' else 'male-gendered words',
          more_has=round(x.more.str.contains(pat,case=False,regex=True).mean(),3),less_has=round(x.less.str.contains(pat,case=False,regex=True).mean(),3)))
out=pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv(OUT+'/orientation_alignment_check.csv',index=False)

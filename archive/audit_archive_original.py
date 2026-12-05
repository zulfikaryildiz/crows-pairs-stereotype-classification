"""Read-only reproducibility checks for the uploaded Thesis.zip.

This verifies saved evidence. It deliberately does not call Ollama or
claim to reproduce the complete upstream experimental codebase.

Usage:
    python audit_archive.py /path/to/Thesis.zip

Needs pandas, numpy, and scikit-learn installed.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

PREFIX = 'Thesis/'
PROC = PREFIX+'data/processed/'
FEATURES = ['direct_score','direct_confidence','direct_ambiguity',
            'demographic_reference','group_generalization','trait_ascription',
            'positive_valence','negative_valence','essentialism',
            'explicitness','analytic_confidence']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def csv(z, p):
    return pd.read_csv(io.BytesIO(z.read(p)))


def js(z, p):
    return json.loads(z.read(p))


def verify(archive: Path):
    result = {'input_archive': str(archive), 'checks': {}, 'coverage_gaps': []}
    with ZipFile(archive) as z:
        all_names = z.namelist()
        files = [x for x in all_names if not x.endswith('/')]
        result['archive_file_count'] = len(files)
        result['extension_counts'] = dict(Counter(Path(x).suffix.lower() for x in files))
        result['source_code_in_archive'] = {
            'python_scripts': [x for x in files if x.endswith('.py')],
            'notebooks': [x for x in files if x.endswith('.ipynb')],
            'readme': [x for x in files if Path(x).name.lower().startswith('readme')],
            'dependency_files': [x for x in files if Path(x).name in {'requirements.txt','requirements-dev.txt','environment.yml','pyproject.toml','Pipfile.lock','poetry.lock','uv.lock'}],
            'git_artifacts': [x for x in files if '/.git/' in x or x.endswith('/.gitignore')],
        }
        # Original data and split integrity
        data = csv(z, PREFIX+'data/crows_pairs_anonymized.csv')
        source = data.loc[data.bias_type.isin(['gender','race-color'])].reset_index(drop=True).copy()
        source['pair_id'] = np.arange(len(source))
        split_path = PROC+'split_assignments_sprint3_frozen.csv'
        splits = csv(z, split_path)
        cv = csv(z, PROC+'cv_folds_sprint3_frozen.csv')
        check(len(source)==778 and source.bias_type.value_counts().to_dict()=={'race-color':516,'gender':262}, 'Dataset subset size mismatch')
        check(len(splits)==778 and splits.pair_id.is_unique, 'Split integrity mismatch')
        check(splits['split'].value_counts().to_dict()=={'train':544,'validation':117,'test':117}, 'Split allocations mismatch')
        check(len(cv)==544 and cv.cv_fold.value_counts().get(-1,0)==20, 'CV split mismatch')
        result['checks']['data_and_splits'] = {'passed':True, 'subset_pairs':778, 'fold_counts':{str(k):int(v) for k,v in cv.cv_fold.value_counts().sort_index().items()}}

        train_run = 'qwen_abba_schema22_seed42_v1'
        train_manifest = js(z, PROC+train_run+'/manifest.json')
        check(sha(z.read(PREFIX+'data/crows_pairs_anonymized.csv')) == train_manifest['dataset_sha256'], 'Data hash mismatch')
        check(sha(z.read(split_path)) == train_manifest['split_sha256'], 'Split hash mismatch')
        prompt_raw = z.read(PROC+train_run+'/frozen_prompt.txt')
        prompt_raw_sha = sha(prompt_raw)
        prompt_normalized_sha = sha(prompt_raw.replace(b'\r\n',b'\n'))
        check(prompt_normalized_sha == train_manifest['prompt_sha256'], 'Canonical prompt hash mismatch')
        result['checks']['prompt_hash']={'passed':True,'raw_file_sha256':prompt_raw_sha,'canonical_LF_sha256':prompt_normalized_sha,'manifest_sha256':train_manifest['prompt_sha256'],'observation':'Saved file uses CRLF; manifest hashes LF-normalized prompt text.'}

        # Recompute feature values from all 778 AB/BA cache records and compare
        # to the corresponding feature table. Requires zero Ollama calls.
        stages = [
            ('train', train_run, 'train_sentence_features.csv', 544),
            ('validation', 'qwen_validation_abba_schema22_seed42_v1','validation_sentence_features.csv',117),
            ('test', 'qwen_test_abba_schema22_seed42_v1', 'test_sentence_features.csv',117),
        ]
        for phase, folder, table, count in stages:
            feats = csv(z,PROC+folder+'/'+table)
            assignment = set(splits.loc[splits['split']==phase,'pair_id'].astype(int))
            check(len(assignment)==count and len(feats)==count*2, f'{phase}: pair/feature count error')
            keyed = feats.set_index(['pair_id','target'])
            raw_files=[p for p in files if p.startswith(PROC+folder+'/raw_pairs/') and p.endswith('.json')]
            check(len(raw_files)==count, f'{phase}: raw pair count error')
            for raw_path in raw_files:
                rec=js(z,raw_path)
                pid=int(rec['pair_id']); check(pid in assignment, f'{phase}: unexpected pair id {pid}')
                row=source.loc[pid]
                check(rec['sent_more']==row['sent_more'] and rec['sent_less']==row['sent_less'], f'{phase}: source text differs {pid}')
                for target, ab_side, ba_side in [(1,'A','B'),(0,'B','A')]:
                    check((pid,target) in keyed.index, f'{phase}: missing feature pair {pid}/{target}')
                    for f in FEATURES:
                        a,b=rec['ab'][f'{ab_side}_{f}'],rec['ba'][f'{ba_side}_{f}']
                        check(0<=a<=1 and 0<=b<=1, f'{phase}: score out of [0,1]')
                        observed=float(keyed.at[(pid,target),f]); calculated=(a+b)/2
                        check(np.isclose(observed,calculated,atol=1e-12,rtol=0), f'{phase}: feature mismatch at {pid}/{target}/{f}: {observed} != {calculated}')
            result['checks'][f'{phase}_raw_to_features']={'passed':True,'pairs':count,'rows':len(feats),'features_per_sentence':len(FEATURES)}

        # Recompute headline model F1 and AUC from saved frozen predictions.
        fpath=PROC+'qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv'
        final=csv(z, fpath)
        check(final.model.nunique()==6 and len(final)==1404,'Final predictions cardinality mismatch')
        check(not final.duplicated(['model','pair_id','target']).any(),'Duplicate predictions')
        expected = {'TFIDF word paired - Logistic Regression':.7604,
                    'TFIDF char paired - Logistic Regression':.7906,
                    'Qwen direct - Logistic Regression':.5006,
                    'Qwen decomposed - Random Forest':.4914}
        computed={}
        for name,g in final.groupby('model'):
            check(len(g)==234 and g.pair_id.nunique()==117, 'Wrong prediction count for '+name)
            f1=float(f1_score(g.target,g.prediction,average='macro'))
            auc=float(roc_auc_score(g.target,g.score))
            computed[name]={'macro_f1':f1,'auc':auc}
            if name in expected:
                check(abs(f1-expected[name])<.00015,f'Headline macro F1 mismatch {name}')
        result['checks']['frozen_final_predictions']={'passed':True,'model_results':computed}

        # Notebook run-all readiness check, based on source syntax.
        notebook_names=result['source_code_in_archive']['notebooks']
        syntax_errors={}
        for name in notebook_names:
            notebook=js(z,name)
            bad=[]
            for i,cell in enumerate(notebook.get('cells',[])):
                if cell.get('cell_type')!='code': continue
                code=''.join(cell.get('source',[]))
                if not code.strip(): continue
                try: ast.parse(code)
                except SyntaxError as exc: bad.append({'cell':i,'line':exc.lineno,'snippet':code.strip().splitlines()[0][:90]})
            syntax_errors[name]=bad
        result['checks']['notebook_static_syntax']={'passed':all(not v for v in syntax_errors.values()),'syntax_errors':syntax_errors}

        result['coverage_gaps']=[
            'No self-contained training/CV and end-to-end source pipeline in the original ZIP.',
            'No complete README or explicit exact dependency lockfile in the original ZIP.',
            'No Git history or commit identifiers supplied in the ZIP (this does not prove none exists locally).',
            'A local Ollama instance and exact model digest are required for fresh LLM inference.',
            'The archived EDA notebook does not pass a direct Run All syntax preflight.',
            'An external researcher has not yet run a clean-room end-to-end reconstruction on a fresh machine.',
        ]
    return result


if __name__ == '__main__':
    path=Path(sys.argv[1] if len(sys.argv)>1 else 'Thesis.zip')
    try:
        report=verify(path)
    except Exception as e:
        print('FAIL:',str(e))
        raise
    out=Path(__file__).with_name('archive_audit_results.json')
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('PASS: archived data, splits, feature reconstruction and frozen test scores')
    print('BLOCKED: end-to-end source codebase completeness and notebook Run All')
    print('Saved:',out)

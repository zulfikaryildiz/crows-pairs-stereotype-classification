"""Paths for all analysis scripts. Set environment variables or edit the defaults.
Defaults follow the repository layout, so no environment variables are needed:
THESIS_EVIDENCE : ../data   (crows_pairs_anonymized.csv and processed/)
THESIS_EXPC     : ../experiment_c/Qwen_ForcedChoice_C_V2_Results
THESIS_OUT      : ../results (CSV/JSON tables)
THESIS_FIG      : ../figures"""
import os
HERE=os.path.dirname(os.path.abspath(__file__))
EV=os.environ.get('THESIS_EVIDENCE',os.path.join(HERE,'..','data'))
PROC=EV+'/processed'
CDIR=os.environ.get('THESIS_EXPC',os.path.join(HERE,'..','experiment_c','Qwen_ForcedChoice_C_V2_Results'))
OUT=os.environ.get('THESIS_OUT',os.path.join(HERE,'..','results'))
FIG=os.environ.get('THESIS_FIG',os.path.join(HERE,'..','figures'))
SEED=42

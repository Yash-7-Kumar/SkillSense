"""Runs the 12 notebooks of the project in order, each from its own folder.

From this folder, with the .venv Python
    python main.py           runs steps 1 to 12
    python main.py 6         runs steps 6 to 12 (the files of steps 1 to 5 must already exist)
    python main.py 6 6       runs only step 6

Each notebook is run top to bottom and saved with its new outputs, the same as "Restart and Run All".
"""
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

STEPS = [
    'Data_Processing/preProcess.ipynb',               # 1  cleaning + EDA
    'Feature_Engineering/feature_engineering.ipynb',  # 2  company split + encoding
    'Modeling/baselines_and_ablation.ipynb',          # 3  midsem baseline
    'Feature_Engineering/tfidf_features.ipynb',       # 4  pay removal, TF IDF, skill flags
    'Modeling/tfidf_models.ipynb',                    # 5  Ridge with TF IDF
    'Modeling/tree_models.ipynb',                     # 6  tree models
    'Modeling/ann_models.ipynb',                      # 7  neural network
    'Modeling/elastic_net.ipynb',                     # 8  choice of penalty, final model
    'Error_Analysis/error_analysis.ipynb',            # 9  error analysis
    'Error_Analysis/ablations.ipynb',                 # 10 ablations
    'Modeling/experimentation.ipynb',                 # 11 experimentation
    'Modeling/final_test_evaluation.ipynb',           # 12 test set, once
]

ROOT = Path(__file__).parent
first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
last = int(sys.argv[2]) if len(sys.argv) > 2 else len(STEPS)

# the notebooks start a kernel called "python", so this Python (the .venv one) goes first on the PATH
os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']

for step in range(first, last + 1):
    path = ROOT / STEPS[step - 1]
    print(f'Step {step} {path.name} started', flush=True)
    start = time.time()
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': str(path.parent)}}).execute()
    nbformat.write(nb, path)
    print(f'Step {step} done in {(time.time() - start) / 60:.1f} min', flush=True)

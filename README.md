# Group 15. Salary prediction from LinkedIn job postings (endsem)

AI201 Introduction to Machine Learning, IIIT Delhi, Monsoon 2026.
Team. Saif Nasim, Yash Kumar, Samarjeet Singh, Vaibhav Garg.

The project predicts the yearly salary of a US job posting. The models are fitted on log(salary), and the results
are reported in dollars.

- **Steps 1 to 3** are the midsem work, now written as `sklearn` pipelines. They produce byte for byte the same
  outputs as the midsem submission.
- **Steps 4 to 8** are new. Text features (regex + TF IDF written from scratch), skill premiums, tree models, a neural
  network, and the choice of penalty.
- **Final model. Elastic Net** (step 8, validation MAE **$21,509**).
- **`Error_Analysis/`.** Where and why the final model is wrong, and ablations.
- **`Modeling/experimentation.ipynb`.** The models beyond the final one and the one experiment that added information.

## Final model and conclusions

| | Validation MAE | Median % error | Predicted within 20% |
|---|---|---|---|
| Median salary for everyone | $42,389 | 41.0% | 23.9% |
| Midsem baseline (Ridge, structured features) | $30,159 | 26.1% | 40.1% |
| **Final. Elastic Net, structured + title + description TF IDF** | **$21,509** | **17.6%** | **55.4%** |
| Experiment. Ridge + years and education, averaged with kNN on sentence embeddings | $21,404 | 16.6% | 57.6% |

**Final test result** (run once, model refitted on train + validation, 5,376 postings from unseen companies).

| | Test MAE (95% interval) | Median % error | Within 20% |
|---|---|---|---|
| Midsem baseline | $29,575 ($27,640 to $31,610) | 24.8% | 41.2% |
| **Final Elastic Net** | **$21,658 ($19,919 to $23,738)** | **16.9%** | **57.7%** |

- **The test MAE matches validation.** $21,658 against $21,509.
- **The 80% salary range contains 80.9%** of test salaries.

- **The problem is essentially linear.** Trees and a neural network land within about 1.6% of Elastic Net.
- **New information does not clearly help either.** The experiment with years, education and sentence embeddings is
  only 0.5% better, within the noise of one validation set.
- **The remaining error comes from the data.**
  - The highest paid 10% of postings cause about 29% of the error, and many of the worst cases look like wrongly
    entered salaries.
  - The ranges posted by employers are about ±14% wide.
  - The learning curve is still falling, so more training data would help.

## Steps 1 to 3 as `sklearn` pipelines

| Step | Pipeline |
|---|---|
| 1. Cleaning | `cleaning = Pipeline([...])`. `FunctionTransformer` steps for the fixed rules (state, dropped columns, industry, job function, USD, duplicates, missing rows), and `SimpleImputer` inside a `ColumnTransformer` for the fills (remote → 0, missing categories → "Unknown"). One call, `cleaning.fit_transform(raw)`. |
| 2. Preparation and encoding | `preparation` pipeline ($15k to $1M rule, known company) → `GroupShuffleSplit` by company → `build_encoder()` pipeline (`ColumnTransformer` with `OneHotEncoder` or a multi hot `CountVectorizer`, then integer output), fitted on train only. |
| 3. Models | `TransformedTargetRegressor(log/exp)` around each model. Alpha is chosen by `GridSearchCV` + `PredefinedSplit` on the validation set. The ablation drops each feature group with a `ColumnTransformer` in front of the model. |

The EDA in step 1 (plots and tables) is analysis, not part of the pipeline, so it stays as ordinary code.

## Folder layout

| Folder | Notebook | Reads | Writes |
|---|---|---|---|
| `Raw_Data/` | none | the Kaggle CSVs (see below) | none |
| `Data_Processing/` | 1. `preProcess.ipynb`, cleaning + EDA | `Raw_Data/` | `cleaned_data.csv`, `figures/` |
| `Feature_Engineering/` | 2. `feature_engineering.ipynb`, 70/15/15 company split + encoding | `cleaned_data.csv` | `train.csv`, `val.csv`, `test.csv` |
| `Modeling/` | 3. `baselines_and_ablation.ipynb`, OLS, Ridge and Lasso baseline + ablation | `train.csv`, `val.csv` | `experiment_log.csv`, `figures/` |
| `Feature_Engineering/` | **4. `tfidf_features.ipynb`**, pay text removal (regex) + TF IDF from scratch, skill flags + skill premiums (`sklearn` pipeline) | `cleaned_data.csv`, `train/val/test.csv` | `tfidf/`, `skills/`, `figures/skill_premiums.png` |
| `Modeling/` | **5. `tfidf_models.ipynb`**, Ridge with TF IDF, ablation, leakage check | `train.csv`, `val.csv`, `tfidf/` | `experiment_log_tfidf.csv`, `figures/tfidf_*.png` |
| `Modeling/` | **6. `tree_models.ipynb`**, tree → pruned tree → bagging → random forest → boosting, one stage at a time | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `skills/` | `experiment_log_trees.csv`, `figures/trees_*.png` |
| `Modeling/` | **7. `ann_models.ipynb`**, neural network (PyTorch on the GPU, via skorch), one stage at a time | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz` | `experiment_log_ann.csv`, `figures/ann_*.png` |
| `Modeling/` | **8. `elastic_net.ipynb`**, Ridge, Lasso and Elastic Net on the T2 features. **Final model, Elastic Net** | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `skills/` | `experiment_log_elastic_net.csv`, `figures/penalty_size_vs_error.png` |
| `Error_Analysis/` | **9. `error_analysis.ipynb`**, errors of the final model by salary level and subgroup, label noise, worst cases, prediction ranges | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, raw pay and location columns (analysis only) | `final_model_predictions_val.csv`, `figures/` |
| `Error_Analysis/` | **10. `ablations.ipynb`**, drop one, add one and grouped ablations, leakage check, data checks, learning curve | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `cleaned_data.csv` | `ablation_log.csv`, `figures/` |
| `Modeling/` | **11. `experimentation.ipynb`**, models beyond the final one + rerun of the one experiment | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `Error_Analysis/final_model_predictions_val.csv` | `embeddings/`, `experiment_log_experimentation.csv` |
| `Modeling/` | **12. `final_test_evaluation.ipynb`**, the final Elastic Net refitted on train + validation, test set scored **once** | `train.csv`, `val.csv`, `test.csv`, `tfidf/text_clean_*.csv.gz` | `final_test_predictions.csv`, `final_test_results.csv` |

## Data

LinkedIn Job Postings 2023 to 2024 from Kaggle (`arshkon/linkedin-job-postings`). `Raw_Data/` holds the files in use.
These are `postings.csv`, `company_industries.csv`, `job_skills.csv`, `skills.csv`, plus `industries.csv`,
`job_industries.csv` and `salaries.csv` (checked, not used). If `Raw_Data/` is empty, download the dataset and copy
those files in.

## Setup

Python 3.14. The exact library versions are in `requirements.txt`.

```bash
uv venv --python 3.14 .venv
uv pip install -r requirements.txt
# or python -m venv .venv, then .venv/Scripts/pip install -r requirements.txt   (macOS and Linux use .venv/bin/pip)
```

**Step 7 (neural network) also needs PyTorch.** Use the CUDA build for an NVIDIA GPU, or the CPU build otherwise.

```bash
# NVIDIA GPU (an RTX 4050 Laptop GPU was used, driver with CUDA 13)
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
# no NVIDIA GPU (it runs, but step 7 takes much longer)
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

The notebook prints the device it trains on. If `uv` cannot download the large PyTorch file, download the `.whl` from
the same address in a browser (or with `curl`) and run `uv pip install <path to the .whl>`.

## How to run

**All steps at once.** `main.py` runs the 12 notebooks in order and saves each one with its new outputs. Run it from
this folder with the `.venv` Python.

```bash
.venv/Scripts/python main.py          # steps 1 to 12   (macOS and Linux use .venv/bin/python)
.venv/Scripts/python main.py 6        # steps 6 to 12
.venv/Scripts/python main.py 6 6      # step 6 only
```

**One notebook at a time.** Open the notebooks in Jupyter (`jupyter lab`) or VS Code with the `.venv` kernel and run
each one top to bottom, **in the order 1 → 12**, since each step reads files written by the one before. Each notebook
runs from its own folder.

Approximate times (laptop with an RTX 4050 GPU). Step 1 1 min, step 2 10 s, step 3 10 s, step 4 about 6 min, step 5
1 min, step 6 about 15 to 40 min (slower when other programs use the CPU), step 7 about 35 min on a GPU, step 8 about
15 min, step 9 about 10 min, step 10 about 2 min, step 11 about 1 min, step 12 about 2 min. All 12 steps take about 1.5
to 2 hours. Step 11 reads the saved sentence embeddings in `Modeling/embeddings/`. Without them it computes them
first, which takes about 3 more minutes on a GPU.

## Method (steps 4 and 5)

1. **Same rows as the baseline.** The title and description are looked up by `job_id` for the step 2 split.
2. **Pay removal (regex).** Every description sentence that states pay is dropped ($ amounts, numbers like 85,000 or
   85k, words such as salary, wage, per hour). Titles are cut at the first pay amount. Before this step, 71.8% of
   training descriptions had a $ amount. Afterwards, 0%.
3. **Tokenizing.** Lower case. A word starts with a letter, so numbers are dropped. Stop words are removed. Titles
   also use word pairs.
4. **TF IDF, implemented from scratch (NumPy + `scipy.sparse`).**
   - tf = 1 + ln(count)
   - idf = ln((1 + n)/(1 + df)) + 1
   - Each row is scaled to length 1.
   - The vocabulary and idf are fitted on **train only**.
   - Title 3,547 terms. Description 16,414 words.
   - `TfidfVectorizer` is used only to check the numbers, which match to 1e-16.
   - No pretrained models are used in these steps.
5. **Models.** Ridge on log(salary). Alpha is chosen on validation, and the lowest validation MAE wins. This is the
   same procedure as the baseline.

## Results (validation set, 5,494 postings)

| Run | Features | alpha | Val MAE | R² |
|---|---|---|---|---|
| T0 | structured only (midsem baseline) | 1 | $30,159 | 0.355 |
| T1 | + title TF IDF | 1 | $23,960 | 0.555 |
| **T2** | **+ title + description TF IDF** | **3** | **$21,504** | **0.619** |

- **Ablation**, the rise in MAE when a block is dropped from T2. Description +$2,483, title +$1,462, structured +$537.
- **Leakage check.** Keeping the pay sentences would lower the MAE by only $190.

## Skill flags and skill premiums (step 4, sections 10 to 14)

- **Skill flags.** 96 skills chosen without looking at salary. The 84 that appear in at least 100 training postings
  become 0/1 flags via `CountVectorizer(vocabulary=…, binary=True)`.
- **Pipeline.** `ColumnTransformer` → `Ridge` inside `TransformedTargetRegressor(log/exp)`, with alpha chosen on the
  validation set by `GridSearchCV` + `PredefinedSplit`.
- **Premium = e^w − 1.** The % difference in predicted salary when a posting mentions the skill, other features held
  fixed. Saved to `Feature_Engineering/skills/skill_premiums.csv`.

| Run | Features | Val MAE | Change |
|---|---|---|---|
| S0 | structured (baseline) | $30,159 | none |
| S1 | + seniority + skill flags | $27,676 | −8.2% against S0 |
| S3 | structured + title TF IDF + skill flags | $23,716 | −1.0% against title TF IDF alone |
| S5 | structured + title + description TF IDF + skill flags | $21,588 | +0.4% against T2 (no gain) |

- **Highest premiums.** C++ +18%, CDL +18%, financial modeling +15%, machine learning +14%, Python +10%.
- **Lowest premiums.** CNA −21%, data entry −17%, forklift −15%, customer service −14%.

## Tree models (step 6)

Each stage records the expectation, the result, and the reason for the next stage (validation MAE).

| Stage | Model | Val MAE | Outcome |
|---|---|---|---|
| 0 | Ridge on the same 281 columns, Ridge on all text (T2) | $27,676, $21,504 | yardsticks |
| 1 | one unpruned tree | $35,843 | memorises (train $1,885) |
| 2 | one pruned tree | $29,341 | cannot represent many additive effects |
| 3 | bagging (200 trees) | $28,179 | trees too alike (ρ = 0.65) |
| 4 | random forest | $27,108 | ρ = 0.56, beats Ridge on the same columns by 2% |
| 5 | gradient boosting | $26,058 | best tree model, −5.8% against Ridge on the same columns (bootstrap shows it is real) |
| 6 | boosting + top 2,300 words | $22,346 | ties Ridge on the same columns ($22,404). Trees cannot use all 20,000 words |
| 7 | bootstrap check | | the gain of boosting over Ridge on the same columns is real (95% interval $1,211 to $2,067) |

The problem is only mildly nonlinear. Most of the error came from missing information, which the text supplied.

## Neural network and choice of penalty (steps 7 and 8)

| Model (T2 features) | Val MAE | Note |
|---|---|---|
| Ridge, α = 3 | $21,504 | all 20,146 coefficients |
| Network, 2 hidden layers (512, 64) + dropout | $21,155 | mean over 5 seeds $21,180, −$349 against Ridge (95% interval $32 to $659) |
| Lasso | $21,965 | 2,400 coefficients, clearly worse than Ridge |
| Elastic Net (l1_ratio 0.05) | $21,509 | 11,643 coefficients, ties Ridge (−$5, interval −$73 to +$67) |

- **The problem is essentially linear.** The most flexible model gains only about 1.5%.
- **L2 is the right penalty.** The signal is spread over thousands of weak words, so selecting a few (L1) loses
  information.
- **Elastic Net is the final model.** It ties Ridge with 58% of the coefficients.

## Reproducibility

- The split is fixed (seed 42, by company). The split files are saved, so every model uses the same rows.
- Ridge, TF IDF and the regex rules are deterministic.
- Steps 1 to 3 were rerun in a fresh environment from `requirements.txt`. `cleaned_data.csv`, `train.csv`, `val.csv`,
  `test.csv` and `experiment_log.csv` came out byte for byte identical to the midsem submission.
- Every run is logged in the `experiment_log*.csv` files in `Modeling/`.
- Leave `.venv/` out when zipping the folder. It can be rebuilt from `requirements.txt`.

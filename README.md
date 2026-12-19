# SkillSense

### Salary prediction and skill valuation from LinkedIn job postings

SkillSense uses machine learning to predict the yearly salary of a US job posting and identify the skills associated with higher pay. Models are trained on `log(salary)`, while predictions and evaluation results are reported in dollars.

Originally developed as part of the **AI201 Introduction to Machine Learning** course at **IIIT Delhi** (Monsoon 2026).

**Contributors:** Saif Nasim, Yash Kumar, Samarjeet Singh, and Vaibhav Garg.

## Project overview

The repository contains the complete workflow, from raw-data cleaning and exploratory analysis to model training, evaluation, and error analysis.

- **Steps 1–3: Data preparation and baseline modelling.** The original workflow has been organised into `sklearn` pipelines. These stages reproduce the original baseline outputs byte for byte.
- **Steps 4–8: Text features and model experiments.** These stages add pay-text removal, TF-IDF implemented from scratch, skill premiums, tree-based models, a neural network, and a comparison of regularisation penalties.
- **Final model: Elastic Net.** The selected model achieves a validation MAE of **$21,509** (step 8).
- **`Error_Analysis/`:** Analysis of where and why the final model makes errors, along with ablation studies.
- **`Modeling/experimentation.ipynb`:** Experiments beyond the final model, including the additional-information experiment.

## Results and key findings

### Validation results

| Model | Validation MAE | Median % error | Predicted within 20% |
|---|---:|---:|---:|
| Median salary baseline | $42,389 | 41.0% | 23.9% |
| Structured-feature baseline (Ridge) | $30,159 | 26.1% | 40.1% |
| **Final Elastic Net (structured features + title + description TF-IDF)** | **$21,509** | **17.6%** | **55.4%** |
| Experiment: Ridge with years and education, averaged with kNN on sentence embeddings | $21,404 | 16.6% | 57.6% |

### Final test evaluation

The final model was refitted on the combined training and validation sets, then evaluated once on **5,376 postings from unseen companies**.

| Model | Test MAE (95% interval) | Median % error | Predicted within 20% |
|---|---:|---:|---:|
| Structured-feature baseline (Ridge) | $29,575 ($27,640 to $31,610) | 24.8% | 41.2% |
| **Final Elastic Net** | **$21,658 ($19,919 to $23,738)** | **16.9%** | **57.7%** |

- **Validation and test performance are consistent:** test MAE is $21,658, compared with validation MAE of $21,509.
- **The 80% prediction range contains 80.9% of test salaries.**
- **The relationship is essentially linear:** tree-based models and a neural network perform within about 1.6% of Elastic Net.
- **Additional information does not produce a clear improvement:** the experiment combining years of experience, education, and sentence embeddings is only 0.5% better, within the uncertainty of a single validation split.
- **The remaining error is largely driven by data limitations:**
  - The highest-paid 10% of postings account for about 29% of the total error, and many of the largest errors appear to involve incorrectly entered salaries.
  - Employer-posted salary ranges are approximately ±14% wide.
  - The learning curve is still decreasing, suggesting that more training data could improve performance.

## Data preparation and baseline pipeline (steps 1–3)

The first three stages are implemented as `sklearn` pipelines.

| Step | Pipeline implementation |
|---|---|
| **1. Cleaning** | `cleaning = Pipeline([...])`. `FunctionTransformer` steps apply the fixed rules for state extraction, column removal, industry mapping, job-function mapping, currency conversion, duplicate removal, and missing-row handling. `SimpleImputer` is used inside a `ColumnTransformer` for missing-value handling (`remote` → `0`; missing categories → `"Unknown"`). The cleaning workflow runs with one call: `cleaning.fit_transform(raw)`. |
| **2. Preparation and encoding** | A `preparation` pipeline applies the $15k–$1M salary rule and keeps postings with a known company. `GroupShuffleSplit` then creates the company-based split. The `build_encoder()` pipeline uses a `ColumnTransformer` with `OneHotEncoder` or multi-hot `CountVectorizer`, followed by integer output conversion. It is fitted on the training set only. |
| **3. Models** | Each model is wrapped in `TransformedTargetRegressor(log/exp)`. Alpha is selected on the validation set using `GridSearchCV` and `PredefinedSplit`. For ablation studies, a `ColumnTransformer` removes the relevant feature group before the model. |

The exploratory data analysis in step 1 (plots and tables) is analytical work rather than part of the pipeline, so it remains as regular notebook code.

## Repository structure

The table below describes the role of each directory and notebook, including the main inputs and outputs.

| Directory | Notebook / stage | Reads | Writes |
|---|---|---|---|
| `Raw_Data/` | No notebook; source data | Kaggle CSV files (see [Data](#data)) | None |
| `Data_Processing/` | **1. `preProcess.ipynb`** — cleaning and exploratory data analysis | `Raw_Data/` | `cleaned_data.csv`, `figures/` |
| `Feature_Engineering/` | **2. `feature_engineering.ipynb`** — 70/15/15 company split and encoding | `cleaned_data.csv` | `train.csv`, `val.csv`, `test.csv` |
| `Modeling/` | **3. `baselines_and_ablation.ipynb`** — OLS, Ridge, and Lasso baseline models and ablation | `train.csv`, `val.csv` | `experiment_log.csv`, `figures/` |
| `Feature_Engineering/` | **4. `tfidf_features.ipynb`** — regex-based pay-text removal, TF-IDF from scratch, skill flags, and skill premiums using an `sklearn` pipeline | `cleaned_data.csv`, `train/val/test.csv` | `tfidf/`, `skills/`, `figures/skill_premiums.png` |
| `Modeling/` | **5. `tfidf_models.ipynb`** — Ridge with TF-IDF, ablation, and leakage checks | `train.csv`, `val.csv`, `tfidf/` | `experiment_log_tfidf.csv`, `figures/tfidf_*.png` |
| `Modeling/` | **6. `tree_models.ipynb`** — decision tree, pruned tree, bagging, random forest, and boosting, tested incrementally | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `skills/` | `experiment_log_trees.csv`, `figures/trees_*.png` |
| `Modeling/` | **7. `ann_models.ipynb`** — neural network using PyTorch on the GPU via skorch, tested incrementally | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz` | `experiment_log_ann.csv`, `figures/ann_*.png` |
| `Modeling/` | **8. `elastic_net.ipynb`** — Ridge, Lasso, and Elastic Net on the T2 features; selects the final Elastic Net model | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `skills/` | `experiment_log_elastic_net.csv`, `figures/penalty_size_vs_error.png` |
| `Error_Analysis/` | **9. `error_analysis.ipynb`** — final-model errors by salary level and subgroup, label noise, worst cases, and prediction ranges | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, raw pay and location columns (analysis only) | `final_model_predictions_val.csv`, `figures/` |
| `Error_Analysis/` | **10. `ablations.ipynb`** — feature removal/addition and grouped ablations, leakage checks, data checks, and learning curve | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `cleaned_data.csv` | `ablation_log.csv`, `figures/` |
| `Modeling/` | **11. `experimentation.ipynb`** — additional model experiments and rerun of the information-based experiment | `train.csv`, `val.csv`, `tfidf/text_clean_*.csv.gz`, `Error_Analysis/final_model_predictions_val.csv` | `embeddings/`, `experiment_log_experimentation.csv` |
| `Modeling/` | **12. `final_test_evaluation.ipynb`** — refits the final Elastic Net on training + validation data and scores the test set once | `train.csv`, `val.csv`, `test.csv`, `tfidf/text_clean_*.csv.gz` | `final_test_predictions.csv`, `final_test_results.csv` |

## Data

The project uses the **LinkedIn Job Postings 2023–2024** dataset from Kaggle: [`arshkon/linkedin-job-postings`](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings).

Place the source files in `Raw_Data/`. The files used by the workflow are `postings.csv`, `company_industries.csv`, `job_skills.csv`, and `skills.csv`. The repository also checks `industries.csv`, `job_industries.csv`, and `salaries.csv`; these are not used in the modelling workflow. If `Raw_Data/` is empty, download the dataset and copy the required files into that directory.

## Environment setup

The project uses **Python 3.14**. Exact library versions are listed in `requirements.txt`.

### Create the environment and install dependencies

Using `uv`:

```bash
uv venv --python 3.14 .venv
uv pip install -r requirements.txt
```

Alternatively, create a virtual environment with Python's built-in `venv` module and install the requirements:

```bash
python -m venv .venv

# Windows
.venv\Scripts\python -m pip install -r requirements.txt

# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
```

### Install PyTorch for the neural-network stage

**Step 7 (neural network) also requires PyTorch.** Install the CUDA build for an NVIDIA GPU, or the CPU build otherwise.

```bash
# NVIDIA GPU (an RTX 4050 Laptop GPU was used, with a driver supporting CUDA 13)
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

# CPU only (the neural-network stage runs, but takes much longer)
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

The notebook prints the device used for training. If `uv` cannot download the large PyTorch package, download the `.whl` file from the same index in a browser or with `curl`, then install it with `uv pip install <path to the .whl>`.

## Running the project

### Run all stages or a selected range

`main.py` runs the 12 notebooks in order and saves each notebook with its updated outputs. Run it from the repository root using the Python interpreter in `.venv`.

**Windows:**

```bash
.venv\Scripts\python main.py          # steps 1 to 12
.venv\Scripts\python main.py 6        # steps 6 to 12
.venv\Scripts\python main.py 6 6      # step 6 only
```

**macOS / Linux:**

```bash
.venv/bin/python main.py          # steps 1 to 12
.venv/bin/python main.py 6        # steps 6 to 12
.venv/bin/python main.py 6 6      # step 6 only
```

### Run notebooks individually

Open the notebooks in Jupyter (`jupyter lab`) or VS Code using the `.venv` kernel. Run each notebook from top to bottom, **in order from 1 to 12**, because each stage reads files generated by earlier stages. Each notebook should be run from its own directory.

### Approximate runtime

The following runtimes were measured on a laptop with an RTX 4050 GPU:

| Stage | Approximate runtime |
|---|---:|
| Step 1 | 1 min |
| Step 2 | 10 sec |
| Step 3 | 10 sec |
| Step 4 | About 6 min |
| Step 5 | 1 min |
| Step 6 | About 15–40 min (slower when other programs use the CPU) |
| Step 7 | About 35 min on a GPU |
| Step 8 | About 15 min |
| Step 9 | About 10 min |
| Step 10 | About 2 min |
| Step 11 | About 1 min |
| Step 12 | About 2 min |

All 12 stages take approximately **1.5 to 2 hours**. Step 11 reads the saved sentence embeddings in `Modeling/embeddings/`. If they are not present, it computes them first, which takes about 3 additional minutes on a GPU.

## Text feature engineering and TF-IDF (steps 4 and 5)

1. **Use the same rows as the baseline.** Titles and descriptions are looked up by `job_id` for the split created in step 2.
2. **Remove pay information using regex.** Every description sentence containing pay information is removed, including dollar amounts, salary-like numbers such as `85,000` or `85k`, and phrases such as `salary`, `wage`, or `per hour`. Titles are cut at the first pay amount. Before this step, 71.8% of training descriptions contained a dollar amount; afterwards, 0% do.
3. **Tokenize the text.** Text is lowercased. Tokens must start with a letter, which drops numbers. Stop words are removed, and title processing also includes word pairs.
4. **Calculate TF-IDF from scratch using NumPy and `scipy.sparse`.**
   - Term frequency: `tf = 1 + ln(count)`.
   - Inverse document frequency: `idf = ln((1 + n)/(1 + df)) + 1`.
   - Each row is scaled to unit length.
   - The vocabulary and IDF weights are fitted on the **training set only**.
   - The title vocabulary contains 3,547 terms; the description vocabulary contains 16,414 words.
   - `TfidfVectorizer` is used only to verify the implementation; the values match to `1e-16`.
   - No pretrained models are used in these stages.
5. **Train the models.** Ridge regression is fitted on `log(salary)`. Alpha is selected using validation MAE, and the setting with the lowest validation MAE is chosen. This follows the same selection procedure as the baseline.

## Text-feature model results

Validation results on **5,494 postings**:

| Run | Features | Alpha | Validation MAE | R² |
|---|---|---:|---:|---:|
| T0 | Structured features only (initial baseline) | 1 | $30,159 | 0.355 |
| T1 | Structured features + title TF-IDF | 1 | $23,960 | 0.555 |
| **T2** | **Structured features + title + description TF-IDF** | **3** | **$21,504** | **0.619** |

- **Ablation:** Removing a feature block from T2 increases MAE by $2,483 for the description, $1,462 for the title, and $537 for the structured features.
- **Leakage check:** Keeping the pay sentences would lower MAE by only $190.

## Skill flags and skill premiums (step 4, sections 10–14)

- **Skill flags:** 96 skills were selected without looking at salary. The 84 skills appearing in at least 100 training postings become binary (0/1) flags using `CountVectorizer(vocabulary=…, binary=True)`.
- **Pipeline:** `ColumnTransformer` → `Ridge` inside `TransformedTargetRegressor(log/exp)`, with alpha selected on the validation set using `GridSearchCV` and `PredefinedSplit`.
- **Premium calculation:** `e^w − 1` estimates the percentage difference in predicted salary associated with a posting mentioning a skill, with other features held fixed. Results are saved to `Feature_Engineering/skills/skill_premiums.csv`.

| Run | Features | Validation MAE | Change |
|---|---|---:|---:|
| S0 | Structured features (baseline) | $30,159 | None |
| S1 | Structured features + seniority + skill flags | $27,676 | −8.2% against S0 |
| S3 | Structured features + title TF-IDF + skill flags | $23,716 | −1.0% against title TF-IDF alone |
| S5 | Structured features + title + description TF-IDF + skill flags | $21,588 | +0.4% against T2 (no gain) |

- **Highest premiums:** C++ +18%, CDL +18%, financial modeling +15%, machine learning +14%, and Python +10%.
- **Lowest premiums:** CNA −21%, data entry −17%, forklift −15%, and customer service −14%.

## Tree-based models (step 6)

Each stage records the expectation, the result, and the reason for moving to the next stage. Results are reported as validation MAE.

| Stage | Model | Validation MAE | Outcome |
|---|---|---:|---|
| 0 | Ridge on the same 281 columns; Ridge on all text features (T2) | $27,676; $21,504 | Reference results |
| 1 | Unpruned decision tree | $35,843 | Memorises the training data (train MAE: $1,885) |
| 2 | Pruned decision tree | $29,341 | Cannot represent many additive effects |
| 3 | Bagging (200 trees) | $28,179 | Trees are highly similar (ρ = 0.65) |
| 4 | Random forest | $27,108 | ρ = 0.56; beats Ridge on the same columns by 2% |
| 5 | Gradient boosting | $26,058 | Best tree model; −5.8% against Ridge on the same columns (the bootstrap interval supports a real gain) |
| 6 | Boosting + top 2,300 words | $22,346 | Ties Ridge on the same columns ($22,404); trees cannot use all 20,000 words effectively |
| 7 | Bootstrap check | — | The gain of boosting over Ridge on the same columns is supported by a 95% interval of $1,211 to $2,067 |

The results suggest that the problem is only mildly nonlinear. Most of the improvement came from adding information in the text, rather than increasing model complexity.

## Neural network and regularisation comparison (steps 7 and 8)

| Model (T2 features) | Validation MAE | Notes |
|---|---:|---|
| Ridge, α = 3 | $21,504 | All 20,146 coefficients |
| Neural network, 2 hidden layers (512, 64) + dropout | $21,155 | Mean across 5 seeds: $21,180; $349 lower than Ridge (95% interval: $32 to $659) |
| Lasso | $21,965 | 2,400 coefficients; clearly worse than Ridge |
| Elastic Net (`l1_ratio = 0.05`) | $21,509 | 11,643 coefficients; ties Ridge (−$5, interval: −$73 to +$67) |

- **The problem is essentially linear:** even the most flexible model improves on Ridge by only about 1.5%.
- **L2 regularisation is a good fit for the text signal:** information is distributed across thousands of weak words, so selecting only a small subset with L1 regularisation loses useful information.
- **Elastic Net is the selected final model:** it performs on par with Ridge while retaining 58% of the coefficients.

## Reproducibility

- The split is fixed using seed 42 and grouped by company. Split files are saved so every model uses the same rows.
- Ridge, TF-IDF, and the regex rules are deterministic.
- Steps 1–3 were rerun in a fresh environment using `requirements.txt`. The resulting `cleaned_data.csv`, `train.csv`, `val.csv`, `test.csv`, and `experiment_log.csv` files were byte-for-byte identical to the original baseline outputs.
- Every run is recorded in the `experiment_log*.csv` files in `Modeling/`.
- Do not include `.venv/` when packaging or sharing the repository. The environment can be recreated using the setup instructions above and `requirements.txt`.

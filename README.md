# Dry Bean Coursework

This project contains a reproducible raw-data audit, complete-row
deduplication, a fixed group-aware train/test split, and training-only
exploratory analysis. The final held-out test evaluation is complete.

Verified environment:

- Python 3.14.9
- Windows project executable: `.\.venv\Scripts\python.exe`

## Dataset

- Source: <https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset>
- Dataset DOI: <https://doi.org/10.24432/C50S4B>
- License: CC BY 4.0

Source work:

Koklu, M. and Ozkan, I.A. (2020). Multiclass classification of dry beans using
computer vision and machine learning techniques. *Computers and Electronics in
Agriculture*, 174, 105507.
<https://doi.org/10.1016/j.compag.2020.105507>

## Setup

Run these commands from the repository root. If `.venv` already exists, skip
the first command.

```powershell
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

## Raw-data audit

```powershell
& .\.venv\Scripts\python.exe .\scripts\audit_data.py ".\Dry Bean\dry+bean+dataset\DryBeanDataset\Dry_Bean_Dataset.xlsx"
```

This audit always reads the raw workbook and does not modify it.

## Deduplicate the raw data

```powershell
& .\.venv\Scripts\python.exe .\scripts\clean_data.py ".\Dry Bean\dry+bean+dataset\DryBeanDataset\Dry_Bean_Dataset.xlsx"
```

The script compares all 16 predictors and `Class` together. It keeps the first
row in each complete duplicate group. It validates all expected duplicate and
class-count values before writing output.

Canonical processed data:

- `data/processed/dry_bean_clean.csv`
- `data/processed/dry_bean_clean_metadata.json`

The processed CSV has 13,543 rows and 17 original data columns. Its
`source_row_position` index preserves the original zero-based raw row position.

## Fixed train/test split

```powershell
& .\.venv\Scripts\python.exe .\scripts\prepare_split.py ".\Dry Bean\dry+bean+dataset\DryBeanDataset\Dry_Bean_Dataset.xlsx"
```

The split uses only the processed data. It checks the processed CSV hash and
the raw workbook hash recorded in the cleaning metadata.

It groups rows using exact matches across all 16 predictors and uses the first
yielded `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
partition. Assignments are written to `results/split_assignments.csv`.

No partition is selected using model performance.

## Execute the EDA notebook

```powershell
& .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 .\notebooks\01_eda.ipynb
```

The notebook validates cleaning and provenance, then performs detailed
exploratory analysis on the cleaned training partition only. It does not fit
preprocessing, tune parameters, or train models. Selected figures and tables
are overwritten under `results/`.

## Training-only model comparison and scaling analysis

Refresh the corrected summaries and run the scaling comparison:

```powershell
& .\.venv\Scripts\python.exe .\scripts\train_models.py
```

This command reuses the saved baseline and tuned fold scores. It does not
rerun GridSearchCV or Random Forest. It computes Logistic Regression and
RBF-SVM once with `StandardScaler` and once without scaling, using identical
baseline classifier parameters and the same five CV folds.

For a complete retraining run that recreates all baseline, search, tuned, and
selected-pipeline outputs:

```powershell
& .\.venv\Scripts\python.exe .\scripts\train_models.py --full-run
```

Run the executed modeling notebook after the script:

```powershell
& .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 .\notebooks\02_modeling.ipynb
```

This stage uses only the 10,834 training rows. It compares Logistic Regression,
RBF-SVM, Random Forest, and a most-frequent Dummy reference. The two leading
non-Dummy models are tuned with `GridSearchCV` on one shared five-fold
`StratifiedKFold` definition.

All 16 original predictors are retained. Logistic Regression and RBF-SVM use a
Pipeline with `StandardScaler`; Random Forest uses the original feature scales.
Macro F1 is the selection metric. Fold standard deviations use `ddof=0` and
describe variation across the five folds; they are not confidence intervals.

Timing tables distinguish:

- mean and population standard deviation of fold-fit times;
- mean and population standard deviation of fold-score times;
- total fit time across five folds;
- total score time across five folds;
- total CV time, calculated as total fit time plus total score time.

These totals are not GridSearch or complete-script wall-clock times.

Model tables, complete search results, the CV figure, feature list, settings,
environment versions, and selected-model metadata are written under `results/`.
The controlled scaling outputs are:

- `results/modeling_scaling_fold_scores.csv`
- `results/modeling_scaling_summary.csv`
- `results/modeling_scaling_warnings.csv`
- `results/modeling_scaling_comparison.png`

The selected pipeline fitted on all training rows is saved to:

```text
results/models/selected_pipeline.joblib
```

The default refresh/scaling command does not modify this pipeline. The
comparison does not replace the tuned SVM selection process.

The preliminary presentation additionally mentions Decision Tree. The current
modeling scope explicitly limits the comparison to the three requested
classifiers plus Dummy, so Decision Tree and KNN are not trained.

The 2,709-row test partition was reserved during this training stage. The
subsequent final test evaluation is complete and reported below.

## Final held-out test evaluation

Run the frozen selected pipeline again on the held-out test rows:

```powershell
& .\.venv\Scripts\python.exe .\scripts\evaluate_test.py
```

Run and update the executed test-evaluation notebook:

```powershell
& .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 .\notebooks\03_test_evaluation.ipynb
```

The evaluation checks the expected pipeline SHA-256, cleaned-data and split
hashes, row-position coverage, feature order, class order, and finite test
inputs. It loads the serialized `StandardScaler → SVC` Pipeline and calls only
`predict`; it does not fit, tune, or modify the model.

Test outputs are written under `results/`, including predictions, overall and
class metrics, confusion matrices, confusion pairs, the CV/test comparison, and
`test_evaluation_metadata.json`.

The separate test metadata is the permanent evaluation-status record. Reopening
and executing `02_modeling.ipynb` preserves `test_evaluated=True` when this
metadata and the current model hash agree.

The test results are final evaluation evidence. They must not be used to select
another model, feature set, hyperparameter, or preprocessing method on the same
test partition.

## Fixed-configuration final comparison

Validate and load the committed comparison of six pre-specified configurations:

```powershell
& .\.venv\Scripts\python.exe .\scripts\compare_test_models.py
```

Execute the comparison notebook:

```powershell
& .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 .\notebooks\04_final_model_comparison.ipynb
```

The comparison includes:

- Dummy baseline;
- scaled Logistic Regression baseline and tuned Logistic Regression;
- scaled RBF-SVM baseline and the frozen tuned selected RBF-SVM;
- unscaled Random Forest baseline.

By default, the script validates the committed comparison outputs without
fitting models. To regenerate the descriptive comparison, fit any missing
baseline or tuned configuration only on the 10,834 training rows with:

```powershell
& .\.venv\Scripts\python.exe .\scripts\compare_test_models.py --fit-missing
```

The selected SVM is loaded from
`results/models/selected_pipeline.joblib`, and its existing test predictions are
reused without fitting. Large A-E model artifacts are deliberately not stored
in the repository.

No GridSearchCV or other tuning is run. Confusion matrices, class metrics,
predictions, timing fields, CV/test comparisons, and tuning deltas are written
under `results/final_comparison/`.

The tuned RBF-SVM was selected using training-only CV, but its test result had
already been exposed before this additional comparison. The other
configurations were fixed in advance and were not changed after seeing their
test scores. The comparison is descriptive rather than a new model-selection
decision. Random Forest was not tuned, so this table does not compare every
algorithm's best attainable performance.

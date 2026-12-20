# Machine Learning for Engineering Applications

Cleaned and documented Jupyter notebooks. Each notebook implements one supervised learning method, with the mathematics stated alongside the code and the results interpreted at the end.

**Author:** Samuel Asiedu

The same model notebooks run on any dataset. Only the data preparation changes.

### Workflow
1. Put the raw file in `data/raw/`.
2. Copy `data_preparation/_template.ipynb`, edit Blocks 3-4 (clean, task, target, features), run it.
   It saves `data/prepared/<name>.csv` + `<name>.json` and makes it the current dataset.
3. Run the notebooks in `regression/`, `classification/` or `clustering/`, then `00_compare_models.ipynb`.
   To use a dataset other than the last prepared one, set `DATASET = "<name>"` in Block 1.

### Every supervised notebook
Block 1 load and split 70/15/15 (stratified for classes; by group if `group` is set) ·
2 candidates · 3 tune on validation · 4 refit on train+val, test once, vs baseline ·
5 5-fold CV · 6 model-specific look · 7 test plot · 8 save.
Scaling is inside each model's pipeline, so it is fitted on training rows only.

| regression | classification | clustering |
|---|---|---|
| 01 baseline | 01 baseline | 01 k-means |
| 02 linear regression, gradient descent | 02 logistic regression, gradient descent (one-vs-all) | 02 DBSCAN |
| 03 linear regression (least squares, polynomial) | 03 softmax regression, gradient descent | |
| 04 KNN | 04 logistic regression (sklearn) | |
| 05 regression tree | 05 KNN | |
| 06 random forest | 06 decision tree | |
| 07 neural network | 07 random forest | |
| | 08 neural network | |

Metric used to choose candidates: RMSE (regression), accuracy (classification).

### Files
- `mltools.py`: shared code (save/load dataset, split, tune, test, CV, plots, save; gradient descent models from the course)
- `data/raw/`: sample course data (houses, weather, flood_sites)
- `data_preparation/`: template + one notebook per sample dataset
- `results/<dataset>/`: `summary.csv` (one row per model), test predictions, figures

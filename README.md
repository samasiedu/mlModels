# Machine Learning for Engineering Applications

Cleaned and documented Jupyter notebooks from the CEE 902 in-class exercises. Each notebook implements one supervised learning method, with the mathematics stated alongside the code and the results interpreted at the end.

**Author:** Samuel Asiedu

This repository has two parts:

- **In-class exercise notebooks** (repository root): one method per notebook, written from scratch.
- **Reusable model workflow** (`regression/`, `classification/`, `clustering/`): the same model notebooks run on any prepared dataset.

# Part 1: In-class exercise notebooks

### Notebooks

| Notebook | Method | Problem | Implementation |
|---|---|---|---|
| [01_multivariate_linear_regression.ipynb](01_multivariate_linear_regression.ipynb) | Multivariate linear regression | House price from size, floors, and age | NumPy, batch gradient descent |
| [02_logistic_regression_flood.ipynb](02_logistic_regression_flood.ipynb) | Logistic regression | Flood occurrence from daily precipitation | NumPy, batch gradient descent |
| [03_softmax_weather_classification.ipynb](03_softmax_weather_classification.ipynb) | Softmax (multinomial logistic) regression | Sunny, Rain, or Snow from temperature and humidity | NumPy, batch gradient descent |
| [04_knn_flood_prediction.ipynb](04_knn_flood_prediction.ipynb) | K-nearest neighbors | Flood occurrence from distance to water and relative elevation | scikit-learn, train/validation/test workflow |

### Data

All datasets are synthetic or illustrative and are intended for learning only.

| Dataset | Used by | Location |
|---|---|---|
| 15 illustrative houses | Notebook 01 | Defined inside the notebook |
| 100 simulated precipitation days | Notebook 02 | Generated inside the notebook (seed 42) |
| 100 synthetic weather observations | Notebook 03 | `data/CEE902_weather_synthetic_100.csv` |
| 800 synthetic flood sites | Notebook 04 | `data/flood_sites.csv` (**not included, see below**) |

**Note on notebook 04.** A copy of `flood_sites.csv` is in `data/raw/`. Copy it to the `data/` folder before running the notebook. The outputs currently stored in notebook 04 come from the original run of the exercise on that file.

### Getting started

```bash
pip install -r requirements.txt
```

```bash
jupyter lab
```

Start Jupyter from the repository root so that the relative `data/` paths resolve.

### Conventions used in the notebooks

- Raw data are never overwritten. Scaled copies are created from stored training statistics, and the same statistics are reused for new observations.
- Each model is wrapped in small functions (`gradient_descent`, `get_cost`, `predict_...`) so that every step can be tested on its own.
- Reported accuracies in notebooks 01 to 03 are training-set results and are labeled as such. Only notebook 04 uses a held-out test set.

# Part 2: Reusable model workflow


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

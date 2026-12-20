# Shared tools for the model notebooks: save/load a prepared dataset, split, tune, test, score, plot, save.
# Workflow (same for every model): 70/15/15 split -> tune on validation -> refit on train+val -> test once.
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin, clone
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.model_selection import train_test_split, GroupShuffleSplit, KFold, StratifiedKFold, GroupKFold
from sklearn.metrics import (r2_score, mean_absolute_error, root_mean_squared_error, accuracy_score,
                             precision_score, recall_score, f1_score, ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parent
PREPARED = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
PREPARED.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
TASKS = ("regression", "classification", "clustering")


# ---------- Prepared datasets ----------
def saveDataset(df, name, features, target=None, task="regression", group=None, note=""):
    # end of every data preparation notebook: one clean table + a small spec file
    assert task in TASKS, f"task must be one of {TASKS}"
    assert target or task == "clustering", "regression and classification need a target"
    cols = list(features) + [c for c in [target, group] if c]
    d = df[cols].reset_index(drop=True)
    assert d[features].notna().all().all(), "missing values in features: clean them first"
    assert all(pd.api.types.is_numeric_dtype(d[c]) for c in features), "features must be numeric: encode them first"
    if target:
        assert d[target].notna().all(), "missing values in target"
    d.to_csv(PREPARED / f"{name}.csv", index=False)
    spec = {"name": name, "task": task, "target": target, "features": list(features), "group": group, "note": note}
    (PREPARED / f"{name}.json").write_text(json.dumps(spec, indent=2))
    (PREPARED / "current.txt").write_text(name)
    print(f"Saved data/prepared/{name}.csv ({len(d)} rows, {len(features)} features, task: {task}). "
          f"It is now the current dataset.")


class Data:
    def __init__(self, name=None, test=0.15, val=0.15, seed=42):
        name = name or (PREPARED / "current.txt").read_text().strip()
        spec = json.loads((PREPARED / f"{name}.json").read_text())
        self.name, self.task, self.target = spec["name"], spec["task"], spec["target"]
        self.features, self.group = spec["features"], spec.get("group")
        self.df = pd.read_csv(PREPARED / f"{name}.csv")
        self.X = self.df[self.features]
        self.y = self.df[self.target] if self.target else None
        self.groups = self.df[self.group] if self.group else None
        self.classes = sorted(self.y.unique()) if self.task == "classification" else None
        self.metric = {"regression": "RMSE", "classification": "accuracy"}.get(self.task)
        self.lowerIsBetter = self.task == "regression"
        self.out = RESULTS / name
        (self.out / "figures").mkdir(parents=True, exist_ok=True)
        self.split(test, val, seed)

    def split(self, test, val, seed):
        idx = self.df.index.to_numpy()
        strat = self.y if self.task == "classification" else None
        if self.groups is not None:        # whole groups go to one part only
            gss = lambda size: GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
            dev, tst = next(gss(test).split(idx, groups=self.groups))
            tr, va = next(gss(val / (1 - test)).split(dev, groups=self.groups.iloc[dev]))
            self.dev, self.test, self.train, self.val = idx[dev], idx[tst], idx[dev][tr], idx[dev][va]
        else:
            self.dev, self.test = train_test_split(idx, test_size=test, stratify=strat, random_state=seed)
            self.train, self.val = train_test_split(self.dev, test_size=round(val * len(idx)), random_state=seed,
                                                    stratify=None if strat is None else strat[self.dev])

    def part(self, name):
        rows = getattr(self, name)
        return self.X.loc[rows], (self.y.loc[rows] if self.y is not None else None)

    def check(self, task):
        assert self.task == task, f"dataset '{self.name}' is a {self.task} dataset, this notebook is for {task}"

    def scores(self, yTrue, yPred):
        if self.task == "regression":
            return {"R2": r2_score(yTrue, yPred), "MAE": mean_absolute_error(yTrue, yPred),
                    "RMSE": root_mean_squared_error(yTrue, yPred)}
        avg = "binary" if len(self.classes) == 2 else "macro"
        kw = dict(average=avg, zero_division=0, **({"pos_label": self.classes[-1]} if avg == "binary" else {}))
        return {"accuracy": accuracy_score(yTrue, yPred), "precision": precision_score(yTrue, yPred, **kw),
                "recall": recall_score(yTrue, yPred, **kw), "F1": f1_score(yTrue, yPred, **kw)}

    def __repr__(self):
        s = f"{self.name} ({self.task}): {len(self.df)} rows, {len(self.features)} features"
        s += f", target '{self.target}'" if self.target else ""
        s += f", classes {self.classes}" if self.classes else ""
        s += f", grouped by '{self.group}'" if self.group else ""
        return s + f"\nTraining {len(self.train)}, validation {len(self.val)}, test {len(self.test)}"


# ---------- Tune, test, cross-validate ----------
def tune(candidates, data):
    # fit each candidate on training rows, score on validation rows; best = best validation score
    rows = []
    for name, model in candidates.items():
        m = clone(model).fit(*data.part("train"))
        row = {"candidate": name}
        for part in ["train", "val"]:
            pred = m.predict(data.X.loc[getattr(data, part)])
            ok = data.task != "regression" or np.isfinite(pred).all()     # e.g. gradient descent diverged
            row[f"{part} {data.metric}"] = data.scores(data.y[getattr(data, part)], pred)[data.metric] if ok else np.nan
        if np.isnan(row[f"val {data.metric}"]):
            print(f"{name}: did not converge (no score)")
        rows.append(row)
    table = pd.DataFrame(rows).set_index("candidate")
    val = table[f"val {data.metric}"]
    return table, (val.idxmin() if data.lowerIsBetter else val.idxmax())


def finalTest(model, data, name="selected"):
    # refit on train+val (development rows), predict the test rows once, compare with a baseline
    fitted = clone(model).fit(*data.part("dev"))
    Xt, yt = data.part("test")
    pred = pd.Series(fitted.predict(Xt), index=data.test)
    base = DummyRegressor() if data.task == "regression" else DummyClassifier(strategy="most_frequent")
    base.fit(*data.part("dev"))
    table = pd.DataFrame({name: data.scores(yt, pred), "baseline": data.scores(yt, base.predict(Xt))}).T
    return fitted, pred, table


def crossValidate(model, data, folds=5, seed=42):
    # k-fold on the development rows: how much the score moves with the split
    Xd, yd = data.part("dev")
    if data.groups is not None:
        splits = GroupKFold(folds).split(Xd, yd, data.groups.loc[data.dev])
    elif data.task == "classification":
        splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xd, yd)
    else:
        splits = KFold(folds, shuffle=True, random_state=seed).split(Xd)
    out = [data.scores(yd.iloc[va], clone(model).fit(Xd.iloc[tr], yd.iloc[tr]).predict(Xd.iloc[va]))
           for tr, va in splits]
    return pd.DataFrame(out).agg(["mean", "std"])


# ---------- Plots and saving ----------
def plotTuning(table, data, xlabel="candidate", fileName=None):
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(table) + 3), 4))
    x = np.arange(len(table))
    ax.plot(x, table.iloc[:, 0], "o:", color="grey", label="Training")
    ax.plot(x, table.iloc[:, 1], "o-", color="C0", label="Validation")
    best = table.iloc[:, 1].idxmin() if data.lowerIsBetter else table.iloc[:, 1].idxmax()
    ax.axvline(list(table.index).index(best), color="C3", ls="--", lw=1, label=f"Selected: {best}")
    ax.set_xticks(x, table.index, rotation=60 if len(table) > 6 else 0, ha="right" if len(table) > 6 else "center")
    ax.set_xlabel(xlabel); ax.set_ylabel(data.metric); ax.legend(fontsize=8)
    plt.tight_layout()
    if fileName:
        plt.savefig(data.out / "figures" / f"{fileName}.png", dpi=200)
    plt.show()


def plotTest(data, pred, title, fileName=None):
    yt = data.y[data.test]
    if data.task == "regression":
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        lim = [min(yt.min(), pred.min()), max(yt.max(), pred.max())]
        ax[0].scatter(yt, pred, alpha=0.7); ax[0].plot(lim, lim, "k--", lw=1, label="1:1")
        ax[0].set_xlabel(f"Measured {data.target}"); ax[0].set_ylabel(f"Predicted {data.target}")
        ax[0].set_title(f"{title}: test predictions"); ax[0].legend()
        ax[1].scatter(pred, yt - pred, alpha=0.7); ax[1].axhline(0, color="k", lw=1)
        ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Measured - predicted"); ax[1].set_title("Residuals (test)")
    else:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay.from_predictions(yt, pred, labels=data.classes, cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(f"{title}: test confusion matrix"); ax.grid(False)
    plt.tight_layout()
    if fileName:
        plt.savefig(data.out / "figures" / f"{fileName}.png", dpi=200)
    plt.show()


def saveResults(data, modelName, best, testTable, cv=None, pred=None):
    row = {"model": modelName, "selected": best, **testTable.iloc[0].to_dict(),
           **({f"CV {data.metric} mean": cv.loc["mean", data.metric], f"CV {data.metric} std": cv.loc["std", data.metric]}
              if cv is not None else {})}
    path = data.out / "summary.csv"
    summary = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["model"])
    summary = pd.concat([summary[summary.model != modelName], pd.DataFrame([row])], ignore_index=True)
    summary.to_csv(path, index=False)
    if pred is not None:
        pd.DataFrame({"row": data.test, "measured": data.y[data.test].values, "predicted": pred.values}).to_csv(
            data.out / f"{modelName}_test_predictions.csv", index=False)
    print(f"Saved to results/{data.name}/ (summary.csv, {modelName}_test_predictions.csv)")


# ---------- Gradient descent models from the course (work like sklearn models) ----------
def addOnes(X):
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def softmax(Z):
    expZ = np.exp(Z - Z.max(axis=1, keepdims=True))
    return expZ / expZ.sum(axis=1, keepdims=True)


class GDLinearRegression(BaseEstimator, RegressorMixin):
    # cost J = half MSE; theta <- theta - alpha * X'(X theta - y) / m
    def __init__(self, learning_rate=0.1, iterations=10000):
        self.learning_rate, self.iterations = learning_rate, iterations

    def fit(self, X, y):
        X, y = addOnes(X), np.asarray(y, dtype=float)
        theta, self.cost_history_ = np.zeros(X.shape[1]), []
        for i in range(self.iterations):
            error = X @ theta - y
            if not np.isfinite(error).all():     # diverged: learning rate too large
                theta = np.full_like(theta, np.nan); break
            theta = theta - self.learning_rate * X.T @ error / len(y)
            if i % 100 == 0:
                self.cost_history_.append((error ** 2).mean() / 2)
        self.theta_ = theta
        return self

    def predict(self, X):
        return addOnes(X) @ self.theta_


class GDLogisticRegression(BaseEstimator, ClassifierMixin):
    # binary: one sigmoid model; more than 2 classes: one-vs-all, highest sigmoid output wins
    def __init__(self, learning_rate=0.1, iterations=5000):
        self.learning_rate, self.iterations = learning_rate, iterations

    def _gd(self, X, y):
        theta, costs = np.zeros(X.shape[1]), []
        for i in range(self.iterations):
            h = sigmoid(X @ theta)
            theta = theta - self.learning_rate * X.T @ (h - y) / len(y)
            if i % 100 == 0:
                costs.append(-(y * np.log(h + 1e-12) + (1 - y) * np.log(1 - h + 1e-12)).mean())
        return theta, costs

    def fit(self, X, y):
        X, y = addOnes(X), np.asarray(y)
        self.classes_ = np.unique(y)
        targets = self.classes_[1:] if len(self.classes_) == 2 else self.classes_
        fits = [self._gd(X, (y == c).astype(float)) for c in targets]
        self.theta_ = np.column_stack([t for t, _ in fits])
        self.cost_history_ = {c: costs for c, (_, costs) in zip(targets, fits)}
        return self

    def predict_proba(self, X):
        p = sigmoid(addOnes(X) @ self.theta_)
        return np.column_stack([1 - p[:, 0], p[:, 0]]) if len(self.classes_) == 2 else p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GDSoftmaxRegression(BaseEstimator, ClassifierMixin):
    # cost = cross-entropy; Theta <- Theta - alpha * X'(P - Y) / m, Y one-hot
    def __init__(self, learning_rate=0.1, iterations=5000):
        self.learning_rate, self.iterations = learning_rate, iterations

    def fit(self, X, y):
        X, y = addOnes(X), np.asarray(y)
        self.classes_ = np.unique(y)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)
        theta, self.cost_history_ = np.zeros((X.shape[1], len(self.classes_))), []
        for i in range(self.iterations):
            P = softmax(X @ theta)
            theta = theta - self.learning_rate * X.T @ (P - Y) / len(y)
            if i % 100 == 0:
                self.cost_history_.append(-(Y * np.log(P + 1e-12)).sum(axis=1).mean())
        self.theta_ = theta
        return self

    def predict_proba(self, X):
        return softmax(addOnes(X) @ self.theta_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

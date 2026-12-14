from pathlib import Path
from collections import Counter
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

def load_data(path=None):
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found at: {p}")
        candidates = [p]
    else:
        here = Path(__file__).resolve().parent
        roots = [Path.cwd(), here, here.parent]
        paths = [
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv",
        ]
        candidates = [
            r / rel
            for rel in paths
            for r in roots
            if (r / rel).is_file()
        ]

    if not candidates:
        raise FileNotFoundError("Could not find student-mat-mini.csv or student-mat.csv")

    csv_path = candidates[0]
    df = pd.read_csv(csv_path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(csv_path, sep=",")

    df.columns = [str(col).strip().strip('"') for col in df.columns]
    return df

def compute_correlations():
    df = load_data()
    return df.corr(numeric_only=True)

def summary_stats():
    df = load_data()
    return {
        "mean_G3": float(pd.to_numeric(df["G3"], errors="coerce").mean()),
        "median_absences": float(pd.to_numeric(df["absences"], errors="coerce").median()),
    }


def preprocess_data(df):
    if "G3" not in df.columns:
        raise KeyError("preprocess_data expects a 'G3' column to compute 'at_risk'.")

    data = df.copy()
    target = (data["G3"] < 10).astype(int)

    cols_to_drop = [c for c in ["G1", "G2", "G3", "at_risk"] if c in data.columns]
    X = data.drop(columns=cols_to_drop)

    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    for col in num_cols:
        X[col] = X[col].astype(float)
        med = X[col].median()
        X[col] = X[col].fillna(0.0 if pd.isna(med) else med)

    for col in cat_cols:
        mode_vals = X[col].mode(dropna=True)
        fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else "missing"
        X[col] = X[col].fillna(fill_val).astype(str)

    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=cat_cols, dtype=float)

    X = X.astype(float)

    mins = X.min()
    ranges = (X.max() - mins).replace(0, 1.0)
    X = ((X - mins) / ranges).clip(0.0, 1.0).fillna(0.0)

    X["at_risk"] = target.values
    return X


def train_gb_pipeline(X_train, y_train):
    if X_train is None:
        df = load_data()
        y_train = (df["G3"] < 10).astype(int)
        X_train = df

    X_train = pd.DataFrame(X_train)
    X_train = X_train.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

    is_num = [pd.api.types.is_numeric_dtype(X_train[c]) for c in X_train.columns]
    num_cols = [i for i, num in enumerate(is_num) if num]
    cat_cols = [i for i, num in enumerate(is_num) if not num]

    num_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    cat_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_steps, num_cols),
        ("cat", cat_steps, cat_cols),
    ], remainder="drop", sparse_threshold=0)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            subsample=0.8,
            min_samples_leaf=3,
            random_state=42,
        )),
    ])
    model.fit(X_train, y_train)
    return model


class DecisionTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None

    def gini(self, counts):
        total = counts.sum()
        if total == 0:
            return 0.0
        probs = counts / total
        return 1.0 - np.sum(probs * probs)

    def best_split(self, X_sub, y_sub, counts):
        n_samples, n_features = X_sub.shape
        parent_gini = self.gini(counts)
        best_gain, best_feat, best_thresh = 0.0, None, None

        if self._max_features == "sqrt":
            feat = max(1, int(np.sqrt(n_features)))
            feat_list = self._rng.choice(n_features, feat, replace=False)
        else:
            feat_list = range(n_features)

        for j in feat_list:
            col = X_sub[:, j]
            uniq = np.unique(col)
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            if len(thresholds) > 32:
                thresholds = np.unique(np.quantile(col, np.linspace(0, 1, 34)[1:-1]))

            for t in thresholds:
                left_mask = col <= t
                n_left = left_mask.sum()
                if n_left == 0 or n_left == n_samples:
                    continue

                left_counts = np.bincount(y_sub[left_mask], minlength=self._n_classes)
                right_counts = counts - left_counts
                child_gini = (
                    n_left * self.gini(left_counts)
                    + (n_samples - n_left) * self.gini(right_counts)
                ) / n_samples
                gain = parent_gini - child_gini

                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, int(j), float(t)

        return best_feat, best_thresh

    def build(self, X_sub, y_sub, depth):
        counts = np.bincount(y_sub, minlength=self._n_classes)
        leaf = {"leaf": True, "value": int(np.argmax(counts))}

        if (
            len(np.unique(y_sub)) == 1
            or len(y_sub) < 2
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return leaf

        feat, thresh = self.best_split(X_sub, y_sub, counts)
        if feat is None:
            return leaf

        left_mask = X_sub[:, feat] <= thresh
        return {
            "leaf": False,
            "feature": feat,
            "threshold": thresh,
            "left": self.build(X_sub[left_mask], y_sub[left_mask], depth + 1),
            "right": self.build(X_sub[~left_mask], y_sub[~left_mask], depth + 1),
        }

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        y = np.asarray(y).ravel()
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        self._n_classes = len(self.classes_)
        self._max_features = getattr(self, "_max_features", None)
        self._rng = getattr(self, "_rng", np.random.default_rng())

        self.tree = self.build(X, y_encoded, 0)
        return self

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        preds = []
        for row in X:
            node = self.tree
            while not node["leaf"]:
                if row[node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            preds.append(node["value"])

        return self.classes_[np.array(preds, dtype=int)]


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        y = np.asarray(y).ravel()
        n = len(X)

        if self.sample_size is None:
            boot_n = n
        elif isinstance(self.sample_size, float):
            boot_n = max(1, int(round(self.sample_size * n)))
        else:
            boot_n = int(self.sample_size)

        rng = np.random.default_rng(self.random_state)
        self.trees = []

        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=boot_n)
            tree = DecisionTree(max_depth=self.max_depth)
            tree._max_features = "sqrt"
            tree._rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)

        return self

    def predict(self, X):
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.array([
            Counter(all_preds[:, i]).most_common(1)[0][0]
            for i in range(all_preds.shape[1])
        ])
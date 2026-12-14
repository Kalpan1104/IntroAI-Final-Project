from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler

from student_project import RandomForest, load_data, train_gb_pipeline


CV_SEEDS = (42, 0, 1, 2, 3)


def mi_scorer(X, y):
    return mutual_info_classif(X, y, random_state=42)


def load_full_dataset():
    df = load_data("datasets/student-mat.csv")
    y = (df["G3"] < 10).astype(int).values
    X = df.drop(columns=["G1", "G2", "G3"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    for col in num_cols:
        X[col] = X[col].astype(float).fillna(X[col].median())
    for col in cat_cols:
        X[col] = X[col].fillna(X[col].mode()[0]).astype(str)

    X = pd.get_dummies(X, columns=cat_cols, dtype=float)
    return X, y


def scale_fold(X_tr, X_va):
    scaler = MinMaxScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index)
    X_va = pd.DataFrame(scaler.transform(X_va), columns=X_va.columns, index=X_va.index)
    return X_tr, X_va


def rf_predict_proba(rf, X):
    votes = np.array([tree.predict(X) for tree in rf.trees])
    return np.mean(votes == 1, axis=0)


def best_f1_threshold(y_true, probs):
    thresholds = np.linspace(0.05, 0.65, 61)
    scores = [f1_score(y_true, (probs >= t).astype(int), zero_division=0) for t in thresholds]
    return thresholds[int(np.argmax(scores))]


def evaluate(y, probs, skf):
    preds = np.zeros(len(y), dtype=int)
    for tr, va in skf.split(probs.reshape(-1, 1), y):
        t = best_f1_threshold(y[tr], probs[tr])
        preds[va] = (probs[va] >= t).astype(int)
    return (
        accuracy_score(y, preds),
        f1_score(y, preds, zero_division=0),
        roc_auc_score(y, probs),
        average_precision_score(y, probs),
        recall_score(y, preds, zero_division=0),
        preds.mean(),
    )


def feature_selection(X, y, k_values=(5, 8, 12, 16, 24, "all")):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for k in k_values:
        rf_scores, gb_scores = [], []
        for a, b in skf.split(X, y):
            X_a, X_b = scale_fold(X.iloc[a], X.iloc[b])
            selector = SelectKBest(score_func=mi_scorer, k=k)
            X_a_sel = selector.fit_transform(X_a, y[a])
            X_b_sel = selector.transform(X_b)

            rf = RandomForest(n_estimators=40, max_depth=5, random_state=42)
            rf.fit(X_a_sel, y[a])
            rf_probs = rf_predict_proba(rf, X_b_sel)

            gb = train_gb_pipeline(pd.DataFrame(X_a_sel), y[a])
            gb_probs = gb.predict_proba(pd.DataFrame(X_b_sel))[:, 1]

            for probs, store in ((rf_probs, rf_scores), (gb_probs, gb_scores)):
                pred = (probs >= 0.5).astype(int)
                store.append((
                    accuracy_score(y[b], pred),
                    f1_score(y[b], pred, zero_division=0),
                    roc_auc_score(y[b], probs),
                ))

        row = {"k": str(k)}
        for prefix, scores in (("rf", np.array(rf_scores)), ("gb", np.array(gb_scores))):
            for i, metric in enumerate(("acc", "f1", "auc")):
                row[f"{prefix}_{metric}_mean"] = scores[:, i].mean()
                row[f"{prefix}_{metric}_std"] = scores[:, i].std()
        rows.append(row)

    top = SelectKBest(score_func=mi_scorer, k=12).fit(X, y)
    return pd.DataFrame(rows), X.columns[top.get_support()].tolist()


def mlp_ensemble_proba(X_tr, y_tr, X_va, seed, n_nets=10):
    probs = []
    for i in range(n_nets):
        mlp = MLPClassifier(hidden_layer_sizes=(16,), alpha=3.0, max_iter=2000, random_state=seed + i)
        mlp.fit(X_tr, y_tr)
        probs.append(mlp.predict_proba(X_va)[:, 1])
    return np.mean(probs, axis=0)


def run_neural_network_experiment(X, y):
    names = ["Phase 1 Gradient Boosting","Neural Network", "Gradient Boosting + Neural Network"]
    results = {name: [] for name in names}

    for cv_seed in CV_SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_seed)
        oof = {name: np.zeros(len(y)) for name in names}

        for fold, (a, b) in enumerate(skf.split(X, y)):
            X_a, X_b = scale_fold(X.iloc[a], X.iloc[b])
            y_a = y[a]

            gb = train_gb_pipeline(X_a, y_a)
            oof[names[0]][b] = gb.predict_proba(X_b)[:, 1]

            nn_probs = mlp_ensemble_proba(X_a.values, y_a, X_b.values, seed=100 * fold)
            oof[names[1]][b] = nn_probs
            oof[names[2]][b] = (oof[names[0]][b] + nn_probs) / 2

        for name in names:
            results[name].append(evaluate(y, oof[name], skf))

    rows = []
    for name, scores in results.items():
        scores = np.array(scores)
        rows.append({
            "model": name,
            "acc": scores[:, 0].mean(),
            "f1_mean": scores[:, 1].mean(), "f1_std": scores[:, 1].std(),
            "auc": scores[:, 2].mean(),
            "avg_precision": scores[:, 3].mean(),
            "recall": scores[:, 4].mean(),
            "flagged_rate": scores[:, 5].mean(),
        })

    gb_f1 = np.array(results[names[0]])[:, 1]
    combo_f1 = np.array(results[names[2]])[:, 1]
    return pd.DataFrame(rows), int(np.sum(combo_f1 > gb_f1))


if __name__ == "__main__":
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    X, y = load_full_dataset()
    print(f"Loaded dataset: {len(y)} rows, {X.shape[1]} encoded features")
    print(f"At risk: {y.sum()} / {len(y)} ({y.mean():.1%})\n")

    fs_df, top_features = feature_selection(X, y)
    fs_df.to_csv(out_dir / "feature_selection_results.csv", index=False)
    print("1. Feature Selection (5-fold CV)")
    print(fs_df.to_string(index=False, float_format="%.3f"))
    print(f"Top-12 features: {top_features}\n")

    nn_df, f1_wins = run_neural_network_experiment(X, y)
    nn_df.to_csv(out_dir / "neural_network_results.csv", index=False)
    print(f"2. Neural Network ({len(CV_SEEDS)} CV seeds x 5 folds)")
    print(nn_df.to_string(index=False, float_format="%.3f"))
    print(f"GB + NN beats GB on F1 in {f1_wins}/{len(CV_SEEDS)} runs")
    print(f"Baseline F1 (flag everyone): {2 * y.mean() / (1 + y.mean()):.3f}")
import json
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import typer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

from cnn_evaluate import report
from config import *
from data_processing import prepare_2d_data


def best_threshold_macro_f1(y_true, y_prob):
    _, _, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) > 200:
        thresh = thresh[np.linspace(0, len(thresh) - 1, 200, dtype=int)]

    best_th, best_macro = 0.5, -1.0
    for th in thresh:
        macro = f1_score(y_true, y_prob >= th, average="macro", zero_division=0)
        if macro > best_macro:
            best_macro = float(macro)
            best_th = float(th)

    return best_th, best_macro


def tune_random_forest(X_train, y_train, X_val, y_val, depths):
    best_model = None
    best_depth = None
    best_val_ap = -1.0

    for depth in depths:
        rf = RandomForestClassifier(
            max_depth=depth,
            max_samples=0.3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )
        rf.fit(X_train, y_train)
        val_prob = rf.predict_proba(X_val)[:, 1]
        val_ap = average_precision_score(y_val, val_prob)
        print(f"RF max_depth={depth:2d} | val_auc_pr={val_ap * 100:.2f}%")

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_depth = depth
            best_model = rf

    print(f"Best RF max_depth={best_depth} (val_auc_pr={best_val_ap * 100:.2f}%)")
    return best_model, best_depth


def main(
    no_train: Annotated[bool, typer.Option("--no-train")] = False,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path(OUT_DIR),
):
    out_dir.mkdir(parents=True, exist_ok=True)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_2d_data()

    lr_path = out_dir / "logreg.joblib"
    rf_path = out_dir / "rf.joblib"

    if not no_train:
        print("Training LogisticRegression...")
        logreg = LogisticRegression(
            max_iter=1000,
            # max_iter=10,
            class_weight="balanced",
            random_state=SEED,
        )
        logreg.fit(X_train, y_train)
        joblib.dump(logreg, lr_path)

        print("Grid-searching RandomForest max_depth...")
        rf_best, best_depth = tune_random_forest(X_train, y_train, X_val, y_val, depths=range(10, 15))
        # rf_best, best_depth = tune_random_forest(X_train, y_train, X_val, y_val, depths=range(1, 2))
        joblib.dump({"model": rf_best, "best_depth": best_depth}, rf_path)
    else:
        logreg = joblib.load(lr_path)
        rf_bundle = joblib.load(rf_path)
        rf_best, best_depth = rf_bundle["model"], rf_bundle["best_depth"]

    results = []

    center_prev_fire_idx = 4 * len(INPUT_FEATURES) + (len(INPUT_FEATURES) - 1)  # 59
    prev_fire = X_test[:, center_prev_fire_idx]
    valid_pers = prev_fire >= 0
    res_persistence = report(y_test[valid_pers], prev_fire[valid_pers], name='Persistence')
    results.append(res_persistence)

    val_prob_lr = logreg.predict_proba(X_val)[:, 1]
    th_lr, _ = best_threshold_macro_f1(y_val, val_prob_lr)
    test_prob_lr = logreg.predict_proba(X_test)[:, 1]
    res_lr = report(y_test, test_prob_lr, threshold=th_lr, name="LogisticRegression")
    res_lr["threshold"] = th_lr
    results.append(res_lr)

    val_prob_rf = rf_best.predict_proba(X_val)[:, 1]
    th_rf, _ = best_threshold_macro_f1(y_val, val_prob_rf)
    test_prob_rf = rf_best.predict_proba(X_test)[:, 1]
    res_rf = report(y_test, test_prob_rf, threshold=th_rf, name=f"RandomForest(depth={best_depth})")
    res_rf["threshold"] = th_rf
    results.append(res_rf)

    with open(out_dir / "baselines_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    typer.run(main)

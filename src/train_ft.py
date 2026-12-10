"""FT-Transformer experiments (no XGBoost in this process: see src/preprocessing.py).

Run:  uv run python -m src.train_ft --pilot          one standard config (~5 min)
      uv run python -m src.train_ft --search N       random search, N configs

Tuning uses the shared 80/20 holdout of the TRAINING set (5-fold CV would take
hours); early stopping uses a further 15% inside the fit part. The test set is
only predicted at the end of --search, with the best config refitted on all
training data.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from src.config import CATEGORICAL, EXPERIMENTS, NUMERIC, SEED
from src.data import load_clean, split
from src.ft_transformer import FTTransformerClassifier
from src.preprocessing import best_f1_threshold, holdout_split, ranking_metrics, test_metrics

FIXED = dict(batch_size=1024, max_epochs=30, patience=4, device="cpu", random_state=SEED)
PILOT = dict(n_blocks=2, d_block=96, attention_dropout=0.1, ffn_dropout=0.1,
             residual_dropout=0.0, lr=3e-4, weight_decay=1e-5)
SPACE = {
    "n_blocks": [1, 2, 3],
    "d_block": [64, 96, 128],
    "attention_dropout": [0.0, 0.1, 0.2],
    "ffn_dropout": [0.0, 0.1, 0.2],
    "residual_dropout": [0.0, 0.1],
    "lr": [1e-4, 3e-4, 1e-3],
    "weight_decay": [1e-5, 1e-4],
}


def run_trial(params, X_fit, y_fit, X_val, y_val):
    t0 = time.time()
    est = FTTransformerClassifier(NUMERIC, CATEGORICAL, **FIXED, **params).fit(X_fit, y_fit)
    proba = est.predict_proba(X_val)[:, 1]
    row = {**params, **ranking_metrics(y_val, proba, prefix="holdout_"),
           "holdout_train_pr_auc": ranking_metrics(y_fit, est.predict_proba(X_fit)[:, 1])["pr_auc"],
           "best_epoch": est.best_epoch_, "epochs_run": len(est.history_), "fit_time_s": time.time() - t0}
    return row, proba, est


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--search", type=int, metavar="N")
    args = ap.parse_args()

    X_train, X_test, y_train, y_test = split(load_clean())
    X_fit, X_val, y_fit, y_val = holdout_split(X_train, y_train)

    if args.pilot:
        row, _, est = run_trial(PILOT, X_fit, y_fit, X_val, y_val)
        pd.DataFrame(est.history_).to_csv(EXPERIMENTS / "ft_pilot_history.csv", index=False)
        (EXPERIMENTS / "ft_pilot.json").write_text(json.dumps(row, indent=2, default=float))
        xgb_file = EXPERIMENTS / "summary_xgboost.json"
        xgb = json.loads(xgb_file.read_text())["holdout_pr_auc"] if xgb_file.exists() else float("nan")
        print(f"FT-Transformer pilot  holdout PR-AUC {row['holdout_pr_auc']:.4f}  ROC-AUC {row['holdout_roc_auc']:.4f}  "
              f"epochs {row['epochs_run']} (best {row['best_epoch']})  {row['fit_time_s']:.0f}s")
        print(f"XGBoost (tuned)       holdout PR-AUC {xgb:.4f}   gap {xgb - row['holdout_pr_auc']:+.4f}")
        return

    # --search N: the pilot config is always trial 1, then N-1 random configs.
    configs = [PILOT] + list(ParameterSampler(SPACE, n_iter=args.search - 1, random_state=SEED))
    trials, best = [], None
    for i, params in enumerate(configs, 1):
        row, proba, _ = run_trial(params, X_fit, y_fit, X_val, y_val)
        trials.append(row)
        print(f"trial {i}/{len(configs)}  holdout PR-AUC {row['holdout_pr_auc']:.4f}  "
              f"epochs {row['epochs_run']}  {row['fit_time_s']:.0f}s  {params}", flush=True)
        if best is None or row["holdout_pr_auc"] > best[0]["holdout_pr_auc"]:
            best = (row, params, proba)
    pd.DataFrame(trials).to_csv(EXPERIMENTS / "ft_transformer_search.csv", index=False)

    row, params, proba_val = best
    threshold = best_f1_threshold(y_val, proba_val)
    t0 = time.time()
    final = FTTransformerClassifier(NUMERIC, CATEGORICAL, **FIXED, **params).fit(X_train, y_train)
    proba_test = final.predict_proba(X_test)[:, 1]
    np.save(EXPERIMENTS / "test_proba_ft_transformer.npy", proba_test)
    summary = {"model": "ft_transformer", "best_params": params, "threshold": threshold,
               **{k: v for k, v in row.items() if k.startswith("holdout_")},
               **{f"test_{k}": float(v) for k, v in test_metrics(y_test, proba_test, threshold).items()},
               "final_fit_time_s": time.time() - t0}
    (EXPERIMENTS / "summary_ft_transformer.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"best: holdout PR-AUC {row['holdout_pr_auc']:.4f}  test PR-AUC {summary['test_pr_auc']:.4f}  {params}")


if __name__ == "__main__":
    main()

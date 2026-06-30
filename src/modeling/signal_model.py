"""
Phase 4: the signal model.

Merges NLP features with event-study CARs, builds a modeling table, and trains
XGBoost to predict the 5-day CAR (regression) and its sign (classification).

Two principles the interview will probe:
  * TIME-AWARE split -- train on earlier quarters, test on later ones. Never
    random-shuffle a time series (look-ahead leakage).
  * Information Coefficient -- rank correlation of predicted vs realized return,
    reported out-of-sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.modeling import evaluation as ev
from src.nlp.feature_pipeline import FEATURE_COLUMNS
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def build_dataset(features: pd.DataFrame | None = None,
                  event_study: pd.DataFrame | None = None,
                  save: bool = True) -> pd.DataFrame:
    """Join NLP features + CAR targets into one modeling table on call_id."""
    if features is None:
        features = pd.read_parquet(config.NLP_FEATURES_PARQUET)
    if event_study is None:
        event_study = pd.read_parquet(config.EVENT_STUDY_PARQUET)
    car_cols = [c for c in event_study.columns if c.startswith(("car_", "raw_"))]
    keep = ["call_id", "beta", "alpha", "event_day", *car_cols]
    df = features.merge(event_study[keep], on="call_id", how="inner")
    df = df.sort_values("call_date").reset_index(drop=True)
    if save:
        df.to_parquet(config.DATASET_PARQUET, index=False)
    log.info("Modeling dataset: %d calls, %d with non-null target %s",
             len(df), df[config.TARGET_CAR_COL].notna().sum(), config.TARGET_CAR_COL)
    return df


def time_split(df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION,
               date_col: str = "call_date") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically: most-recent `test_fraction` of calls -> test set."""
    df = df.sort_values(date_col).reset_index(drop=True)
    cutoff = df[date_col].quantile(1.0 - test_fraction)
    train = df[df[date_col] <= cutoff].copy()
    test = df[df[date_col] > cutoff].copy()
    if test.empty:  # tiny datasets: fall back to a positional split
        k = max(1, int(len(df) * (1 - test_fraction)))
        train, test = df.iloc[:k].copy(), df.iloc[k:].copy()
    return train, test


def _feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    # one-hot sector (kept simple; XGBoost handles the rest, incl. NaNs natively)
    sect = pd.get_dummies(df["sector"], prefix="sector")
    X = pd.concat([X.reset_index(drop=True), sect.reset_index(drop=True)], axis=1)
    return X.astype("float64")


def train_signal_model(df: pd.DataFrame, target_col: str = config.TARGET_CAR_COL) -> dict:
    """Train regression + classification heads; return models, preds, metrics."""
    from xgboost import XGBClassifier, XGBRegressor

    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    data = df[df[target_col].notna()].copy()
    train, test = time_split(data)
    log.info("Train calls: %d (<= %s) | Test calls: %d",
             len(train), train["call_date"].max().date() if len(train) else "NA", len(test))

    X_train, X_test = _feature_matrix(train, feature_cols), _feature_matrix(test, feature_cols)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    y_train_reg, y_test_reg = train[target_col].values, test[target_col].values
    y_train_cls = (y_train_reg > 0).astype(int)
    y_test_cls = (y_test_reg > 0).astype(int)

    common = dict(n_estimators=200, max_depth=3, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  random_state=config.RANDOM_STATE, n_jobs=4)

    reg = XGBRegressor(**common)
    reg.fit(X_train, y_train_reg)
    pred_reg = reg.predict(X_test)

    clf = XGBClassifier(**common, eval_metric="logloss")
    clf.fit(X_train, y_train_cls)
    pred_cls = clf.predict(X_test)
    prob_cls = clf.predict_proba(X_test)[:, 1]

    reg_metrics = ev.regression_metrics(y_test_reg, pred_reg)
    cls_metrics = ev.classification_metrics(y_test_cls, pred_cls, prob_cls)
    log.info("OOS regression IC=%.3f RMSE=%.4f | classification acc=%.3f auc=%.3f",
             reg_metrics["ic"], reg_metrics["rmse"], cls_metrics["accuracy"],
             cls_metrics.get("roc_auc", float("nan")))

    importance = pd.Series(reg.feature_importances_, index=X_train.columns).sort_values(ascending=False)

    test_out = test[["call_id", "ticker", "sector", "call_date", target_col]].copy()
    test_out["pred_car"] = pred_reg
    test_out["pred_up_prob"] = prob_cls
    test_out.to_parquet(config.MODEL_PREDICTIONS_PARQUET, index=False)

    # Persist importance + metrics so the report is self-contained (no retrain).
    importance.rename("importance").to_frame().to_parquet(
        config.PROCESSED_DIR / "feature_importance.parquet")
    import json as _json
    (config.PROCESSED_DIR / "model_metrics.json").write_text(_json.dumps({
        "target": target_col, "n_train": len(train), "n_test": len(test),
        "reg_metrics": reg_metrics, "cls_metrics": cls_metrics,
        "train_end": str(train["call_date"].max().date()) if len(train) else None,
        "test_start": str(test["call_date"].min().date()) if len(test) else None,
    }, indent=2))

    return {
        "reg_model": reg,
        "clf_model": clf,
        "feature_cols": list(X_train.columns),
        "reg_metrics": reg_metrics,
        "cls_metrics": cls_metrics,
        "importance": importance,
        "predictions": test_out,
        "n_train": len(train),
        "n_test": len(test),
    }

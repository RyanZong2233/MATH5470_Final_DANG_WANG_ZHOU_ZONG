# -*- coding: utf-8 -*-
"""
M5 Forecasting - Accuracy
Integrated baseline training + submission + experiments:
  A.1 Horizon-wise error curve (h=1..28) via recursive backtest
  A.3 Feature importance (gain) Top-20

How to use (VS Code / local):
  1) Download Kaggle dataset "m5-forecasting-accuracy" and extract to DATA_DIR
  2) pip install pandas numpy matplotlib lightgbm
  3) python m5_integrated.py

Outputs (in OUTPUT_DIR):
  - submission.csv                      (optional, controlled by RUN_SUBMISSION)
  - A1_horizon_error_curve.png
  - A3_feature_importance_gain_top20.png
  - A1_horizon_metrics.csv
"""

import os
import gc
import time
import warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb

warnings.filterwarnings("ignore")


# =========================================================
# CONFIG
# =========================================================
DATA_DIR = r"./data"   # TODO: 改成你本地数据目录
OUTPUT_DIR = r"./output"             # 输出目录

# 是否训练并生成 submission.csv（会训练两次：validation + evaluation）
RUN_SUBMISSION = True

# 是否跑 A.1 & A.3（会额外训练一次 backtest 模型）
RUN_EXPERIMENTS_A1 = True

# A.1 回测抽样序列数：None 表示全量（更慢）；建议先用 3000~10000 快速出图
A1_SAMPLE_N = 5000

# 训练用最近多少天做特征（越大越慢/更吃内存，但可能更稳）
TRAIN_DAYS_FOR_SUBMISSION = 180
TRAIN_DAYS_FOR_BACKTEST = 365

# 历史窗口长度（需 >= 28 才能做 lag_28 和 rmean_28；建议 56）
HIST_LEN = 56

# LightGBM 训练参数（baseline）
LGB_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 128,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "verbosity": -1,
    "seed": 42,
}


# =========================================================
# UTILITIES
# =========================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_day_int(d_str: str) -> int:
    # "d_1913" -> 1913
    return int(d_str.split("_")[1])


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """
    Downcast numeric columns to reduce RAM usage.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtype
        if pd.api.types.is_numeric_dtype(col_type):
            cmin = df[col].min()
            cmax = df[col].max()
            if pd.api.types.is_integer_dtype(col_type):
                if cmin >= np.iinfo(np.int8).min and cmax <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif cmin >= np.iinfo(np.int16).min and cmax <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif cmin >= np.iinfo(np.int32).min and cmax <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                df[col] = df[col].astype(np.float32)

    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        print(f"[mem] {start_mem:.2f} MB -> {end_mem:.2f} MB "
              f"({100*(start_mem-end_mem)/start_mem:.1f}% reduction)")
    return df


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    Symmetric MAPE = mean( 2*|y-yhat| / (|y|+|yhat|+eps) )
    """
    num = 2.0 * np.abs(y_pred - y_true)
    den = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(num / den))


# =========================================================
# DATA PREP
# =========================================================
def prepare_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """
    Parse calendar and add date-part features.
    Keep a subset of columns commonly used for baseline.
    """
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["year"] = cal["date"].dt.year.astype(np.int16)
    cal["month"] = cal["date"].dt.month.astype(np.int8)
    cal["day"] = cal["date"].dt.day.astype(np.int8)
    cal["weekofyear"] = cal["date"].dt.isocalendar().week.astype(np.int16)

    keep_cols = [
        "d", "date", "wm_yr_wk", "wday",
        "month", "year", "day", "weekofyear",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI"
    ]
    cal = cal[keep_cols]

    # Make event columns categorical using full calendar categories
    for c in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        cal[c] = cal[c].astype("category")

    return cal


def make_training_data(
    sales_path: str,
    calendar: pd.DataFrame,
    sell_prices: pd.DataFrame,
    train_days: int = 180,
    max_lag: int = 28,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], str, int]:
    """
    Build long-format supervised training data:
      - melt sales wide -> long
      - merge calendar & prices
      - build lag/rolling features
      - keep recent train_days only
    """
    sales = pd.read_csv(sales_path)
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    last_day = get_day_int(day_cols[-1])

    # keep only recent days needed for features
    use_days = day_cols[-(train_days + max_lag + 1):]
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

    df = sales[id_cols + use_days].copy()

    # wide -> long
    df = df.melt(id_vars=id_cols, value_vars=use_days, var_name="d", value_name="sales")
    df["sales"] = df["sales"].astype(np.float32)

    # merge calendar
    df = df.merge(calendar, on="d", how="left")

    # SNAP by state
    df["snap"] = 0
    ca = df["state_id"] == "CA"
    tx = df["state_id"] == "TX"
    wi = df["state_id"] == "WI"
    df.loc[ca, "snap"] = df.loc[ca, "snap_CA"]
    df.loc[tx, "snap"] = df.loc[tx, "snap_TX"]
    df.loc[wi, "snap"] = df.loc[wi, "snap_WI"]
    df["snap"] = df["snap"].astype(np.int8)

    # merge sell_price (weekly)
    df = df.merge(
        sell_prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]],
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left"
    )
    df["sell_price"] = df["sell_price"].astype(np.float32)

    # numeric day index and sort
    df["d_int"] = df["d"].str.replace("d_", "", regex=False).astype(np.int16)
    df = df.sort_values(["id", "d_int"], kind="mergesort")

    # lag + rolling (avoid leakage: roll on shifted series)
    g = df.groupby("id")["sales"]
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    df["lag_28"] = g.shift(28)

    df["rmean_7"] = g.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    df["rmean_28"] = g.shift(1).rolling(28).mean().reset_index(level=0, drop=True)

    # keep only last train_days
    min_train_day = last_day - train_days + 1
    df = df[df["d_int"] >= min_train_day].copy()

    # drop rows with insufficient history
    df = df.dropna(subset=["lag_1", "lag_7", "lag_14", "lag_28", "rmean_7", "rmean_28"])

    # categorical casting
    cat_cols = ["item_id", "dept_id", "cat_id", "store_id", "state_id",
                "event_name_1", "event_type_1", "event_name_2", "event_type_2"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    df = reduce_mem_usage(df)

    feature_cols = [
        "item_id", "dept_id", "cat_id", "store_id", "state_id",
        "wday", "month", "year", "day", "weekofyear",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap",
        "sell_price",
        "lag_1", "lag_7", "lag_14", "lag_28", "rmean_7", "rmean_28",
    ]
    target_col = "sales"

    # meta for inference
    meta = sales[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        meta[c] = meta[c].astype("category")

    return df, meta, feature_cols, target_col, last_day


# =========================================================
# TRAINING
# =========================================================
def train_lgbm(df_train: pd.DataFrame, feature_cols: List[str], target_col: str,
              params: Optional[Dict] = None) -> lgb.Booster:
    """
    Train LightGBM with a simple time split:
      - last 28 days in df_train used as validation
    """
    params = params or LGB_PARAMS

    max_d = int(df_train["d_int"].max())
    valid_cut = max_d - 27

    trn = df_train[df_train["d_int"] < valid_cut]
    val = df_train[df_train["d_int"] >= valid_cut]

    X_trn = trn[feature_cols]
    y_trn = trn[target_col]
    X_val = val[feature_cols]
    y_val = val[target_col]

    cat_features = [c for c in feature_cols if str(X_trn[c].dtype) == "category"]

    lgb_trn = lgb.Dataset(X_trn, label=y_trn, categorical_feature=cat_features, free_raw_data=False)
    lgb_val = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_features, free_raw_data=False)

    model = lgb.train(
        params,
        lgb_trn,
        valid_sets=[lgb_trn, lgb_val],
        valid_names=["train", "valid"],
        num_boost_round=2000,
    )
    return model


# =========================================================
# INFERENCE: recursive forecasting for submission
# =========================================================
def recursive_forecast_next_28(
    model: lgb.Booster,
    meta: pd.DataFrame,
    calendar: pd.DataFrame,
    sell_prices: pd.DataFrame,
    sales_path: str,
    feature_cols: List[str],
    last_day: int,
    hist_len: int = 56,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For a given sales_train_*.csv:
      - take last hist_len days as initial history
      - recursively predict next 28 days: d_{last_day+1}..d_{last_day+28}
    Returns:
      ids, preds (n_series x 28)
    """
    sales = pd.read_csv(sales_path)
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    hist_cols = day_cols[-hist_len:]
    hist = sales[hist_cols].values.astype(np.float32)

    ids = meta["id"].values
    n_series = len(ids)
    preds = np.zeros((n_series, 28), dtype=np.float32)

    # categories for events from full calendar
    ev_cats = {}
    for c in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        if str(calendar[c].dtype) == "category":
            ev_cats[c] = calendar[c].cat.categories
        else:
            ev_cats[c] = None

    meta2 = meta.copy()
    for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        meta2[c] = meta2[c].astype("category")

    future_days = [f"d_{last_day + i}" for i in range(1, 29)]
    cal_fut = calendar.set_index("d").loc[future_days].reset_index()

    # speed-up: pre-group prices by week
    prices_by_week = {
        wk: df[["store_id", "item_id", "sell_price"]]
        for wk, df in sell_prices.groupby("wm_yr_wk", sort=False)
    }

    for i, d in enumerate(future_days):
        cal_row = cal_fut.iloc[i]

        wday = int(cal_row["wday"])
        month = int(cal_row["month"])
        year = int(cal_row["year"])
        day = int(cal_row["day"])
        weekofyear = int(cal_row["weekofyear"])
        wm_yr_wk = int(cal_row["wm_yr_wk"])

        ev1 = cal_row["event_name_1"]
        et1 = cal_row["event_type_1"]
        ev2 = cal_row["event_name_2"]
        et2 = cal_row["event_type_2"]

        # price
        price_week = prices_by_week.get(wm_yr_wk)
        if price_week is None:
            sell_price = np.zeros(n_series, dtype=np.float32)
        else:
            tmp = meta2[["store_id", "item_id"]].merge(price_week, on=["store_id", "item_id"], how="left")
            sell_price = tmp["sell_price"].fillna(0).astype(np.float32).values

        # SNAP by state
        snap = np.zeros(n_series, dtype=np.int8)
        st = meta2["state_id"].astype(str).values
        snap[st == "CA"] = int(cal_row["snap_CA"]) if pd.notna(cal_row["snap_CA"]) else 0
        snap[st == "TX"] = int(cal_row["snap_TX"]) if pd.notna(cal_row["snap_TX"]) else 0
        snap[st == "WI"] = int(cal_row["snap_WI"]) if pd.notna(cal_row["snap_WI"]) else 0

        # lags + rolling from history (includes prior predictions)
        lag_1 = hist[:, -1]
        lag_7 = hist[:, -7] if hist.shape[1] >= 7 else lag_1
        lag_14 = hist[:, -14] if hist.shape[1] >= 14 else lag_7
        lag_28 = hist[:, -28] if hist.shape[1] >= 28 else lag_14

        rmean_7 = hist[:, -7:].mean(axis=1) if hist.shape[1] >= 7 else lag_1
        rmean_28 = hist[:, -28:].mean(axis=1) if hist.shape[1] >= 28 else rmean_7

        # build X_day
        X_day = pd.DataFrame({
            "item_id": meta2["item_id"].values,
            "dept_id": meta2["dept_id"].values,
            "cat_id": meta2["cat_id"].values,
            "store_id": meta2["store_id"].values,
            "state_id": meta2["state_id"].values,

            "wday": wday,
            "month": month,
            "year": year,
            "day": day,
            "weekofyear": weekofyear,
            "snap": snap,
            "sell_price": sell_price,

            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_28": lag_28,
            "rmean_7": rmean_7,
            "rmean_28": rmean_28,
        })

        # event columns as categorical with calendar categories
        X_day["event_name_1"] = pd.Categorical([ev1] * n_series, categories=ev_cats["event_name_1"])
        X_day["event_type_1"] = pd.Categorical([et1] * n_series, categories=ev_cats["event_type_1"])
        X_day["event_name_2"] = pd.Categorical([ev2] * n_series, categories=ev_cats["event_name_2"])
        X_day["event_type_2"] = pd.Categorical([et2] * n_series, categories=ev_cats["event_type_2"])

        for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
            X_day[c] = X_day[c].astype("category")

        y_pred = model.predict(X_day[feature_cols], num_iteration=model.best_iteration)
        y_pred = np.clip(y_pred, 0, None).astype(np.float32)

        preds[:, i] = y_pred

        hist = np.concatenate([hist, y_pred.reshape(-1, 1)], axis=1)
        if hist.shape[1] > hist_len:
            hist = hist[:, -hist_len:]

        if (i + 1) % 7 == 0:
            gc.collect()

    return ids, preds


# =========================================================
# EXPERIMENT A.1: horizon-wise error curve via recursive backtest
# =========================================================
def train_model_for_backtest(
    sales_file: str,
    calendar: pd.DataFrame,
    sell_prices: pd.DataFrame,
    train_days: int,
    max_lag: int = 28,
    holdout_horizon: int = 28,
) -> Tuple[lgb.Booster, pd.DataFrame, List[str], int, pd.DataFrame]:
    """
    Backtest setup:
      - Use sales_train_validation.csv (recommended) which contains full known history
      - Choose cutoff_day = last_day - holdout_horizon
      - Train using only days <= cutoff_day (no leakage)
      - Later recursively predict cutoff_day+1..cutoff_day+28 and compare to true

    Returns:
      model_bt, meta, feature_cols, cutoff_day, sales_wide
    """
    sales_path = os.path.join(DATA_DIR, sales_file)
    sales_wide = pd.read_csv(sales_path)
    day_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    last_day = get_day_int(day_cols[-1])
    cutoff_day = last_day - holdout_horizon

    # build training long data
    df_train, meta, feature_cols, target_col, _ = make_training_data(
        sales_path=sales_path,
        calendar=calendar,
        sell_prices=sell_prices,
        train_days=train_days,
        max_lag=max_lag,
    )

    # IMPORTANT: avoid leakage into holdout
    df_train = df_train[df_train["d_int"] <= cutoff_day].copy()

    model_bt = train_lgbm(df_train, feature_cols, target_col, params=LGB_PARAMS)
    return model_bt, meta, feature_cols, cutoff_day, sales_wide


def recursive_backtest_predict(
    model: lgb.Booster,
    meta: pd.DataFrame,
    feature_cols: List[str],
    calendar: pd.DataFrame,
    sell_prices: pd.DataFrame,
    sales_wide: pd.DataFrame,
    cutoff_day: int,
    horizon: int = 28,
    hist_len: int = 56,
    sample_n: Optional[int] = 5000,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Recursive backtest prediction from cutoff_day:
      - history ends at d_{cutoff_day}
      - predict d_{cutoff_day+1}..d_{cutoff_day+28}
      - compare to true values available in sales_wide

    sample_n: speed up by sampling series.
    """
    # Optional sampling (fast enough to inspect error accumulation)
    if sample_n is not None and sample_n < len(sales_wide):
        sales_wide = sales_wide.sample(n=sample_n, random_state=random_state).reset_index(drop=True)
        meta = meta.merge(sales_wide[["id"]], on="id", how="inner")

    day_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    cutoff_col = f"d_{cutoff_day}"
    if cutoff_col not in day_cols:
        raise ValueError(f"cutoff_col {cutoff_col} not found in sales file")

    cutoff_idx = day_cols.index(cutoff_col)
    start_idx = max(0, cutoff_idx - hist_len + 1)
    hist_cols = day_cols[start_idx:cutoff_idx + 1]
    hist = sales_wide[hist_cols].values.astype(np.float32)

    true_cols = [f"d_{cutoff_day + h}" for h in range(1, horizon + 1)]
    trues = sales_wide[true_cols].values.astype(np.float32)

    ids = sales_wide["id"].values
    n_series = len(ids)
    preds = np.zeros((n_series, horizon), dtype=np.float32)

    # categories for events from full calendar
    ev_cats = {}
    for c in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        if str(calendar[c].dtype) == "category":
            ev_cats[c] = calendar[c].cat.categories
        else:
            ev_cats[c] = None

    meta2 = meta.copy()
    for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        meta2[c] = meta2[c].astype("category")

    future_days = [f"d_{cutoff_day + h}" for h in range(1, horizon + 1)]
    cal_fut = calendar.set_index("d").loc[future_days].reset_index()

    prices_by_week = {
        wk: df[["store_id", "item_id", "sell_price"]]
        for wk, df in sell_prices.groupby("wm_yr_wk", sort=False)
    }

    for i, d in enumerate(future_days):
        cal_row = cal_fut.iloc[i]

        wday = int(cal_row["wday"])
        month = int(cal_row["month"])
        year = int(cal_row["year"])
        day = int(cal_row["day"])
        weekofyear = int(cal_row["weekofyear"])
        wm_yr_wk = int(cal_row["wm_yr_wk"])

        ev1 = cal_row["event_name_1"]
        et1 = cal_row["event_type_1"]
        ev2 = cal_row["event_name_2"]
        et2 = cal_row["event_type_2"]

        # price
        price_week = prices_by_week.get(wm_yr_wk)
        if price_week is None:
            sell_price = np.zeros(n_series, dtype=np.float32)
        else:
            tmp = meta2[["store_id", "item_id"]].merge(price_week, on=["store_id", "item_id"], how="left")
            sell_price = tmp["sell_price"].fillna(0).astype(np.float32).values

        # SNAP by state
        snap = np.zeros(n_series, dtype=np.int8)
        st = meta2["state_id"].astype(str).values
        snap[st == "CA"] = int(cal_row["snap_CA"]) if pd.notna(cal_row["snap_CA"]) else 0
        snap[st == "TX"] = int(cal_row["snap_TX"]) if pd.notna(cal_row["snap_TX"]) else 0
        snap[st == "WI"] = int(cal_row["snap_WI"]) if pd.notna(cal_row["snap_WI"]) else 0

        # lags + rolling
        lag_1 = hist[:, -1]
        lag_7 = hist[:, -7] if hist.shape[1] >= 7 else lag_1
        lag_14 = hist[:, -14] if hist.shape[1] >= 14 else lag_7
        lag_28 = hist[:, -28] if hist.shape[1] >= 28 else lag_14

        rmean_7 = hist[:, -7:].mean(axis=1) if hist.shape[1] >= 7 else lag_1
        rmean_28 = hist[:, -28:].mean(axis=1) if hist.shape[1] >= 28 else rmean_7

        X_day = pd.DataFrame({
            "item_id": meta2["item_id"].values,
            "dept_id": meta2["dept_id"].values,
            "cat_id": meta2["cat_id"].values,
            "store_id": meta2["store_id"].values,
            "state_id": meta2["state_id"].values,

            "wday": wday,
            "month": month,
            "year": year,
            "day": day,
            "weekofyear": weekofyear,
            "snap": snap,
            "sell_price": sell_price,

            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "lag_28": lag_28,
            "rmean_7": rmean_7,
            "rmean_28": rmean_28,
        })

        X_day["event_name_1"] = pd.Categorical([ev1] * n_series, categories=ev_cats["event_name_1"])
        X_day["event_type_1"] = pd.Categorical([et1] * n_series, categories=ev_cats["event_type_1"])
        X_day["event_name_2"] = pd.Categorical([ev2] * n_series, categories=ev_cats["event_name_2"])
        X_day["event_type_2"] = pd.Categorical([et2] * n_series, categories=ev_cats["event_type_2"])

        for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
            X_day[c] = X_day[c].astype("category")

        y_pred = model.predict(X_day[feature_cols], num_iteration=model.best_iteration)
        y_pred = np.clip(y_pred, 0, None).astype(np.float32)

        preds[:, i] = y_pred

        # recursive update
        hist = np.concatenate([hist, y_pred.reshape(-1, 1)], axis=1)
        if hist.shape[1] > hist_len:
            hist = hist[:, -hist_len:]

        if (i + 1) % 7 == 0:
            gc.collect()

    return ids, preds, trues


def horizon_wise_metrics(preds: np.ndarray, trues: np.ndarray) -> pd.DataFrame:
    """
    preds/trues shape: (n_series, 28)
    Return per-horizon metrics: MAE/RMSE/SMAPE
    """
    H = preds.shape[1]
    rows = []
    for h in range(H):
        yhat = preds[:, h]
        y = trues[:, h]
        mae = float(np.mean(np.abs(yhat - y)))
        rmse = float(np.sqrt(np.mean((yhat - y) ** 2)))
        s = smape(y, yhat)
        rows.append({"horizon": h + 1, "MAE": mae, "RMSE": rmse, "SMAPE": s})
    return pd.DataFrame(rows)


def plot_horizon_error_curve(err_df: pd.DataFrame, out_path: str) -> None:
    """
    A.1 Figure: horizon-wise error curve.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(err_df["horizon"], err_df["MAE"], label="MAE")
    plt.plot(err_df["horizon"], err_df["RMSE"], label="RMSE")
    plt.plot(err_df["horizon"], err_df["SMAPE"], label="SMAPE")
    plt.xlabel("Horizon (1..28)")
    plt.ylabel("Error")
    plt.title("A.1 Horizon-wise Error Curve (Recursive Backtest)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# =========================================================
# SUBMISSION PIPELINE
# =========================================================
def train_and_predict_for_file(sales_file: str, calendar: pd.DataFrame, sell_prices: pd.DataFrame,
                               train_days: int, hist_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Train a model on the given sales file and forecast next 28 days.
    Used to produce submission rows for validation/evaluation IDs.
    """
    sales_path = os.path.join(DATA_DIR, sales_file)

    df_train, meta, feature_cols, target_col, last_day = make_training_data(
        sales_path=sales_path,
        calendar=calendar,
        sell_prices=sell_prices,
        train_days=train_days,
        max_lag=28
    )

    model = train_lgbm(df_train, feature_cols, target_col, params=LGB_PARAMS)

    ids, preds = recursive_forecast_next_28(
        model=model,
        meta=meta,
        calendar=calendar,
        sell_prices=sell_prices,
        sales_path=sales_path,
        feature_cols=feature_cols,
        last_day=last_day,
        hist_len=hist_len
    )

    return ids, preds


def build_submission(val_ids: np.ndarray, val_preds: np.ndarray,
                     eval_ids: np.ndarray, eval_preds: np.ndarray,
                     sample_submission_path: str,
                     out_csv_path: str) -> None:
    """
    Build Kaggle submission.csv in correct order using sample_submission.csv as template.
    """
    sub_template = pd.read_csv(sample_submission_path)
    F_cols = [f"F{i}" for i in range(1, 29)]

    val_df = pd.DataFrame(val_preds, columns=F_cols)
    val_df.insert(0, "id", val_ids)

    eval_df = pd.DataFrame(eval_preds, columns=F_cols)
    eval_df.insert(0, "id", eval_ids)

    pred_all = pd.concat([val_df, eval_df], axis=0, ignore_index=True)

    sub_out = sub_template[["id"]].merge(pred_all, on="id", how="left")
    sub_out.to_csv(out_csv_path, index=False)


# =========================================================
# MAIN
# =========================================================
def main():
    ensure_dir(OUTPUT_DIR)

    # ---- sanity check: required files ----
    required = [
        "calendar.csv",
        "sell_prices.csv",
        "sales_train_validation.csv",
        "sales_train_evaluation.csv",
        "sample_submission.csv",
    ]
    for f in required:
        p = os.path.join(DATA_DIR, f)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    print(f"[info] DATA_DIR = {DATA_DIR}")
    print(f"[info] OUTPUT_DIR = {OUTPUT_DIR}")

    # ---- load shared tables ----
    t0 = time.time()
    calendar = pd.read_csv(os.path.join(DATA_DIR, "calendar.csv"))
    sell_prices = pd.read_csv(os.path.join(DATA_DIR, "sell_prices.csv"))

    # types
    sell_prices["sell_price"] = sell_prices["sell_price"].astype(np.float32)
    sell_prices["wm_yr_wk"] = sell_prices["wm_yr_wk"].astype(np.int32)

    calendar = prepare_calendar(calendar)
    print(f"[info] Loaded calendar & prices in {time.time()-t0:.1f}s")

    # =====================================================
    # A.1
    # =====================================================
    if RUN_EXPERIMENTS_A1:
        print("\n[run] Experiments A.1(backtest on sales_train_validation.csv)")

        model_bt, meta_bt, feat_cols_bt, cutoff_day, sales_wide = train_model_for_backtest(
            sales_file="sales_train_validation.csv",
            calendar=calendar,
            sell_prices=sell_prices,
            train_days=TRAIN_DAYS_FOR_BACKTEST,
            max_lag=28,
            holdout_horizon=28
        )
        print(f"[info] Backtest cutoff_day = d_{cutoff_day} (predict next 28 days)")

        ids_bt, preds_bt, trues_bt = recursive_backtest_predict(
            model=model_bt,
            meta=meta_bt,
            feature_cols=feat_cols_bt,
            calendar=calendar,
            sell_prices=sell_prices,
            sales_wide=sales_wide,
            cutoff_day=cutoff_day,
            horizon=28,
            hist_len=HIST_LEN,
            sample_n=A1_SAMPLE_N
        )

        err_df = horizon_wise_metrics(preds_bt, trues_bt)
        err_csv = os.path.join(OUTPUT_DIR, "A1_horizon_metrics.csv")
        err_df.to_csv(err_csv, index=False, encoding="utf-8-sig")
        print(f"[save] {err_csv}")
        print(err_df.head(10))

        a1_png = os.path.join(OUTPUT_DIR, "A1_horizon_error_curve.png")
        plot_horizon_error_curve(err_df, a1_png)
        print(f"[save] {a1_png}")

    # =====================================================
    # Submission
    # =====================================================
    if RUN_SUBMISSION:
        print("\n[run] Training + forecasting for submission (validation & evaluation)")

        # validation
        print("[run] Train+predict on sales_train_validation.csv")
        val_ids, val_preds = train_and_predict_for_file(
            sales_file="sales_train_validation.csv",
            calendar=calendar,
            sell_prices=sell_prices,
            train_days=TRAIN_DAYS_FOR_SUBMISSION,
            hist_len=HIST_LEN
        )

        # evaluation
        print("[run] Train+predict on sales_train_evaluation.csv")
        eval_ids, eval_preds = train_and_predict_for_file(
            sales_file="sales_train_evaluation.csv",
            calendar=calendar,
            sell_prices=sell_prices,
            train_days=TRAIN_DAYS_FOR_SUBMISSION,
            hist_len=HIST_LEN
        )

        sub_path = os.path.join(OUTPUT_DIR, "submission.csv")
        build_submission(
            val_ids, val_preds,
            eval_ids, eval_preds,
            sample_submission_path=os.path.join(DATA_DIR, "sample_submission.csv"),
            out_csv_path=sub_path
        )
        print(f"[save] {sub_path}")

    print("\n[done]")


if __name__ == "__main__":
    main()

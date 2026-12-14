"""
Train LightGBM AI Filter Models for Vortex FX (XAU/USD Scalping)
=================================================================
Reads historical XAU/USD OHLC(V) CSV data, builds the exact 9 features used in
ai_filter.py, labels BUY/SELL outcomes with TP/SL barrier simulation, performs a
strict chronological 80% train / 20% validation split (no random shuffling), and
saves:
  - models/scalp_buy_lgbm.pkl
  - models/scalp_sell_lgbm.pkl

Usage:
  python3 train_ai_filter.py --csv data/xauusd_5m.csv --tp 25 --sl 15 --spread 2.0 --fee 0.5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from ai_filter import BUY_MODEL_PATH, FEATURE_NAMES, MODELS_DIR, SELL_MODEL_PATH, build_ai_snapshot


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    col_map: Dict[str, str] = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("open", "o"):
            col_map[c] = "open"
        elif cl in ("high", "h"):
            col_map[c] = "high"
        elif cl in ("low", "l"):
            col_map[c] = "low"
        elif cl in ("close", "c"):
            col_map[c] = "close"
        elif cl in ("volume", "tick_volume", "tickvol", "vol", "v"):
            col_map[c] = "volume"
        elif cl in ("spread",):
            col_map[c] = "spread"
    df = df.rename(columns=col_map)
    for req in ("open", "high", "low", "close"):
        if req not in df.columns:
            raise ValueError(f"Missing required column '{req}' in CSV.")
    return df.reset_index(drop=True)


def _simulate_barrier_label(
    df: pd.DataFrame,
    idx: int,
    side: str,
    tp_price: float,
    sl_price: float,
    horizon: int,
) -> int:
    entry = float(df.loc[idx, "close"])
    end_idx = min(len(df) - 1, idx + horizon)
    for j in range(idx + 1, end_idx + 1):
        hi = float(df.loc[j, "high"])
        lo = float(df.loc[j, "low"])
        if side == "BUY":
            if lo <= entry - sl_price:
                return 0
            if hi >= entry + tp_price:
                return 1
        else:
            if hi >= entry + sl_price:
                return 0
            if lo <= entry - tp_price:
                return 1
    return 0


def build_dataset(
    df: pd.DataFrame,
    tp_pips: float,
    sl_pips: float,
    default_spread: float,
    pip_size: float,
    horizon: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows: List[Dict[str, float]] = []
    y_buy: List[int] = []
    y_sell: List[int] = []

    tp_price = tp_pips * pip_size
    sl_price = sl_pips * pip_size

    candles_all: List[Dict[str, float]] = []
    for i in range(len(df)):
        bar = {
            "o": float(df.loc[i, "open"]),
            "h": float(df.loc[i, "high"]),
            "l": float(df.loc[i, "low"]),
            "c": float(df.loc[i, "close"]),
        }
        if "volume" in df.columns:
            bar["v"] = float(df.loc[i, "volume"])
        candles_all.append(bar)

    warmup = 60
    limit = len(df) - horizon - 1
    for i in range(warmup, limit):
        window = candles_all[max(0, i - 79) : i + 1]
        spread_val = float(df.loc[i, "spread"]) if "spread" in df.columns else default_spread

        # Approximate MTF alignment from higher rolling EMAs inside the window
        closes_w = [c["c"] for c in window]
        ema9 = pd.Series(closes_w).ewm(span=9, adjust=False).mean().iloc[-1]
        ema21 = pd.Series(closes_w).ewm(span=21, adjust=False).mean().iloc[-1]
        ema50 = pd.Series(closes_w).ewm(span=50, adjust=False).mean().iloc[-1]
        mtf_mock = {
            "rows": [
                {"tf": "1m", "trend": "BULLISH" if closes_w[-1] >= ema9 else "BEARISH"},
                {"tf": "5m", "trend": "BULLISH" if ema9 >= ema21 else "BEARISH"},
                {"tf": "15m", "trend": "BULLISH" if ema21 >= ema50 else "BEARISH"},
                {"tf": "1h", "trend": "BULLISH" if closes_w[-1] >= ema50 else "BEARISH"},
            ]
        }

        snap = build_ai_snapshot(
            candles=window,
            smc=None,
            mtf=mtf_mock,
            spread=spread_val,
            pip_size=pip_size,
        )
        rows.append(snap)
        y_buy.append(_simulate_barrier_label(df, i, "BUY", tp_price, sl_price, horizon))
        y_sell.append(_simulate_barrier_label(df, i, "SELL", tp_price, sl_price, horizon))

    X_df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    return X_df, np.array(y_buy, dtype=int), np.array(y_sell, dtype=int)


def train_and_save(X: pd.DataFrame, y: np.ndarray, out_path: Path, label: str) -> None:
    split_idx = int(len(X) * 0.80)
    if split_idx < 50 or (len(X) - split_idx) < 10:
        raise ValueError(f"Dataset too small ({len(X)} rows) for 80/20 chronological split.")

    X_train, y_train = X.iloc[:split_idx], y[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y[split_idx:]

    model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )

    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.50).astype(int)
    acc = float((val_preds == y_val).mean())
    pos_rate = float(y_val.mean())
    print(f"[{label}] Train={len(X_train)} | Val={len(X_val)} | Val Acc={acc:.3f} | Val WinRate={pos_rate:.3f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"[{label}] Saved model -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM AI filter models for XAU/USD scalping.")
    parser.add_argument("--csv", required=True, help="Path to historical XAU/USD OHLC(V) CSV file.")
    parser.add_argument("--tp", type=float, default=25.0, help="Take-profit in pips (default: 25).")
    parser.add_argument("--sl", type=float, default=15.0, help="Stop-loss in pips (default: 15).")
    parser.add_argument("--spread", type=float, default=2.0, help="Default spread in pips if not in CSV (default: 2.0).")
    parser.add_argument("--pip-size", type=float, default=0.10, help="Pip size for XAU/USD (default: 0.10).")
    parser.add_argument("--horizon", type=int, default=24, help="Max future candles to check TP/SL (default: 24).")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.csv)
    df = _normalize_columns(raw_df)
    X_df, y_buy, y_sell = build_dataset(
        df=df,
        tp_pips=args.tp,
        sl_pips=args.sl,
        default_spread=args.spread,
        pip_size=args.pip_size,
        horizon=args.horizon,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_and_save(X_df, y_buy, BUY_MODEL_PATH, "BUY")
    train_and_save(X_df, y_sell, SELL_MODEL_PATH, "SELL")


if __name__ == "__main__":
    main()

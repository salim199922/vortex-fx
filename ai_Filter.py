"""
AI Filter Layer (LightGBM) + Spread & Execution Cost Gate for Vortex FX (XAU/USD)
=================================================================================
- Loads optional LightGBM models from models/scalp_buy_lgbm.pkl and models/scalp_sell_lgbm.pkl.
- Computes breakeven win rate after deducting spread and execution fee.
- Safe fallback: if .pkl models are not uploaded yet (or AI_FILTER_ENABLED=false),
  the bot continues running on Render and enforces the spread/cost gate without crashing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import joblib
except ImportError:  # pragma: no cover - safe fallback if joblib is not installed locally
    joblib = None  # type: ignore

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
BUY_MODEL_PATH = MODELS_DIR / "scalp_buy_lgbm.pkl"
SELL_MODEL_PATH = MODELS_DIR / "scalp_sell_lgbm.pkl"

FEATURE_NAMES: List[str] = [
    "ret_1",
    "ret_3",
    "range_pct",
    "spread_ratio",
    "vol_ratio",
    "ema_gap",
    "rsi",
    "mtf_align_score",
    "dist_to_ob",
]


def is_ai_filter_enabled() -> bool:
    raw = os.environ.get("AI_FILTER_ENABLED", "true").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _safe_load_model(path: Path) -> Optional[Any]:
    if joblib is None or not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


_MODEL_CACHE: Dict[str, Any] = {
    "BUY": None,
    "SELL": None,
    "loaded": False,
}


def get_models(force_reload: bool = False) -> Tuple[Optional[Any], Optional[Any]]:
    if force_reload or not _MODEL_CACHE["loaded"]:
        _MODEL_CACHE["BUY"] = _safe_load_model(BUY_MODEL_PATH)
        _MODEL_CACHE["SELL"] = _safe_load_model(SELL_MODEL_PATH)
        _MODEL_CACHE["loaded"] = True
    return _MODEL_CACHE["BUY"], _MODEL_CACHE["SELL"]


def _ema_series(values: List[float], period: int) -> float:
    if not values:
        return 0.0
    k = 2.0 / (period + 1)
    ema = values[0]
    for v in values[1:]:
        ema = v * k + ema * (1.0 - k)
    return ema


def _rsi_value(values: List[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        diff = values[i] - values[i - 1]
        if diff >= 0:
            gains += diff
        else:
            losses += abs(diff)
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def build_ai_snapshot(
    candles: List[Dict[str, Any]],
    smc: Optional[Dict[str, Any]] = None,
    mtf: Optional[Dict[str, Any]] = None,
    spread: float = 0.0,
    pip_size: float = 0.10,
) -> Dict[str, float]:
    """
    Extracts the 9 standardized features from Vortex FX candle/SMC/MTF dicts.
    `spread` is in pips/points; converted to price units via `pip_size` for ratio features.
    """
    if len(candles) < 5:
        return {name: 0.0 for name in FEATURE_NAMES}

    closes = [float(c["c"]) for c in candles]
    curr = candles[-1]
    c_now = float(curr["c"])
    c_1 = float(candles[-2]["c"])
    c_3 = float(candles[-4]["c"])
    h_now = float(curr["h"])
    l_now = float(curr["l"])
    o_now = float(curr["o"])

    ret_1 = (c_now - c_1) / max(1e-9, c_1)
    ret_3 = (c_now - c_3) / max(1e-9, c_3)
    candle_range = max(1e-9, h_now - l_now)
    range_pct = candle_range / max(1e-9, c_now)

    spread_price = max(0.0, float(spread)) * max(1e-9, float(pip_size))
    spread_ratio = spread_price / candle_range

    # Proxy volume (or real volume if present) relative to last 20 candles
    def _vol(bar: Dict[str, Any]) -> float:
        if "v" in bar and bar["v"]:
            return float(bar["v"])
        if "volume" in bar and bar["volume"]:
            return float(bar["volume"])
        return abs(float(bar["c"]) - float(bar["o"])) * 1.5 + max(1e-9, float(bar["h"]) - float(bar["l"])) * 0.5

    recent_vols = [_vol(b) for b in candles[-20:]]
    avg_vol = sum(recent_vols) / max(1, len(recent_vols))
    vol_ratio = _vol(curr) / max(1e-9, avg_vol)

    ema9 = _ema_series(closes, 9)
    ema21 = _ema_series(closes, 21)
    ema_gap = (ema9 - ema21) / max(1e-9, c_now)
    rsi = _rsi_value(closes, 14)

    # Signed MTF alignment score: -4.0 (all bearish) to +4.0 (all bullish)
    mtf_align_score = 0.0
    if mtf and isinstance(mtf.get("rows"), list):
        for r in mtf["rows"]:
            mtf_align_score += 1.0 if r.get("trend") == "BULLISH" else -1.0

    # Distance to nearest Order Block normalized by price
    dist_to_ob = 0.0
    if smc:
        zones = (smc.get("demand_zones") or []) + (smc.get("supply_zones") or [])
        if zones:
            nearest = min(
                zones,
                key=lambda z: abs(c_now - ((float(z["top"]) + float(z["bottom"])) / 2.0)),
            )
            ob_mid = (float(nearest["top"]) + float(nearest["bottom"])) / 2.0
            dist_to_ob = (c_now - ob_mid) / max(1e-9, c_now)

    return {
        "ret_1": round(ret_1, 6),
        "ret_3": round(ret_3, 6),
        "range_pct": round(range_pct, 6),
        "spread_ratio": round(spread_ratio, 6),
        "vol_ratio": round(vol_ratio, 6),
        "ema_gap": round(ema_gap, 6),
        "rsi": round(rsi, 4),
        "mtf_align_score": round(mtf_align_score, 4),
        "dist_to_ob": round(dist_to_ob, 6),
    }


def _predict_win_prob(model: Any, snap: Dict[str, float]) -> Optional[float]:
    if model is None:
        return None
    row = [float(snap.get(feat, 0.0)) for feat in FEATURE_NAMES]
    X = np.array([row], dtype=float) if np is not None else [row]
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            return float(probs[0][1])
        pred = model.predict(X)
        return float(pred[0])
    except Exception:
        return None


def ai_confirms_signal(
    side: str,
    snap: Dict[str, float],
    spread: float,
    fee: float,
    tp: float,
    sl: float,
    margin: float = 0.05,
) -> Tuple[bool, Optional[float], str]:
    """
    Execution Cost Gate + LightGBM AI Filter.

    Returns
    -------
    (approved, prob_win, note)
    - approved : True if trade passes cost gate (and AI threshold if model is loaded).
    - prob_win : Predicted win probability in [0.0, 1.0], or None in fallback mode.
    - note     : Human-readable explanation in Arabic for chart/trade logs.
    """
    side_u = str(side).upper()
    if side_u not in ("BUY", "SELL"):
        return False, None, "اتجاه صفقة غير صالح لفلتر الذكاء الاصطناعي"

    # 1) Mandatory Spread & Execution Cost Gate
    total_cost = max(0.0, float(spread)) + max(0.0, float(fee))
    net_win = float(tp) - total_cost
    if net_win <= 0:
        return (
            False,
            None,
            f"مرفوضة من بوابة التكلفة: السبريد والعمولة ({total_cost:.2f}) >= الهدف ({float(tp):.2f})",
        )

    breakeven = float(sl) / (net_win + float(sl))
    required_prob = breakeven + float(margin)

    # 2) Optional AI_FILTER_ENABLED env switch
    if not is_ai_filter_enabled():
        return (
            True,
            None,
            f"فلتر AI متوقف (AI_FILTER_ENABLED=false) — بوابة التكلفة OK (نقطة التعادل {breakeven * 100:.1f}%)",
        )

    # 3) Load LightGBM model (safe fallback if .pkl is missing)
    buy_model, sell_model = get_models()
    model = buy_model if side_u == "BUY" else sell_model

    if model is None:
        return (
            True,
            None,
            f"نموذج AI غير مرفوع بعد — بوابة السبريد والتكلفة OK (التعادل {breakeven * 100:.1f}%)",
        )

    prob_win = _predict_win_prob(model, snap)
    if prob_win is None:
        return (
            True,
            None,
            "تعذر قراءة احتمال نموذج AI — تم الاعتماد على بوابة السبريد والتكلفة فقط",
        )

    approved = prob_win >= required_prob
    status_txt = "مقبولة" if approved else "مرفوضة"
    note = (
        f"AI ({status_txt}): احتمال {prob_win * 100:.1f}% "
        f"(المطلوب ≥ {required_prob * 100:.1f}% | التعادل {breakeven * 100:.1f}%)"
    )
    return approved, round(prob_win, 4), note

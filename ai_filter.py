"""
Pure-Python AI Filter Layer + Spread & Execution Cost Gate for Vortex FX (XAU/USD)
=================================================================================
- Zero external dependencies (Pure Python 3.8+ standard library).
- Primary model: models/ai_filter.json (Pure-Python Logistic Regression with Z-score
  standardization, trained directly from closed_positions or uploaded as .json).
- Optional support for .pkl / .txt / .joblib if lightgbm/joblib are installed.
- Computes breakeven win rate after deducting spread and execution fee.
- Safe fallback: if no model is uploaded/trained yet (or AI_FILTER_ENABLED=false),
  the bot continues running on Render and enforces the spread/cost gate without crashing.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None  # type: ignore

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None  # type: ignore


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
JSON_MODEL_PATH = MODELS_DIR / "ai_filter.json"
UNIFIED_JOBLIB_PATH = MODELS_DIR / "ai_filter.joblib"
BUY_MODEL_PATH = MODELS_DIR / "scalp_buy_lgbm.pkl"
SELL_MODEL_PATH = MODELS_DIR / "scalp_sell_lgbm.pkl"

MIN_TRAIN_TRADES = 30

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

TRADE_FEATURE_NAMES: List[str] = [
    "rsi",
    "confirmations",
    "signal_side",
    "spread",
    "htf_trend",
]


def is_ai_filter_enabled() -> bool:
    raw = os.environ.get("AI_FILTER_ENABLED", "true").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _sigmoid(z: float) -> float:
    z_clamped = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z_clamped))


def _safe_load_json_model(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "weights" in data and "bias" in data:
            return data
    except Exception:
        pass
    return None


def _safe_load_binary_model(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    if lgb is not None:
        try:
            return lgb.Booster(model_file=str(path))
        except Exception:
            pass
    return None


_MODEL_CACHE: Dict[str, Any] = {
    "JSON": None,
    "UNIFIED": None,
    "BUY": None,
    "SELL": None,
    "META": {},
    "loaded": False,
}


def reload_models() -> Dict[str, Any]:
    """Reloads models from disk into memory immediately without server restart."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    json_model = _safe_load_json_model(JSON_MODEL_PATH)
    meta: Dict[str, Any] = {}
    if json_model is not None:
        meta = dict(json_model.get("meta") or {})

    unified_obj = _safe_load_binary_model(UNIFIED_JOBLIB_PATH)
    unified_model = unified_obj
    if isinstance(unified_obj, dict) and "model" in unified_obj:
        unified_model = unified_obj["model"]
        if not meta:
            meta = dict(unified_obj.get("meta") or {})

    _MODEL_CACHE["JSON"] = json_model
    _MODEL_CACHE["UNIFIED"] = unified_model
    _MODEL_CACHE["META"] = meta
    _MODEL_CACHE["BUY"] = _safe_load_binary_model(BUY_MODEL_PATH)
    _MODEL_CACHE["SELL"] = _safe_load_binary_model(SELL_MODEL_PATH)
    _MODEL_CACHE["loaded"] = True
    return get_ai_status()


def get_models(force_reload: bool = False) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    if force_reload or not _MODEL_CACHE["loaded"]:
        reload_models()
    return _MODEL_CACHE["JSON"], _MODEL_CACHE["UNIFIED"], _MODEL_CACHE["BUY"], _MODEL_CACHE["SELL"]


def get_ai_status() -> Dict[str, Any]:
    if not _MODEL_CACHE["loaded"]:
        reload_models()
    has_json = _MODEL_CACHE["JSON"] is not None
    has_uni = _MODEL_CACHE["UNIFIED"] is not None
    has_dir = (_MODEL_CACHE["BUY"] is not None) or (_MODEL_CACHE["SELL"] is not None)
    loaded = has_json or has_uni or has_dir
    meta = dict(_MODEL_CACHE.get("META") or {})
    return {
        "enabled": is_ai_filter_enabled(),
        "model_loaded": loaded,
        "status_text": "مفعّل" if (loaded and is_ai_filter_enabled()) else ("مرفوع (معطّل مؤقتاً)" if loaded else "غير مرفوع - وضع الأمان"),
        "trained_trades": int(meta.get("trained_trades", 0)),
        "trained_at": meta.get("trained_at", ""),
        "val_accuracy": meta.get("val_accuracy", None),
        "source": meta.get("source", "json" if has_json else ("unified" if has_uni else ("directional" if has_dir else "none"))),
    }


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
    side: str = "BUY",
    confirmations: int = 0,
    htf_trend_label: str = "متذبذب",
) -> Dict[str, float]:
    """Extracts standardized features for both the 5-feature JSON model and 9-feature external model."""
    if len(candles) < 5:
        base = {name: 0.0 for name in FEATURE_NAMES}
        base.update({"confirmations": float(confirmations), "signal_side": 1.0 if side == "BUY" else 0.0, "spread": float(spread), "htf_trend": 0.0})
        return base

    closes = [float(c["c"]) for c in candles]
    curr = candles[-1]
    c_now = float(curr["c"])
    c_1 = float(candles[-2]["c"])
    c_3 = float(candles[-4]["c"])
    h_now = float(curr["h"])
    l_now = float(curr["l"])

    ret_1 = (c_now - c_1) / max(1e-9, c_1)
    ret_3 = (c_now - c_3) / max(1e-9, c_3)
    candle_range = max(1e-9, h_now - l_now)
    range_pct = candle_range / max(1e-9, c_now)

    spread_price = max(0.0, float(spread)) * max(1e-9, float(pip_size))
    spread_ratio = spread_price / candle_range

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

    mtf_align_score = 0.0
    if mtf and isinstance(mtf.get("rows"), list):
        for r in mtf["rows"]:
            mtf_align_score += 1.0 if r.get("trend") == "BULLISH" else -1.0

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

    htf_num = 1.0 if htf_trend_label in ("صاعد", "BULLISH") else (-1.0 if htf_trend_label in ("هابط", "BEARISH") else 0.0)
    conf_val = float(confirmations) if confirmations > 0 else abs(mtf_align_score)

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
        "confirmations": round(conf_val, 2),
        "signal_side": 1.0 if str(side).upper() == "BUY" else 0.0,
        "spread": round(float(spread), 3),
        "htf_trend": htf_num,
    }


def _predict_json_model(model: Dict[str, Any], snap: Dict[str, float]) -> Optional[float]:
    try:
        feats = model.get("features") or TRADE_FEATURE_NAMES
        means = model.get("means") or [0.0] * len(feats)
        stds = model.get("stds") or [1.0] * len(feats)
        weights = model.get("weights") or [0.0] * len(feats)
        bias = float(model.get("bias", 0.0))

        z = bias
        for j, fname in enumerate(feats):
            x_val = float(snap.get(fname, 0.0))
            m_val = float(means[j]) if j < len(means) else 0.0
            s_val = float(stds[j]) if j < len(stds) else 1.0
            if abs(s_val) < 1e-9:
                s_val = 1.0
            w_val = float(weights[j]) if j < len(weights) else 0.0
            z += w_val * ((x_val - m_val) / s_val)
        return _sigmoid(z)
    except Exception:
        return None


def _predict_binary_model(model: Any, snap: Dict[str, float]) -> Optional[float]:
    if model is None:
        return None
    n_feat = None
    if hasattr(model, "n_features_in_"):
        n_feat = int(model.n_features_in_)
    elif hasattr(model, "num_feature"):
        try:
            n_feat = int(model.num_feature())
        except Exception:
            n_feat = None

    cols = TRADE_FEATURE_NAMES if n_feat == len(TRADE_FEATURE_NAMES) else FEATURE_NAMES
    row = [[float(snap.get(feat, 0.0)) for feat in cols]]
    try:
        if hasattr(model, "predict_proba"):
            return float(model.predict_proba(row)[0][1])
        val = float(model.predict(row)[0])
        return max(0.0, min(1.0, val))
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
    min_threshold: float = 0.50,
) -> Tuple[bool, Optional[float], str]:
    """Execution Cost Gate + Pure-Python AI Filter."""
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
    required_prob = max(breakeven + float(margin), float(min_threshold))

    # 2) Optional AI_FILTER_ENABLED env switch
    if not is_ai_filter_enabled():
        return (
            True,
            None,
            f"فلتر AI متوقف (AI_FILTER_ENABLED=false) — بوابة التكلفة OK (نقطة التعادل {breakeven * 100:.1f}%)",
        )

    # 3) Predict using Pure-Python JSON model first, then optional binary models
    json_model, unified_model, buy_model, sell_model = get_models()
    prob_win: Optional[float] = None
    if json_model is not None:
        prob_win = _predict_json_model(json_model, snap)
    elif unified_model is not None:
        prob_win = _predict_binary_model(unified_model, snap)
    else:
        dir_model = buy_model if side_u == "BUY" else sell_model
        if dir_model is not None:
            prob_win = _predict_binary_model(dir_model, snap)

    if json_model is None and unified_model is None and buy_model is None and sell_model is None:
        return (
            True,
            None,
            f"نموذج AI غير مرفوع بعد — بوابة السبريد والتكلفة OK (التعادل {breakeven * 100:.1f}%)",
        )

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


def _extract_features_from_closed_trade(pos: Dict[str, Any]) -> List[float]:
    stored = pos.get("ai_features")
    if isinstance(stored, dict):
        return [float(stored.get(k, 0.0)) for k in TRADE_FEATURE_NAMES]

    reason = str(pos.get("entry_reason") or "")
    rsi_m = re.search(r"RSI\s*([0-9]+(?:\.[0-9]+)?)", reason, re.IGNORECASE)
    rsi_val = float(rsi_m.group(1)) if rsi_m else 50.0

    conf_m = re.search(r"(\d+)\s*/\s*8", reason)
    conf_val = float(conf_m.group(1)) if conf_m else 4.0

    side_val = 1.0 if str(pos.get("side", "BUY")).upper() == "BUY" else 0.0

    spread_val = pos.get("spread_pips")
    if spread_val is None:
        sp_m = re.search(r"السبريد:\s*([0-9]+(?:\.[0-9]+)?)", reason)
        spread_val = float(sp_m.group(1)) if sp_m else 2.0

    htf_val = 1.0 if ("صاعد" in reason or "BULLISH" in reason) else (-1.0 if ("هابط" in reason or "BEARISH" in reason) else 0.0)
    return [rsi_val, conf_val, side_val, float(spread_val), htf_val]


def train_from_closed_positions(closed_positions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pure-Python Logistic Regression with Z-score feature standardization.
    Requires at least 30 closed trades, trains chronologically (80/20), saves
    models/ai_filter.json, and reloads it into memory immediately.
    """
    total = len(closed_positions)
    if total < MIN_TRAIN_TRADES:
        return {
            "error": f"عدد الصفقات المغلقة الحالي ({total}) غير كافٍ للتدريب؛ المطلوب {MIN_TRAIN_TRADES} صفقة على الأقل.",
            "available_trades": total,
            "required_trades": MIN_TRAIN_TRADES,
        }

    X_raw: List[List[float]] = []
    y_raw: List[int] = []
    for pos in reversed(closed_positions):  # chronological order
        X_raw.append(_extract_features_from_closed_trade(pos))
        y_raw.append(1 if float(pos.get("pnl", 0.0)) > 0 else 0)

    if len(set(y_raw)) < 2:
        return {
            "error": "الصفقات المغلقة كلها من فئة واحدة (كلها ربح أو كلها خسارة)؛ يحتاج النموذج إلى صفقات رابحة وخاسرة معاً للتدريب.",
            "available_trades": total,
            "required_trades": MIN_TRAIN_TRADES,
        }

    split_idx = max(1, int(len(X_raw) * 0.80))
    X_train, y_train = X_raw[:split_idx], y_raw[:split_idx]
    X_val, y_val = X_raw[split_idx:], y_raw[split_idx:]

    n_feat = len(TRADE_FEATURE_NAMES)
    n_train = len(X_train)

    # Z-score standardization stats computed strictly on training split
    means: List[float] = []
    stds: List[float] = []
    for j in range(n_feat):
        col = [row[j] for row in X_train]
        m = sum(col) / n_train
        var = sum((v - m) ** 2 for v in col) / max(1, n_train)
        s = math.sqrt(var)
        means.append(round(m, 6))
        stds.append(round(s if s >= 1e-6 else 1.0, 6))

    X_train_std = [[(row[j] - means[j]) / stds[j] for j in range(n_feat)] for row in X_train]
    X_val_std = [[(row[j] - means[j]) / stds[j] for j in range(n_feat)] for row in X_val]

    # Gradient descent for L2-regularized Logistic Regression
    weights = [0.0] * n_feat
    pos_cnt = sum(y_train)
    neg_cnt = n_train - pos_cnt
    bias = math.log((pos_cnt + 1.0) / (neg_cnt + 1.0))

    lr = 0.08
    l2_reg = 0.01
    epochs = 400
    for _ in range(epochs):
        grad_w = [0.0] * n_feat
        grad_b = 0.0
        for row, target in zip(X_train_std, y_train):
            z = bias + sum(weights[j] * row[j] for j in range(n_feat))
            pred = _sigmoid(z)
            err = pred - target
            grad_b += err
            for j in range(n_feat):
                grad_w[j] += err * row[j]
        bias -= lr * (grad_b / n_train)
        for j in range(n_feat):
            weights[j] -= lr * ((grad_w[j] / n_train) + l2_reg * weights[j])

    val_acc = 0.0
    if X_val_std:
        correct = 0
        for row, target in zip(X_val_std, y_val):
            z = bias + sum(weights[j] * row[j] for j in range(n_feat))
            pred_cls = 1 if _sigmoid(z) >= 0.50 else 0
            if pred_cls == target:
                correct += 1
        val_acc = correct / len(X_val_std)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "type": "pure_logistic_v1",
        "features": TRADE_FEATURE_NAMES,
        "means": means,
        "stds": stds,
        "weights": [round(w, 6) for w in weights],
        "bias": round(bias, 6),
        "meta": {
            "trained_trades": total,
            "val_accuracy": round(val_acc, 4),
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "source": "pure_python_closed_trades",
        },
    }
    JSON_MODEL_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    status = reload_models()
    return {"status": "trained", "ai_status": status, "val_accuracy": round(val_acc, 4)}


def save_uploaded_model(filename: str, raw_bytes: bytes) -> Dict[str, Any]:
    """Saves an uploaded .json (Pure Python), or optional .pkl/.txt/.joblib model, and reloads it."""
    ext = Path(filename).suffix.lower()
    if ext not in (".json", ".joblib", ".pkl", ".txt"):
        return {"error": "صيغة الملف غير مدعومة. الصيغ المقبولة: .json أو .pkl أو .txt أو .joblib"}
    if not raw_bytes:
        return {"error": "الملف المرفوع فارغ"}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if ext == ".json":
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {"error": f"ملف JSON غير صالح: {str(exc)[:60]}"}
        if not isinstance(data, dict) or "weights" not in data or "bias" not in data:
            return {"error": "ملف JSON لا يحتوي على معاملات النموذج المطلوبة (weights / bias)"}
        data.setdefault("meta", {})
        data["meta"].setdefault("trained_at", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
        data["meta"]["source"] = f"uploaded:{Path(filename).name}"
        JSON_MODEL_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        status = reload_models()
        return {"status": "uploaded", "ai_status": status}

    # Optional binary fallback if joblib/lightgbm exist on the server
    if joblib is None:
        return {"error": "السيرفر يعمل بوضع Pure Python الخفيف؛ ارفع ملف .json أو درّب النموذج مباشرة من الزر."}

    tmp_path = MODELS_DIR / f"_upload_tmp{ext}"
    tmp_path.write_bytes(raw_bytes)
    try:
        if ext == ".txt":
            if lgb is None:
                return {"error": "مكتبة lightgbm غير مثبتة لقراءة ملف .txt؛ استخدم التدريب المباشر أو ملف .json."}
            loaded_model = lgb.Booster(model_file=str(tmp_path))
        else:
            loaded_model = joblib.load(tmp_path)
    except Exception as exc:
        return {"error": f"تعذر قراءة ملف النموذج: {str(exc)[:80]}"}
    finally:
        tmp_path.unlink(missing_ok=True)

    meta = {
        "trained_trades": 0,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": f"uploaded:{Path(filename).name}",
    }
    if isinstance(loaded_model, dict) and "model" in loaded_model:
        joblib.dump(loaded_model, UNIFIED_JOBLIB_PATH)
    else:
        joblib.dump({"model": loaded_model, "meta": meta}, UNIFIED_JOBLIB_PATH)

    status = reload_models()
    return {"status": "uploaded", "ai_status": status}
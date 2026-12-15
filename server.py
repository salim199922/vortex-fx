#!/usr/bin/env python3
"""
Vortex FX Pro Cloud Server (Real Market OHLC + User-Controlled 24/7 Bot)
========================================================================
Zero external dependencies (Python 3.8+ standard library).
- Fetches real live OHLC candles and market prices from Yahoo Finance.
- Bot starts OFF by default and only trades user-selected symbols, lot size,
  stop-loss, take-profit, and max daily loss limit.
- Streams real-time updates via Server-Sent Events (/api/stream).
"""

from __future__ import annotations

import base64
import json
import os
import re
import random
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import urllib.request
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from ai_filter import MIN_TRAIN_TRADES, ai_confirms_signal, build_ai_snapshot, get_ai_status, reload_models, save_uploaded_model, train_from_closed_positions


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATE_FILE = BASE_DIR / "cloud_bot_state.json"

GIST_ID = os.environ.get("GIST_ID", "").strip()
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
GIST_FILENAME = "vortex_fx_cloud_state.json"

PERSIST_KEYS = (
    "initial_balance",
    "demo_balance",
    "daily_pnl",
    "bot_enabled",
    "bot_stop_reason",
    "active_pair",
    "active_timeframe",
    "bot_config",
    "active_strategy_id",
    "strategies",
    "deleted_strategy_ids",
    "mt5_config",
    "next_trade_id",
    "open_positions",
    "closed_positions",
)


def extract_persist_payload(state: Dict[str, Any]) -> Dict[str, Any]:
    return {k: state[k] for k in PERSIST_KEYS if k in state}


def load_state_from_gist() -> Optional[Dict[str, Any]]:
    if not (GIST_ID and GITHUB_TOKEN):
        return None
    url = f"https://api.github.com/gists/{GIST_ID}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "VortexFX-Cloud/2.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        files = data.get("files") or {}
        f_obj = files.get(GIST_FILENAME)
        if not f_obj:
            return None
        content = f_obj.get("content")
        if not content and f_obj.get("raw_url"):
            r2 = urllib.request.Request(f_obj["raw_url"], headers={"User-Agent": "VortexFX-Cloud/2.0"})
            with urllib.request.urlopen(r2, timeout=6.0) as resp2:
                content = resp2.read().decode("utf-8")
        return json.loads(content) if content else None
    except Exception:
        return None


def save_state_to_gist(payload: Dict[str, Any]) -> Tuple[bool, str]:
    if not (GIST_ID and GITHUB_TOKEN):
        return False, "غير مفعّل (أضف GIST_ID و GITHUB_TOKEN في Render)"
    url = f"https://api.github.com/gists/{GIST_ID}"
    body = json.dumps(
        {"files": {GIST_FILENAME: {"content": json.dumps(payload, ensure_ascii=False, indent=2)}}},
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "VortexFX-Cloud/2.0",
        },
        method="PATCH",
    )
    try:
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            return (200 <= resp.status < 300), f"محفوظ سحابياً ({datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC)"
    except Exception as exc:
        return False, f"تعذر الحفظ السحابي: {str(exc)[:50]}"


TIMEFRAMES = ["1M", "5M", "15M", "1H", "4H", "1D"]

ASSETS_CONFIG: Dict[str, Dict[str, Any]] = {
    "XAU/USD": {
        "name": "الذهب / الدولار",
        "yahoo": "XAUUSD=X",
        "yahoo_alt": "GC=F",
        "fallback_price": 3774.28,
        "volatility": 1.40,
        "pip_size": 0.10,
        "pip_value_per_lot": 10.0,
        "decimals": 2,
    },
    "BTC/USD": {
        "name": "بيتكوين / الدولار",
        "yahoo": "BTC-USD",
        "yahoo_alt": "BTC-USD",
        "fallback_price": 47497.58,
        "volatility": 35.0,
        "pip_size": 10.0,
        "pip_value_per_lot": 10.0,
        "decimals": 2,
    },
    "EUR/USD": {
        "name": "اليورو / الدولار",
        "yahoo": "EURUSD=X",
        "yahoo_alt": "EURUSD=X",
        "fallback_price": 1.08688,
        "volatility": 0.00030,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "decimals": 5,
    },
    "GBP/USD": {
        "name": "الجنيه / الدولار",
        "yahoo": "GBPUSD=X",
        "yahoo_alt": "GBPUSD=X",
        "fallback_price": 1.30182,
        "volatility": 0.00038,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "decimals": 5,
    },
    "USD/JPY": {
        "name": "الدولار / الين",
        "yahoo": "USDJPY=X",
        "yahoo_alt": "USDJPY=X",
        "fallback_price": 160.760,
        "volatility": 0.040,
        "pip_size": 0.01,
        "pip_value_per_lot": 6.22,
        "decimals": 3,
    },
    "USD/CHF": {
        "name": "الدولار / الفرنك",
        "yahoo": "USDCHF=X",
        "yahoo_alt": "USDCHF=X",
        "fallback_price": 0.85552,
        "volatility": 0.00028,
        "pip_size": 0.0001,
        "pip_value_per_lot": 11.69,
        "decimals": 5,
    },
    "AUD/USD": {
        "name": "الأسترالي / الدولار",
        "yahoo": "AUDUSD=X",
        "yahoo_alt": "AUDUSD=X",
        "fallback_price": 0.65830,
        "volatility": 0.00025,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "decimals": 5,
    },
    "USD/CAD": {
        "name": "الدولار / الكندي",
        "yahoo": "USDCAD=X",
        "yahoo_alt": "USDCAD=X",
        "fallback_price": 1.42465,
        "volatility": 0.00030,
        "pip_size": 0.0001,
        "pip_value_per_lot": 7.02,
        "decimals": 5,
    },
}

TF_TO_YAHOO: Dict[str, Tuple[str, str]] = {
    "1M": ("1m", "1d"),
    "5M": ("5m", "5d"),
    "15M": ("15m", "5d"),
    "1H": ("1h", "1mo"),
    "4H": ("1h", "3mo"),
    "1D": ("1d", "6mo"),
}


def compute_ema(prices: List[float], period: int) -> float:
    if not prices:
        return 0.0
    k = 2.0 / (period + 1)
    ema = prices[0]
    for p in prices[1:]:
        ema = p * k + ema * (1.0 - k)
    return ema


def compute_rsi(prices: List[float], period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        diff = prices[i] - prices[i - 1]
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



def compute_sma(prices: List[float], period: int) -> float:
    if not prices:
        return 0.0
    sub = prices[-period:]
    return sum(sub) / len(sub)


def compute_macd(prices: List[float], fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float, float, float]:
    if len(prices) < slow + signal:
        return 0.0, 0.0, 0.0, 0.0
    macd_series: List[float] = []
    for i in range(slow, len(prices) + 1):
        sub = prices[:i]
        macd_series.append(compute_ema(sub, fast) - compute_ema(sub, slow))
    if len(macd_series) < 2:
        return 0.0, 0.0, 0.0, 0.0
    sig_curr = compute_ema(macd_series, signal)
    sig_prev = compute_ema(macd_series[:-1], signal)
    return macd_series[-1], sig_curr, macd_series[-2], sig_prev


def compute_bollinger(prices: List[float], period: int = 20, mult: float = 2.0) -> Tuple[float, float, float]:
    if len(prices) < period:
        p_last = prices[-1] if prices else 0.0
        return p_last, p_last, p_last
    sub = prices[-period:]
    mid = sum(sub) / period
    var = sum((x - mid) ** 2 for x in sub) / period
    std = var ** 0.5
    return mid + mult * std, mid, mid - mult * std


def compute_stochastic(candles: List[Dict[str, Any]], period: int = 14) -> Tuple[float, float]:
    if len(candles) < period + 1:
        return 50.0, 50.0
    def _k(slice_c: List[Dict[str, Any]]) -> float:
        hi = max(c["h"] for c in slice_c)
        lo = min(c["l"] for c in slice_c)
        if hi == lo:
            return 50.0
        return ((slice_c[-1]["c"] - lo) / (hi - lo)) * 100.0
    return _k(candles[-period:]), _k(candles[-period - 1 : -1])



def compute_smc_and_vp(candles: List[Dict[str, Any]], decimals: int) -> Dict[str, Any]:
    if len(candles) < 20:
        last_c = candles[-1]["c"] if candles else 0.0
        return {
            "poc": last_c, "vah": last_c, "val": last_c,
            "eq": last_c, "premium_high": last_c, "discount_low": last_c,
            "demand_zones": [], "supply_zones": [],
            "bos": [], "buyside_liq": last_c, "sellside_liq": last_c,
            "summary": {"signal": "NEUTRAL", "score": 4, "total": 8, "pct": 50, "long_pct": 50, "short_pct": 50},
        }

    recent = candles[-80:]
    hi_all = max(c["h"] for c in recent)
    lo_all = min(c["l"] for c in recent)
    span = max(1e-9, hi_all - lo_all)

    # Volume Profile (28 price bins)
    bins = 28
    vol_bins = [0.0] * bins
    bin_h = span / bins
    for c in recent:
        body = abs(c["c"] - c["o"])
        rng = max(1e-9, c["h"] - c["l"])
        proxy_vol = body * 1.5 + rng * 0.5
        b_lo = max(0, min(bins - 1, int((c["l"] - lo_all) / bin_h)))
        b_hi = max(0, min(bins - 1, int((c["h"] - lo_all) / bin_h)))
        share = proxy_vol / max(1, (b_hi - b_lo + 1))
        for b in range(b_lo, b_hi + 1):
            vol_bins[b] += share

    poc_idx = max(range(bins), key=lambda i: vol_bins[i])
    poc = round(lo_all + (poc_idx + 0.5) * bin_h, decimals)

    total_vol = sum(vol_bins) or 1.0
    target_vol = total_vol * 0.70
    acc_vol = vol_bins[poc_idx]
    lo_idx = poc_idx
    hi_idx = poc_idx
    while acc_vol < target_vol and (lo_idx > 0 or hi_idx < bins - 1):
        up_v = vol_bins[hi_idx + 1] if hi_idx + 1 < bins else -1.0
        dn_v = vol_bins[lo_idx - 1] if lo_idx - 1 >= 0 else -1.0
        if up_v >= dn_v and hi_idx + 1 < bins:
            hi_idx += 1
            acc_vol += vol_bins[hi_idx]
        elif lo_idx - 1 >= 0:
            lo_idx -= 1
            acc_vol += vol_bins[lo_idx]
        else:
            break
    vah = round(lo_all + (hi_idx + 1) * bin_h, decimals)
    val = round(lo_all + lo_idx * bin_h, decimals)

    # Premium / Discount / EQ (last 50 candles)
    sw = candles[-50:]
    prem_hi = round(max(c["h"] for c in sw), decimals)
    disc_lo = round(min(c["l"] for c in sw), decimals)
    eq = round((prem_hi + disc_lo) / 2.0, decimals)

    # Order Blocks (Demand / +OB & Supply / -OB)
    bodies = [abs(c["c"] - c["o"]) for c in recent]
    avg_body = (sum(bodies) / len(bodies)) if bodies else 1e-6
    demand_zones: List[Dict[str, Any]] = []
    supply_zones: List[Dict[str, Any]] = []
    n_rec = len(recent)
    for i in range(2, n_rec - 1):
        c0 = recent[i]
        c1 = recent[i + 1]
        b1 = abs(c1["c"] - c1["o"])
        if c0["c"] < c0["o"] and c1["c"] > c1["o"] and b1 > avg_body * 1.15 and c1["c"] > c0["h"]:
            demand_zones.append({"top": round(c0["h"], decimals), "bottom": round(c0["l"], decimals), "idx": n_rec - 1 - i})
        elif c0["c"] > c0["o"] and c1["c"] < c1["o"] and b1 > avg_body * 1.15 and c1["c"] < c0["l"]:
            supply_zones.append({"top": round(c0["h"], decimals), "bottom": round(c0["l"], decimals), "idx": n_rec - 1 - i})
    demand_zones = demand_zones[-2:]
    supply_zones = supply_zones[-2:]

    # Swing Highs / Lows for BOS & Liquidity
    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []
    for i in range(2, n_rec - 2):
        if recent[i]["h"] >= recent[i - 1]["h"] and recent[i]["h"] >= recent[i - 2]["h"] and recent[i]["h"] >= recent[i + 1]["h"] and recent[i]["h"] >= recent[i + 2]["h"]:
            swing_highs.append((i, recent[i]["h"]))
        if recent[i]["l"] <= recent[i - 1]["l"] and recent[i]["l"] <= recent[i - 2]["l"] and recent[i]["l"] <= recent[i + 1]["l"] and recent[i]["l"] <= recent[i + 2]["l"]:
            swing_lows.append((i, recent[i]["l"]))

    bos_list: List[Dict[str, Any]] = []
    if swing_highs:
        sh_i, sh_p = swing_highs[-1]
        for j in range(sh_i + 1, n_rec):
            if recent[j]["c"] > sh_p:
                bos_list.append({"dir": "BULL", "price": round(sh_p, decimals), "ago": n_rec - 1 - j})
                break
    if swing_lows:
        sl_i, sl_p = swing_lows[-1]
        for j in range(sl_i + 1, n_rec):
            if recent[j]["c"] < sl_p:
                bos_list.append({"dir": "BEAR", "price": round(sl_p, decimals), "ago": n_rec - 1 - j})
                break

    buyside_liq = round(swing_highs[-1][1], decimals) if swing_highs else prem_hi
    sellside_liq = round(swing_lows[-1][1], decimals) if swing_lows else disc_lo

    # Summary Confluence (8 factors)
    closes = [c["c"] for c in candles]
    price = closes[-1]
    ema9 = compute_ema(closes, 9)
    ema21 = compute_ema(closes, 21)
    rsi = compute_rsi(closes, 14)
    piv = calc_pivot_levels(candles, decimals).get("pivot", eq)

    bull = 0
    if price >= ema9: bull += 1
    if ema9 >= ema21: bull += 1
    if rsi >= 50.0: bull += 1
    if price >= poc: bull += 1
    if price <= eq: bull += 1  # Discount is favorable for BUY
    if any(b["dir"] == "BULL" for b in bos_list): bull += 1
    if demand_zones and price >= demand_zones[-1]["bottom"]: bull += 1
    if price >= piv: bull += 1

    bear = 8 - bull
    if bull >= 5:
        sig = "BUY"
        score = bull
    elif bear >= 5:
        sig = "SELL"
        score = bear
    else:
        sig = "NEUTRAL"
        score = max(bull, bear)

    return {
        "poc": poc,
        "vah": vah,
        "val": val,
        "eq": eq,
        "premium_high": prem_hi,
        "discount_low": disc_lo,
        "demand_zones": demand_zones,
        "supply_zones": supply_zones,
        "bos": bos_list,
        "buyside_liq": buyside_liq,
        "sellside_liq": sellside_liq,
        "summary": {
            "signal": sig,
            "score": score,
            "total": 8,
            "pct": int(round((score / 8.0) * 100)),
            "long_pct": int(round((bull / 8.0) * 100)),
            "short_pct": 100 - int(round((bull / 8.0) * 100)),
        },
    }


def compute_mtf_matrix(candles: List[Dict[str, Any]]) -> Dict[str, Any]:
    closes = [c["c"] for c in candles]
    if len(closes) < 20:
        return {
            "rows": [
                {"tf": "1m", "trend": "BULLISH", "rsi": 50},
                {"tf": "5m", "trend": "BULLISH", "rsi": 50},
                {"tf": "15m", "trend": "BULLISH", "rsi": 50},
                {"tf": "1h", "trend": "BULLISH", "rsi": 50},
            ],
            "align_dir": "MIXED",
            "align_count": "2/4",
        }
    def _row(tf_label: str, slice_closes: List[float], fast: int, slow: int) -> Dict[str, Any]:
        e_f = compute_ema(slice_closes, fast)
        e_s = compute_ema(slice_closes, slow)
        r = int(round(compute_rsi(slice_closes, min(14, max(5, len(slice_closes) // 2)))))
        return {"tf": tf_label, "trend": "BULLISH" if e_f >= e_s else "BEARISH", "rsi": r}

    rows = [
        _row("1m", closes[-24:], 5, 13),
        _row("5m", closes[-40:], 9, 21),
        _row("15m", closes[-70:], 12, 26),
        _row("1h", closes, 20, 50),
    ]
    bull_cnt = sum(1 for r in rows if r["trend"] == "BULLISH")
    bear_cnt = 4 - bull_cnt
    if bull_cnt >= 3:
        align_dir = "BUY"
        align_count = f"{bull_cnt}/4"
    elif bear_cnt >= 3:
        align_dir = "SELL"
        align_count = f"{bear_cnt}/4"
    else:
        align_dir = "MIXED"
        align_count = f"{max(bull_cnt, bear_cnt)}/4"
    return {"rows": rows, "align_dir": align_dir, "align_count": align_count}


def calc_pivot_levels(candles: List[Dict[str, Any]], decimals: int) -> Dict[str, float]:
    if not candles:
        return {"r2": 0.0, "r1": 0.0, "pivot": 0.0, "s1": 0.0, "s2": 0.0}
    recent = candles[-24:]
    high = max(c["h"] for c in recent)
    low = min(c["l"] for c in recent)
    close = recent[-1]["c"]
    pivot = (high + low + close) / 3.0
    r1 = (2.0 * pivot) - low
    s1 = (2.0 * pivot) - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    return {
        "r2": round(r2, decimals),
        "r1": round(r1, decimals),
        "pivot": round(pivot, decimals),
        "s1": round(s1, decimals),
        "s2": round(s2, decimals),
    }


def classify_trend(closes: List[float]) -> str:
    if len(closes) < 22:
        return "متذبذب"
    ema9 = compute_ema(closes, 9)
    ema21 = compute_ema(closes, 21)
    diff_pct = abs(ema9 - ema21) / max(1e-9, ema21) * 100.0
    if diff_pct < 0.03:
        return "متذبذب"
    return "صاعد" if ema9 > ema21 else "هابط"


def fetch_yahoo_candles(ticker: str, interval: str, range_str: str, decimals: int, resample_4h: bool = False) -> Optional[Tuple[List[Dict[str, Any]], float, float]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval={interval}&range={range_str}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; VortexFX/2.0)",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        result = data["chart"]["result"][0]
        meta = result.get("meta", {})
        timestamps = result.get("timestamp") or []
        quote = result["indicators"]["quote"][0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []

        raw: List[Dict[str, Any]] = []
        for ts, o, h, l, c in zip(timestamps, opens, highs, lows, closes):
            if None in (o, h, l, c):
                continue
            raw.append(
                {
                    "t": int(ts),
                    "o": round(float(o), decimals),
                    "h": round(float(h), decimals),
                    "l": round(float(l), decimals),
                    "c": round(float(c), decimals),
                }
            )
        if not raw:
            return None

        if resample_4h:
            grouped: List[Dict[str, Any]] = []
            for i in range(0, len(raw), 4):
                chunk = raw[i : i + 4]
                grouped.append(
                    {
                        "t": chunk[0]["t"],
                        "o": chunk[0]["o"],
                        "h": max(x["h"] for x in chunk),
                        "l": min(x["l"] for x in chunk),
                        "c": chunk[-1]["c"],
                    }
                )
            raw = grouped

        candles = raw[-120:]
        live_price = round(float(meta.get("regularMarketPrice") or candles[-1]["c"]), decimals)
        prev_close = round(float(meta.get("chartPreviousClose") or candles[0]["o"]), decimals)
        candles[-1]["c"] = live_price
        candles[-1]["h"] = max(candles[-1]["h"], live_price)
        candles[-1]["l"] = min(candles[-1]["l"], live_price)
        return candles, live_price, prev_close
    except Exception:
        return None



def fetch_spot_gold_price(decimals: int = 2) -> Optional[float]:
    for url, kind in [
        ("https://api.gold-api.com/price/XAU", "goldapi"),
        ("https://data-asg.goldprice.org/dbXRates/USD", "goldprice"),
        ("https://query1.finance.yahoo.com/v8/finance/chart/XAUUSD=X?interval=1m&range=1d", "yahoo"),
    ]:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; VortexFX/2.0)", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if kind == "goldapi":
                p_val = data.get("price")
            elif kind == "goldprice":
                p_val = data["items"][0].get("xauPrice")
            else:
                p_val = data["chart"]["result"][0]["meta"].get("regularMarketPrice")
            if p_val and float(p_val) > 500:
                return round(float(p_val), decimals)
        except Exception:
            continue
    return None


def make_synthetic_candles(base: float, vol: float, decimals: int, count: int = 60) -> List[Dict[str, Any]]:
    candles: List[Dict[str, Any]] = []
    now_ts = int(time.time())
    price = base
    for i in range(count):
        o = price
        step = random.gauss(0, vol * 0.7)
        c = max(0.0001, o + step)
        wick_up = abs(random.gauss(0, vol * 0.45))
        wick_dn = abs(random.gauss(0, vol * 0.45))
        h = max(o, c) + wick_up
        l = max(0.0001, min(o, c) - wick_dn)
        candles.append(
            {
                "t": now_ts - (count - i) * 900,
                "o": round(o, decimals),
                "h": round(h, decimals),
                "l": round(l, decimals),
                "c": round(c, decimals),
            }
        )
        price = c
    return candles



def evaluate_strategy_signal(
    strat: Dict[str, Any],
    candles: List[Dict[str, Any]],
    levels: Dict[str, float],
) -> Tuple[Optional[str], str]:
    closes = [c["c"] for c in candles]
    stype = strat.get("type", "ema_trend")
    p1 = max(2, int(strat.get("fast_ema", 9)))
    p2 = max(p1 + 1, int(strat.get("slow_ema", 21)))
    trend_p = max(10, int(strat.get("trend_ema", 50)))
    rsi_p = max(3, int(strat.get("rsi_period", 14)))
    buy_lvl = float(strat.get("rsi_buy", 68.0))
    sell_lvl = float(strat.get("rsi_sell", 32.0))
    sname = strat.get("name", stype)

    if len(closes) < 25:
        return None, ""

    price = closes[-1]
    prev_price = closes[-2]
    rsi = compute_rsi(closes, rsi_p)

    # --- 4 Proven Built-in Strategies ---
    if stype == "ema_trend":
        f_prev = compute_ema(closes[:-1], p1)
        s_prev = compute_ema(closes[:-1], p2)
        f_curr = compute_ema(closes, p1)
        s_curr = compute_ema(closes, p2)
        ema_trend = compute_ema(closes, min(trend_p, len(closes) - 1))
        if f_prev <= s_prev and f_curr > s_curr and price >= ema_trend and rsi < buy_lvl:
            return "BUY", f"[{sname}] تقاطع صاعد EMA{p1}>EMA{p2} فوق EMA{trend_p} (RSI {rsi:.1f})"
        if f_prev >= s_prev and f_curr < s_curr and price <= ema_trend and rsi > sell_lvl:
            return "SELL", f"[{sname}] تقاطع هابط EMA{p1}<EMA{p2} تحت EMA{trend_p} (RSI {rsi:.1f})"

    elif stype == "bb_rsi":
        bb_period = max(10, p1)
        bb_mult = max(1.0, min(4.0, float(strat.get("slow_ema", 2))))
        up, mid, lo = compute_bollinger(closes, bb_period, bb_mult)
        if prev_price <= lo and price > lo and rsi <= buy_lvl:
            return "BUY", f"[{sname}] ارتداد من الحد السفلي لبولينجر + RSI {rsi:.1f}"
        if prev_price >= up and price < up and rsi >= sell_lvl:
            return "SELL", f"[{sname}] ارتداد من الحد العلوي لبولينجر + RSI {rsi:.1f}"

    elif stype == "macd_trend":
        sig_p = max(3, rsi_p)
        m_curr, sg_curr, m_prev, sg_prev = compute_macd(closes, p1, p2, sig_p)
        ema_trend = compute_ema(closes, min(trend_p, len(closes) - 1))
        if m_prev <= sg_prev and m_curr > sg_curr and price >= ema_trend:
            return "BUY", f"[{sname}] تقاطع MACD صاعد فوق خط الإشارة والاتجاه EMA{trend_p}"
        if m_prev >= sg_prev and m_curr < sg_curr and price <= ema_trend:
            return "SELL", f"[{sname}] تقاطع MACD هابط تحت خط الإشارة والاتجاه EMA{trend_p}"

    elif stype == "sr_breakout":
        r1 = float(levels.get("r1") or 0)
        s1 = float(levels.get("s1") or 0)
        f_curr = compute_ema(closes, p1)
        s_curr = compute_ema(closes, p2)
        if r1 and prev_price <= r1 and price > r1 and f_curr >= s_curr:
            return "BUY", f"[{sname}] اختراق مقاومة R1 ({r1}) بزخم صاعد"
        if s1 and prev_price >= s1 and price < s1 and f_curr <= s_curr:
            return "SELL", f"[{sname}] كسر دعم S1 ({s1}) بزخم هابط"

    # --- Custom User-Built Indicator Types ---
    elif stype == "ema_cross":
        f_prev = compute_ema(closes[:-1], p1)
        s_prev = compute_ema(closes[:-1], p2)
        f_curr = compute_ema(closes, p1)
        s_curr = compute_ema(closes, p2)
        if f_prev <= s_prev and f_curr > s_curr:
            return "BUY", f"[{sname}] تقاطع صاعد EMA{p1} > EMA{p2}"
        if f_prev >= s_prev and f_curr < s_curr:
            return "SELL", f"[{sname}] تقاطع هابط EMA{p1} < EMA{p2}"

    elif stype == "sma_cross":
        f_prev = compute_sma(closes[:-1], p1)
        s_prev = compute_sma(closes[:-1], p2)
        f_curr = compute_sma(closes, p1)
        s_curr = compute_sma(closes, p2)
        if f_prev <= s_prev and f_curr > s_curr:
            return "BUY", f"[{sname}] تقاطع صاعد SMA{p1} > SMA{p2}"
        if f_prev >= s_prev and f_curr < s_curr:
            return "SELL", f"[{sname}] تقاطع هابط SMA{p1} < SMA{p2}"

    elif stype == "rsi_reversal":
        rsi_prev = compute_rsi(closes[:-1], rsi_p)
        if rsi_prev <= buy_lvl and rsi > buy_lvl:
            return "BUY", f"[{sname}] ارتداد RSI({rsi_p}) صاعد من {buy_lvl}"
        if rsi_prev >= sell_lvl and rsi < sell_lvl:
            return "SELL", f"[{sname}] ارتداد RSI({rsi_p}) هابط من {sell_lvl}"

    elif stype == "stochastic":
        k_curr, k_prev = compute_stochastic(candles, rsi_p)
        if k_prev <= buy_lvl and k_curr > buy_lvl:
            return "BUY", f"[{sname}] تقاطع Stochastic صاعد ({k_curr:.1f})"
        if k_prev >= sell_lvl and k_curr < sell_lvl:
            return "SELL", f"[{sname}] تقاطع Stochastic هابط ({k_curr:.1f})"

    elif stype == "donchian":
        lookback = max(5, min(60, p1))
        if len(candles) > lookback + 1:
            hi = max(c["h"] for c in candles[-lookback - 1 : -1])
            lo = min(c["l"] for c in candles[-lookback - 1 : -1])
            if price > hi:
                return "BUY", f"[{sname}] اختراق أعلى قمة لـ {lookback} شمعة ({hi})"
            if price < lo:
                return "SELL", f"[{sname}] كسر أدنى قاع لـ {lookback} شمعة ({lo})"


    elif stype == "smc_triple_tp":
        smc = compute_smc_and_vp(candles, 5)
        ema_fast = compute_ema(closes, p1)
        ema_slow = compute_ema(closes, p2)
        curr = candles[-1]
        prev = candles[-2]
        demand_zones = smc.get("demand_zones") or []
        supply_zones = smc.get("supply_zones") or []
        bull_bos = any(b["dir"] == "BULL" and b["ago"] <= 6 for b in smc.get("bos", []))
        bear_bos = any(b["dir"] == "BEAR" and b["ago"] <= 6 for b in smc.get("bos", []))

        near_demand = any(
            (z["bottom"] * 0.9985 <= curr["l"] <= z["top"] * 1.0025) and curr["c"] > curr["o"]
            for z in demand_zones
        )
        near_supply = any(
            (z["bottom"] * 0.9975 <= curr["h"] <= z["top"] * 1.0015) and curr["c"] < curr["o"]
            for z in supply_zones
        )

        if (near_demand or (bull_bos and curr["c"] > prev["h"])) and ema_fast >= ema_slow and rsi <= buy_lvl:
            return "BUY", f"[{sname}] ارتداد من منطقة طلب +OB (أهداف 30/60/90 | RSI {rsi:.1f})"
        if (near_supply or (bear_bos and curr["c"] < prev["l"])) and ema_fast <= ema_slow and rsi >= sell_lvl:
            return "SELL", f"[{sname}] رفض من منطقة عرض -OB (أهداف 30/60/90 | RSI {rsi:.1f})"

    elif stype == "smc_ob_bos":
        smc = compute_smc_and_vp(candles, 5)
        eq = float(smc.get("eq") or price)
        in_demand = any(z["bottom"] <= price <= z["top"] * 1.001 for z in smc.get("demand_zones", []))
        in_supply = any(z["bottom"] * 0.999 <= price <= z["top"] for z in smc.get("supply_zones", []))
        bull_bos = any(b["dir"] == "BULL" and b["ago"] <= 4 for b in smc.get("bos", []))
        bear_bos = any(b["dir"] == "BEAR" and b["ago"] <= 4 for b in smc.get("bos", []))
        if (in_demand and price <= eq) or (bull_bos and price <= eq):
            return "BUY", f"[{sname}] منطقة طلب Demand (+OB) + Discount (EQ {eq})"
        if (in_supply and price >= eq) or (bear_bos and price >= eq):
            return "SELL", f"[{sname}] منطقة عرض Supply (-OB) + Premium (EQ {eq})"

    elif stype == "volume_profile":
        smc = compute_smc_and_vp(candles, 5)
        poc = float(smc.get("poc") or price)
        vah = float(smc.get("vah") or price)
        val = float(smc.get("val") or price)
        if (prev_price <= val and price > val) or (prev_price <= poc and price > poc):
            return "BUY", f"[{sname}] ارتداد Volume Profile فوق VAL/POC ({poc})"
        if (prev_price >= vah and price < vah) or (prev_price >= poc and price < poc):
            return "SELL", f"[{sname}] رفض Volume Profile تحت VAH/POC ({poc})"

    elif stype == "mtf_align":
        mtf = compute_mtf_matrix(candles)
        if mtf["align_dir"] == "BUY" and rsi < buy_lvl:
            return "BUY", f"[{sname}] توافق فريمات صاعد ({mtf['align_count']}) + RSI {rsi:.1f}"
        if mtf["align_dir"] == "SELL" and rsi > sell_lvl:
            return "SELL", f"[{sname}] توافق فريمات هابط ({mtf['align_count']}) + RSI {rsi:.1f}"

    elif stype == "tv_confluence":
        smc = compute_smc_and_vp(candles, 5)
        summ = smc.get("summary", {})
        if summ.get("signal") == "BUY" and summ.get("pct", 0) >= 62:
            return "BUY", f"[{sname}] ملخص تريدنج فيو BUY ({summ.get('score')}/8 - {summ.get('pct')}%)"
        if summ.get("signal") == "SELL" and summ.get("pct", 0) >= 62:
            return "SELL", f"[{sname}] ملخص تريدنج فيو SELL ({summ.get('score')}/8 - {summ.get('pct')}%)"

    elif stype == "scalping_pro":
        ema_fast = compute_ema(closes, p1)
        ema_slow = compute_ema(closes, p2)
        mtf = compute_mtf_matrix(candles)
        smc = compute_smc_and_vp(candles, 5)
        curr = candles[-1]
        prev = candles[-2]
        candle_rng = max(1e-9, curr["h"] - curr["l"])
        body_bull = curr["c"] - curr["o"]
        body_bear = curr["o"] - curr["c"]
        lower_wick = min(curr["o"], curr["c"]) - curr["l"]
        upper_wick = curr["h"] - max(curr["o"], curr["c"])

        recent_sw = candles[-40:]
        hi_40 = max(c["h"] for c in recent_sw)
        lo_40 = min(c["l"] for c in recent_sw)
        span_40 = max(1e-9, hi_40 - lo_40)
        rel_pos = (price - lo_40) / span_40
        tol = span_40 * 0.035

        in_demand = any(z["bottom"] <= price <= z["top"] * 1.001 for z in smc.get("demand_zones", []))
        in_supply = any(z["bottom"] * 0.999 <= price <= z["top"] for z in smc.get("supply_zones", []))

        bull_confirm = (
            (lower_wick >= 0.45 * candle_rng and curr["c"] >= curr["o"])
            or (prev["c"] < prev["o"] and curr["c"] > curr["o"] and curr["c"] > prev["o"] and curr["o"] <= prev["c"])
            or (body_bull > 0.5 * candle_rng)
        )
        bear_confirm = (
            (upper_wick >= 0.45 * candle_rng and curr["c"] <= curr["o"])
            or (prev["c"] > prev["o"] and curr["c"] < curr["o"] and curr["c"] < prev["o"] and curr["o"] >= prev["c"])
            or (body_bear > 0.5 * candle_rng)
        )

        # BUY score (8 factors)
        buy_score = 0
        if mtf.get("align_dir") == "BUY":
            buy_score += 1
        if ema_fast > ema_slow:
            buy_score += 1
        if abs(curr["l"] - ema_slow) <= tol or (curr["l"] <= ema_slow <= curr["c"]):
            buy_score += 1
        if in_demand or rel_pos <= 0.60:
            buy_score += 1
        if bull_confirm:
            buy_score += 1
        if 50.0 <= rsi <= buy_lvl:
            buy_score += 1
        if curr["c"] > prev["h"]:
            buy_score += 1
        if rel_pos < 0.85:
            buy_score += 1

        # SELL score (8 factors)
        sell_score = 0
        if mtf.get("align_dir") == "SELL":
            sell_score += 1
        if ema_fast < ema_slow:
            sell_score += 1
        if abs(curr["h"] - ema_slow) <= tol or (curr["h"] >= ema_slow >= curr["c"]):
            sell_score += 1
        if in_supply or rel_pos >= 0.40:
            sell_score += 1
        if bear_confirm:
            sell_score += 1
        if sell_lvl <= rsi <= 50.0:
            sell_score += 1
        if curr["c"] < prev["l"]:
            sell_score += 1
        if rel_pos > 0.15:
            sell_score += 1

        if buy_score >= 6 and buy_score > sell_score and ema_fast > ema_slow:
            return "BUY", f"[{sname}] ارتداد سكالبنج EMA{p1}/{p2} + تأكيد ({buy_score}/8 | RSI {rsi:.1f})"
        if sell_score >= 6 and sell_score > buy_score and ema_fast < ema_slow:
            return "SELL", f"[{sname}] ارتداد سكالبنج EMA{p1}/{p2} + تأكيد ({sell_score}/8 | RSI {rsi:.1f})"

    return None, ""


class CloudTradingEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.update_cond = threading.Condition(self.lock)
        self.version = 0
        self.last_fetch_ts: Dict[str, float] = {}
        self.last_gist_push_ts: float = 0.0
        self.gist_status: str = 'محفوظ سحابياً' if (GIST_ID and GITHUB_TOKEN) else 'حفظ محلي + متصفح'
        self.state: Dict[str, Any] = {}
        self._load_or_init()
        self._init_ai_model_on_boot()

    def _build_fresh_state(self) -> Dict[str, Any]:
        prices: Dict[str, float] = {}
        open_prices: Dict[str, float] = {}
        candles_by_pair: Dict[str, List[Dict[str, Any]]] = {}
        levels_by_pair: Dict[str, Dict[str, float]] = {}
        trends_by_pair: Dict[str, Dict[str, str]] = {}
        smc_by_pair: Dict[str, Any] = {}
        mtf_by_pair: Dict[str, Any] = {}

        for sym, cfg in ASSETS_CONFIG.items():
            c_list = make_synthetic_candles(cfg["fallback_price"], cfg["volatility"], cfg["decimals"], 120)
            candles_by_pair[sym] = c_list
            open_prices[sym] = c_list[0]["o"]
            prices[sym] = c_list[-1]["c"]
            levels_by_pair[sym] = calc_pivot_levels(c_list, cfg["decimals"])
            smc_by_pair[sym] = compute_smc_and_vp(c_list, cfg["decimals"])
            mtf_by_pair[sym] = compute_mtf_matrix(c_list)
            trends_by_pair[sym] = {
                "15M": classify_trend([x["c"] for x in c_list[-30:]]),
                "1H": classify_trend([x["c"] for x in c_list[-45:]]),
                "4H": classify_trend([x["c"] for x in c_list]),
                "1D": classify_trend([x["c"] for x in c_list]),
            }

        return {
            "initial_balance": 10000.0,
            "demo_balance": 10000.0,
            "daily_pnl": 0.0,
            "bot_enabled": False,  # OFF by default — user turns it on manually
            "bot_stop_reason": "",
            "active_pair": "XAU/USD",
            "active_timeframe": "15M",
            "bot_config": {
                "allowed_symbols": ["XAU/USD"],
                "lot_size": 0.05,
                "sl_pips": 25.0,
                "tp_pips": 50.0,
                "max_daily_loss_usd": 150.0,
                "trailing_enabled": True,
                "trailing_start_pips": 10.0,
                "trailing_dist_pips": 8.0,
                "spread_pips": 2.0,
                "fee_pips": 0.5,
                "ai_min_threshold": 0.50,
                "target_preset": "system",
            },
            "active_strategy_id": "trend_ema_rsi",
            "strategies": [
                {
                    "id": "trend_ema_rsi",
                    "name": "1) الاتجاه + تقاطع EMA 9/21 + فلتر 50",
                    "type": "ema_trend",
                    "fast_ema": 9,
                    "slow_ema": 21,
                    "trend_ema": 50,
                    "rsi_period": 14,
                    "rsi_buy": 68.0,
                    "rsi_sell": 32.0,
                    "builtin": True,
                },
                {
                    "id": "bb_rsi_reversion",
                    "name": "2) ارتداد بولينجر باند + RSI",
                    "type": "bb_rsi",
                    "fast_ema": 20,
                    "slow_ema": 2,
                    "trend_ema": 50,
                    "rsi_period": 14,
                    "rsi_buy": 32.0,
                    "rsi_sell": 68.0,
                    "builtin": True,
                },
                {
                    "id": "macd_trend",
                    "name": "3) الماكد MACD (12/26/9) + فلتر الاتجاه",
                    "type": "macd_trend",
                    "fast_ema": 12,
                    "slow_ema": 26,
                    "trend_ema": 50,
                    "rsi_period": 9,
                    "rsi_buy": 68.0,
                    "rsi_sell": 32.0,
                    "builtin": True,
                },
                {
                    "id": "sr_momentum_breakout",
                    "name": "4) اختراق الدعم والمقاومة R1/S1",
                    "type": "sr_breakout",
                    "fast_ema": 9,
                    "slow_ema": 21,
                    "trend_ema": 50,
                    "rsi_period": 14,
                    "rsi_buy": 70.0,
                    "rsi_sell": 30.0,
                    "builtin": True,
                },
                {
                    "id": "smc_triple_tp",
                    "name": "6) أهداف ثلاثية SMC (30 / 60 / 90 نقطة)",
                    "type": "smc_triple_tp",
                    "fast_ema": 9,
                    "slow_ema": 21,
                    "trend_ema": 50,
                    "rsi_period": 14,
                    "rsi_buy": 65.0,
                    "rsi_sell": 35.0,
                    "builtin": True,
                },
                {
                    "id": "scalping_pro",
                    "name": "5) سكالبنج احترافي (EMA 9/21 + ارتداد + SMC)",
                    "type": "scalping_pro",
                    "fast_ema": 9,
                    "slow_ema": 21,
                    "trend_ema": 50,
                    "rsi_period": 14,
                    "rsi_buy": 65.0,
                    "rsi_sell": 35.0,
                    "builtin": True,
                },
            ],
            "mt5_config": {
                "mode": "demo",
                "login": "",
                "server": "",
                "bridge_url": "",
                "metaapi_token": "",
                "metaapi_account_id": "",
                "enabled": False,
                "last_sync_status": "يعمل على الحساب التجريبي الداخلي (Demo)",
            },
            "data_source": "fallback",
            "next_trade_id": 1,
            "ticks": 0,
            "prices": prices,
            "open_prices": open_prices,
            "candles": candles_by_pair,
            "levels": levels_by_pair,
            "trends": trends_by_pair,
            "smc": smc_by_pair,
            "mtf": mtf_by_pair,
            "open_positions": [],
            "closed_positions": [],
            "last_update_utc": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        }

    def _ensure_bot_config_defaults(self) -> None:
        cfg = self.state.setdefault("bot_config", {})
        cfg.setdefault("trailing_enabled", True)
        cfg.setdefault("trailing_start_pips", 10.0)
        cfg.setdefault("trailing_dist_pips", 8.0)
        cfg.setdefault("spread_pips", 2.0)
        cfg.setdefault("fee_pips", 0.5)
        cfg.setdefault("ai_min_threshold", 0.50)
        strategies = self.state.setdefault("strategies", [])
        deleted_ids = set(self.state.get("deleted_strategy_ids") or [])
        if "smc_triple_tp" not in deleted_ids and not any(s.get("id") == "smc_triple_tp" for s in strategies):
            strategies.append({
                "id": "smc_triple_tp",
                "name": "6) أهداف ثلاثية SMC (30 / 60 / 90 نقطة)",
                "type": "smc_triple_tp",
                "fast_ema": 9,
                "slow_ema": 21,
                "trend_ema": 50,
                "rsi_period": 14,
                "rsi_buy": 65.0,
                "rsi_sell": 35.0,
                "builtin": True,
            })
        if "scalping_pro" not in deleted_ids and not any(s.get("id") == "scalping_pro" for s in strategies):
            strategies.append({
                "id": "scalping_pro",
                "name": "5) سكالبنج احترافي (EMA 9/21 + ارتداد + SMC)",
                "type": "scalping_pro",
                "fast_ema": 9,
                "slow_ema": 21,
                "trend_ema": 50,
                "rsi_period": 14,
                "rsi_buy": 70.0,
                "rsi_sell": 30.0,
                "builtin": True,
            })

    def _load_or_init(self) -> None:
        if STATE_FILE.exists():
            try:
                loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                fresh = self._build_fresh_state()
                fresh.update(loaded)
                self.state = fresh
                self._ensure_bot_config_defaults()
                return
            except Exception:
                pass
        gist_loaded = load_state_from_gist()
        if isinstance(gist_loaded, dict) and gist_loaded:
            fresh = self._build_fresh_state()
            fresh.update(gist_loaded)
            self.state = fresh
            self._ensure_bot_config_defaults()
            self.gist_status = "تمت الاستعادة من السحابة تلقائياً"
            self._save(force_gist=False)
            return
        self.state = self._build_fresh_state()
        self._save(force_gist=False)

    def _init_ai_model_on_boot(self) -> None:
        status = reload_models()
        closed = self.state.get("closed_positions") or []
        if not status.get("model_loaded") and len(closed) >= MIN_TRAIN_TRADES:
            train_from_closed_positions(closed)

    def _save(self, force_gist: bool = False) -> None:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)
        if GIST_ID and GITHUB_TOKEN:
            now = time.time()
            if force_gist or (now - self.last_gist_push_ts >= 20.0):
                self.last_gist_push_ts = now
                payload = extract_persist_payload(self.state)
                def _push() -> None:
                    ok, msg = save_state_to_gist(payload)
                    self.gist_status = msg
                threading.Thread(target=_push, daemon=True).start()

    def _notify_clients(self) -> None:
        self.version += 1
        self.update_cond.notify_all()

    def _refresh_symbol_market_data(self, sym: str, tf: str) -> bool:
        cfg = ASSETS_CONFIG[sym]
        interval, range_str = TF_TO_YAHOO.get(tf, ("15m", "5d"))
        dec = cfg["decimals"]
        res = fetch_yahoo_candles(cfg["yahoo"], interval, range_str, dec, resample_4h=(tf == "4H"))

        # For Spot Gold (XAU/USD), if XAUUSD=X has sparse intraday candles, use GC=F candles calibrated to Spot Gold
        if sym == "XAU/USD":
            fut_res = fetch_yahoo_candles("GC=F", interval, range_str, dec, resample_4h=(tf == "4H"))
            if fut_res is not None:
                f_candles, f_live, f_prev = fut_res
                spot_p = fetch_spot_gold_price(dec)
                if spot_p is not None and f_live:
                    offset = round(spot_p - f_live, dec)
                    for c in f_candles:
                        c["o"] = round(c["o"] + offset, dec)
                        c["h"] = round(c["h"] + offset, dec)
                        c["l"] = round(c["l"] + offset, dec)
                        c["c"] = round(c["c"] + offset, dec)
                    f_live = spot_p
                    f_prev = round(f_prev + offset, dec)
                res = (f_candles, f_live, f_prev)
        elif res is None and cfg["yahoo_alt"] != cfg["yahoo"]:
            res = fetch_yahoo_candles(cfg["yahoo_alt"], interval, range_str, dec, resample_4h=(tf == "4H"))

        if res is not None:
            candles, live_price, prev_close = res
            with self.update_cond:
                self.state["candles"][sym] = candles
                self.state["prices"][sym] = live_price
                self.state["open_prices"][sym] = prev_close
                self.state["levels"][sym] = calc_pivot_levels(candles, cfg["decimals"])
                self.state.setdefault("smc", {})[sym] = compute_smc_and_vp(candles, cfg["decimals"])
                self.state.setdefault("mtf", {})[sym] = compute_mtf_matrix(candles)
                closes = [c["c"] for c in candles]
                self.state["trends"][sym] = {
                    "15M": classify_trend(closes[-28:]),
                    "1H": classify_trend(closes[-40:]),
                    "4H": classify_trend(closes[-52:]),
                    "1D": classify_trend(closes),
                }
                self.state["data_source"] = "live"
            return True
        return False

    def step(self) -> None:
        with self.lock:
            active_pair = self.state.get("active_pair", "XAU/USD")
            active_tf = self.state.get("active_timeframe", "15M")
            all_symbols = list(ASSETS_CONFIG.keys())

        now = time.time()
        due_symbols: List[str] = []
        for sym in all_symbols:
            min_gap = 2.0 if sym == active_pair else 4.0
            if now - self.last_fetch_ts.get(f"{sym}:{active_tf}", 0.0) >= min_gap:
                self.last_fetch_ts[f"{sym}:{active_tf}"] = now
                due_symbols.append(sym)

        any_live = False
        if due_symbols:
            with ThreadPoolExecutor(max_workers=min(8, len(due_symbols))) as pool:
                results = list(pool.map(lambda s: self._refresh_symbol_market_data(s, active_tf), due_symbols))
            any_live = any(results)

        with self.update_cond:
            self.state["ticks"] += 1
            tick_idx = self.state["ticks"]
            now_iso = datetime.now(timezone.utc).strftime("%H:%M:%S")
            self.state["last_update_utc"] = f"{now_iso} UTC"

            if not any_live and self.state.get("data_source") != "live":
                # Keep fallback simulation gentle if running completely offline
                for sym, cfg in ASSETS_CONFIG.items():
                    candles = self.state["candles"][sym]
                    last_c = candles[-1]
                    drift = random.gauss(0, cfg["volatility"] * 0.45)
                    nxt = round(max(cfg["pip_size"], last_c["c"] + drift), cfg["decimals"])
                    last_c["c"] = nxt
                    last_c["h"] = round(max(last_c["h"], nxt), cfg["decimals"])
                    last_c["l"] = round(min(last_c["l"], nxt), cfg["decimals"])
                    self.state["prices"][sym] = nxt
                    if tick_idx % 5 == 0:
                        candles.append({"t": int(now), "o": nxt, "h": nxt, "l": nxt, "c": nxt})
                        if len(candles) > 120:
                            self.state["candles"][sym] = candles[-120:]
                    self.state["levels"][sym] = calc_pivot_levels(self.state["candles"][sym], cfg["decimals"])

            active_strat_id = self.state.get("active_strategy_id", "trend_ema_rsi")
            strategies = self.state.get("strategies") or []
            active_strat = next(
                (s for s in strategies if s["id"] == active_strat_id),
                strategies[0] if strategies else {"id": "ema_cross", "name": "تقاطع EMA 9/21", "type": "ema_cross"},
            )

            # Check open positions Trailing Stop / SL / TP / Reverse signal (strictly using the active strategy)
            bot_cfg_cur = self.state.get("bot_config", {})
            trailing_enabled = bool(bot_cfg_cur.get("trailing_enabled", True))
            trailing_start_pips = float(bot_cfg_cur.get("trailing_start_pips", 10.0))
            trailing_dist_pips = float(bot_cfg_cur.get("trailing_dist_pips", 8.0))

            still_open: List[Dict[str, Any]] = []
            for pos in self.state["open_positions"]:
                sym = pos["symbol"]
                cfg = ASSETS_CONFIG[sym]
                price = self.state["prices"][sym]
                side = pos["side"]
                candles_sym = self.state["candles"][sym]
                lvls_sym = self.state.get("levels", {}).get(sym, {})

                # Trailing Stop: once profit >= trailing_start_pips, ratchet SL behind price
                if trailing_enabled:
                    profit_pips = ((price - pos["entry"]) if side == "BUY" else (pos["entry"] - price)) / cfg["pip_size"]
                    if profit_pips >= trailing_start_pips:
                        trail_dist = trailing_dist_pips * cfg["pip_size"]
                        if side == "BUY":
                            new_sl = round(price - trail_dist, cfg["decimals"])
                            if new_sl > pos["sl"]:
                                pos["sl"] = new_sl
                                pos["trailing_active"] = True
                        else:
                            new_sl = round(price + trail_dist, cfg["decimals"])
                            if new_sl < pos["sl"]:
                                pos["sl"] = new_sl
                                pos["trailing_active"] = True

                # Handle Triple TP (30 / 60 / 90) partial lock-in
                if pos.get("tp1") is not None and not pos.get("tp1_hit"):
                    hit1 = (price >= pos["tp1"]) if side == "BUY" else (price <= pos["tp1"])
                    if hit1:
                        pos["tp1_hit"] = True
                        pos["sl"] = pos["entry"]
                        pos["trailing_active"] = True
                if pos.get("tp2") is not None and not pos.get("tp2_hit"):
                    hit2 = (price >= pos["tp2"]) if side == "BUY" else (price <= pos["tp2"])
                    if hit2:
                        pos["tp2_hit"] = True
                        pos["sl"] = pos["tp1"]
                        pos["trailing_active"] = True

                close_code: Optional[str] = None
                close_reason: Optional[str] = None

                if side == "BUY":
                    if price <= pos["sl"]:
                        if pos.get("trailing_active"):
                            close_code = "TRAIL"
                            close_reason = f"أُغلقت بالوقف المتحرك لتأمين الربح ({pos['sl']})"
                        else:
                            close_code = "SL"
                            close_reason = f"وصل السعر لوقف الخسارة ({pos['sl']})"
                    elif price >= pos["tp"]:
                        close_code = "TP"
                        close_reason = f"تحقق هدف الربح ({pos['tp']})"
                else:
                    if price >= pos["sl"]:
                        if pos.get("trailing_active"):
                            close_code = "TRAIL"
                            close_reason = f"أُغلقت بالوقف المتحرك لتأمين الربح ({pos['sl']})"
                        else:
                            close_code = "SL"
                            close_reason = f"وصل السعر لوقف الخسارة ({pos['sl']})"
                    elif price <= pos["tp"]:
                        close_code = "TP"
                        close_reason = f"تحقق هدف الربح ({pos['tp']})"

                if not close_code and pos.get("mode") != "يدوي" and (tick_idx - pos["entry_tick"]) >= 8:
                    rev_side, rev_reason = evaluate_strategy_signal(active_strat, candles_sym, lvls_sym)
                    if (side == "BUY" and rev_side == "SELL") or (side == "SELL" and rev_side == "BUY"):
                        close_code = "SIGNAL"
                        close_reason = f"إشارة عكسية من نفس الاستراتيجية: {rev_reason}"

                if close_code:
                    diff = (price - pos["entry"]) if side == "BUY" else (pos["entry"] - price)
                    pips = diff / cfg["pip_size"]
                    pnl = round(pips * cfg["pip_value_per_lot"] * pos["lots"], 2)
                    self.state["demo_balance"] = round(self.state["demo_balance"] + pnl, 2)
                    self.state["daily_pnl"] = round(self.state.get("daily_pnl", 0.0) + pnl, 2)
                    closed = {
                        **pos,
                        "exit": price,
                        "exit_tick": tick_idx,
                        "pnl": pnl,
                        "close_code": close_code,
                        "close_reason": close_reason,
                        "closed_at": now_iso,
                    }
                    self.state["closed_positions"].insert(0, closed)
                    self.state["closed_positions"] = self.state["closed_positions"][:100]
                else:
                    still_open.append(pos)

            self.state["open_positions"] = still_open

            # Auto-stop bot if max daily loss reached
            max_loss = float(self.state["bot_config"].get("max_daily_loss_usd", 150.0))
            if self.state["bot_enabled"] and self.state["daily_pnl"] <= -abs(max_loss):
                self.state["bot_enabled"] = False
                self.state["bot_stop_reason"] = f"تم إيقاف البوت تلقائياً: وصلت الخسارة اليومية إلى ${abs(self.state['daily_pnl']):.2f}"

            # Only trade user-selected symbols when bot_enabled is True
            if self.state["bot_enabled"]:
                open_syms = {p["symbol"] for p in self.state["open_positions"]}
                bot_cfg = self.state["bot_config"]
                lots = float(bot_cfg.get("lot_size", 0.05))
                sl_pips = float(bot_cfg.get("sl_pips", 25.0))
                tp_pips = float(bot_cfg.get("tp_pips", 50.0))

                for sym in bot_cfg.get("allowed_symbols", []):
                    if sym not in ASSETS_CONFIG or sym in open_syms:
                        continue
                    cfg = ASSETS_CONFIG[sym]
                    closes = [c["c"] for c in self.state["candles"][sym]]
                    lvls = self.state.get("levels", {}).get(sym, {})
                    price = closes[-1] if closes else self.state["prices"][sym]

                    side, entry_reason = evaluate_strategy_signal(active_strat, self.state["candles"][sym], lvls)

                    if side:
                        spread_pips = float(bot_cfg.get("spread_pips", 2.0))
                        fee_pips = float(bot_cfg.get("fee_pips", 0.5))
                        ai_min_thr = float(bot_cfg.get("ai_min_threshold", 0.50))
                        conf_m = re.search(r"(\d+)\s*/\s*8", entry_reason)
                        conf_cnt = int(conf_m.group(1)) if conf_m else 4
                        htf_lbl = (self.state.get("trends", {}).get(sym) or {}).get("1H", "متذبذب")

                        ai_snap = build_ai_snapshot(
                            candles=self.state["candles"][sym],
                            smc=self.state.get("smc", {}).get(sym),
                            mtf=self.state.get("mtf", {}).get(sym),
                            spread=spread_pips,
                            pip_size=cfg["pip_size"],
                            side=side,
                            confirmations=conf_cnt,
                            htf_trend_label=htf_lbl,
                        )
                        ai_ok, ai_prob, ai_note = ai_confirms_signal(
                            side=side,
                            snap=ai_snap,
                            spread=spread_pips,
                            fee=fee_pips,
                            tp=tp_pips,
                            sl=sl_pips,
                            margin=0.05,
                            min_threshold=ai_min_thr,
                        )
                        if not ai_ok:
                            continue

                        prob_txt = f"{ai_prob * 100:.1f}%" if ai_prob is not None else "غير مرفوع (وضع الأمان)"
                        full_reason = f"{entry_reason} | {ai_note} | احتمال AI: {prob_txt} | السبريد: {spread_pips:.1f} نقطة"

                        is_triple = (active_strat.get("type") == "smc_triple_tp")
                        sl_dist = (max(sl_pips, 45.0) if is_triple else sl_pips) * cfg["pip_size"]
                        tp1_dist = 30.0 * cfg["pip_size"]
                        tp2_dist = 60.0 * cfg["pip_size"]
                        tp3_dist = 90.0 * cfg["pip_size"]
                        tp_dist = tp3_dist if is_triple else (tp_pips * cfg["pip_size"])
                        sl = round(price - sl_dist if side == "BUY" else price + sl_dist, cfg["decimals"])
                        tp = round(price + tp_dist if side == "BUY" else price - tp_dist, cfg["decimals"])
                        tp1 = round(price + tp1_dist if side == "BUY" else price - tp1_dist, cfg["decimals"]) if is_triple else None
                        tp2 = round(price + tp2_dist if side == "BUY" else price - tp2_dist, cfg["decimals"]) if is_triple else None
                        tid = self.state["next_trade_id"]
                        self.state["next_trade_id"] += 1
                        new_pos = {
                            "id": tid,
                            "symbol": sym,
                            "side": side,
                            "lots": lots,
                            "entry": price,
                            "sl": sl,
                            "tp": tp,
                            "tp1": tp1,
                            "tp2": tp2,
                            "tp1_hit": False,
                            "tp2_hit": False,
                            "entry_tick": tick_idx,
                            "entry_reason": full_reason,
                            "ai_prob": ai_prob,
                            "spread_pips": spread_pips,
                            "ai_features": {
                                "rsi": ai_snap["rsi"],
                                "confirmations": ai_snap["confirmations"],
                                "signal_side": ai_snap["signal_side"],
                                "spread": ai_snap["spread"],
                                "htf_trend": ai_snap["htf_trend"],
                            },
                            "strategy_id": active_strat["id"],
                            "opened_at": now_iso,
                            "timeframe": self.state["active_timeframe"],
                            "mode": "آلي",
                        }
                        self.state["open_positions"].append(new_pos)
                        open_syms.add(sym)
                        self._dispatch_mt5_async("OPEN", new_pos)

            self._save()
            self._notify_clients()

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                **self.state,
                "assets_config": ASSETS_CONFIG,
                "timeframes": TIMEFRAMES,
                "cloud_backup_active": bool(GIST_ID and GITHUB_TOKEN),
                "cloud_backup_status": self.gist_status,
                "ai_status": get_ai_status(),
                "version": self.version,
            }

    def wait_for_update(self, last_version: int, timeout: float = 15.0) -> Dict[str, Any]:
        with self.update_cond:
            if self.version == last_version:
                self.update_cond.wait(timeout=timeout)
            return {
                **self.state,
                "assets_config": ASSETS_CONFIG,
                "timeframes": TIMEFRAMES,
                "cloud_backup_active": bool(GIST_ID and GITHUB_TOKEN),
                "cloud_backup_status": self.gist_status,
                "ai_status": get_ai_status(),
                "version": self.version,
            }

    def update_bot_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.update_cond:
            cfg = self.state["bot_config"]
            if "allowed_symbols" in data and isinstance(data["allowed_symbols"], list):
                valid = [s for s in data["allowed_symbols"] if s in ASSETS_CONFIG]
                cfg["allowed_symbols"] = valid
            if "lot_size" in data:
                cfg["lot_size"] = round(max(0.01, min(float(data["lot_size"]), 20.0)), 2)
            if "sl_pips" in data:
                cfg["sl_pips"] = round(max(5.0, min(float(data["sl_pips"]), 500.0)), 1)
            if "tp_pips" in data:
                cfg["tp_pips"] = round(max(5.0, min(float(data["tp_pips"]), 1000.0)), 1)
            if "max_daily_loss_usd" in data:
                cfg["max_daily_loss_usd"] = round(max(10.0, min(float(data["max_daily_loss_usd"]), 50000.0)), 2)
            if "trailing_enabled" in data:
                cfg["trailing_enabled"] = bool(data["trailing_enabled"])
            if "trailing_start_pips" in data:
                cfg["trailing_start_pips"] = round(max(2.0, min(float(data["trailing_start_pips"]), 300.0)), 1)
            if "spread_pips" in data:
                cfg["spread_pips"] = round(max(0.0, min(float(data["spread_pips"]), 100.0)), 2)
            if "ai_min_threshold" in data:
                cfg["ai_min_threshold"] = round(max(0.10, min(float(data["ai_min_threshold"]), 0.95)), 2)
            if "fee_pips" in data:
                cfg["fee_pips"] = round(max(0.0, min(float(data["fee_pips"]), 100.0)), 2)
            if "trailing_dist_pips" in data:
                cfg["trailing_dist_pips"] = round(max(1.0, min(float(data["trailing_dist_pips"]), 250.0)), 1)
            if "target_preset" in data:
                cfg["target_preset"] = str(data["target_preset"])
            if "bot_enabled" in data:
                want_on = bool(data["bot_enabled"])
                if want_on and not cfg["allowed_symbols"]:
                    return {"error": "اختر عملة واحدة على الأقل قبل تشغيل البوت"}
                self.state["bot_enabled"] = want_on
                if want_on:
                    self.state["bot_stop_reason"] = ""
            self._save(force_gist=True)
            self._notify_clients()
            return {"bot_enabled": self.state["bot_enabled"], "bot_config": cfg}

    def select_pair_and_tf(self, pair: Optional[str], tf: Optional[str]) -> Dict[str, Any]:
        with self.update_cond:
            if pair and pair in ASSETS_CONFIG:
                self.state["active_pair"] = pair
            if tf and tf in TIMEFRAMES:
                self.state["active_timeframe"] = tf
            cur_pair = self.state["active_pair"]
            cur_tf = self.state["active_timeframe"]
            self._save()
        self._refresh_symbol_market_data(cur_pair, cur_tf)
        with self.update_cond:
            self._save()
            self._notify_clients()
            return {"active_pair": cur_pair, "active_timeframe": cur_tf}

    def open_manual_trade(self, sym: str, side: str, tf: str) -> Dict[str, Any]:
        with self.update_cond:
            if sym not in ASSETS_CONFIG or side not in ("BUY", "SELL"):
                return {"error": "Invalid symbol or side"}
            cfg = ASSETS_CONFIG[sym]
            bot_cfg = self.state["bot_config"]
            price = self.state["prices"][sym]
            lots = float(bot_cfg.get("lot_size", 0.05))
            sl_dist = float(bot_cfg.get("sl_pips", 25.0)) * cfg["pip_size"]
            tp_dist = float(bot_cfg.get("tp_pips", 50.0)) * cfg["pip_size"]
            sl = round(price - sl_dist if side == "BUY" else price + sl_dist, cfg["decimals"])
            tp = round(price + tp_dist if side == "BUY" else price - tp_dist, cfg["decimals"])
            closes = [c["c"] for c in self.state["candles"][sym]]
            rsi = compute_rsi(closes, 14)
            tid = self.state["next_trade_id"]
            self.state["next_trade_id"] += 1
            pos = {
                "id": tid,
                "symbol": sym,
                "side": side,
                "lots": lots,
                "entry": price,
                "sl": sl,
                "tp": tp,
                "entry_tick": self.state["ticks"],
                "entry_reason": f"دخول يدوي على فريم {tf} (RSI {rsi:.1f})",
                "opened_at": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "timeframe": tf,
                "mode": "يدوي",
            }
            self.state["open_positions"].append(pos)
            self._save(force_gist=True)
            self._notify_clients()
            return {"trade": pos}

    def close_manual_trade(self, trade_id: int) -> Dict[str, Any]:
        with self.update_cond:
            for idx, pos in enumerate(self.state["open_positions"]):
                if pos["id"] == trade_id:
                    sym = pos["symbol"]
                    cfg = ASSETS_CONFIG[sym]
                    price = self.state["prices"][sym]
                    diff = (price - pos["entry"]) if pos["side"] == "BUY" else (pos["entry"] - price)
                    pips = diff / cfg["pip_size"]
                    pnl = round(pips * cfg["pip_value_per_lot"] * pos["lots"], 2)
                    self.state["demo_balance"] = round(self.state["demo_balance"] + pnl, 2)
                    self.state["daily_pnl"] = round(self.state.get("daily_pnl", 0.0) + pnl, 2)
                    closed = {
                        **pos,
                        "exit": price,
                        "exit_tick": self.state["ticks"],
                        "pnl": pnl,
                        "close_code": "MANUAL",
                        "close_reason": "إغلاق يدوي من المستخدم",
                        "closed_at": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    }
                    self.state["open_positions"].pop(idx)
                    self.state["closed_positions"].insert(0, closed)
                    self._save(force_gist=True)
                    self._notify_clients()
                    return {"closed": closed}
            return {"error": "Trade not found"}

    def _dispatch_mt5_async(self, event_type: str, trade: Dict[str, Any]) -> None:
        mt5 = dict(self.state.get("mt5_config") or {})
        if not mt5.get("enabled"):
            return
        mode = mt5.get("mode", "demo")
        if mode == "demo":
            return

        def _worker() -> None:
            try:
                if mode == "webhook" and mt5.get("bridge_url", "").startswith("http"):
                    payload = json.dumps({
                        "event": event_type,
                        "login": mt5.get("login", ""),
                        "server": mt5.get("server", ""),
                        "trade": trade,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        mt5["bridge_url"],
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as r:
                        status_msg = f"تم إرسال {event_type} لجسر MT5 (HTTP {r.status})"
                elif mode == "metaapi" and mt5.get("metaapi_token") and mt5.get("metaapi_account_id"):
                    sym_mt5 = trade["symbol"].replace("/", "")
                    action_type = "ORDER_TYPE_BUY" if trade["side"] == "BUY" else "ORDER_TYPE_SELL"
                    url = f"https://mt-client-api-v1.agiliumtrade.agiliumtrade.ai/users/current/accounts/{mt5['metaapi_account_id']}/trade"
                    payload = json.dumps({
                        "actionType": action_type,
                        "symbol": sym_mt5,
                        "volume": trade["lots"],
                        "stopLoss": trade["sl"],
                        "takeProfit": trade["tp"],
                        "comment": f"VortexFX #{trade['id']}",
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        url,
                        data=payload,
                        headers={"Content-Type": "application/json", "auth-token": mt5["metaapi_token"]},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=6.0) as r:
                        status_msg = f"تم إرسال الأمر إلى MetaApi (HTTP {r.status})"
                else:
                    status_msg = "إعدادات جسر MT5 غير مكتملة"
            except Exception as exc:
                status_msg = f"تعذر الإرسال لـ MT5: {str(exc)[:60]}"
            with self.update_cond:
                self.state["mt5_config"]["last_sync_status"] = status_msg
                self._save()
                self._notify_clients()

        threading.Thread(target=_worker, daemon=True).start()

    def select_strategy(self, strat_id: str) -> Dict[str, Any]:
        with self.update_cond:
            strategies = self.state.get("strategies") or []
            if not any(s["id"] == strat_id for s in strategies):
                return {"error": "الاستراتيجية غير موجودة"}
            self.state["active_strategy_id"] = strat_id
            self._save(force_gist=True)
            self._notify_clients()
            return {"active_strategy_id": strat_id}

    def add_strategy(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.update_cond:
            name = str(data.get("name") or "").strip()
            if not name:
                return {"error": "اكتب اسم الاستراتيجية أولاً"}
            stype = str(data.get("type") or "ema_cross")
            if stype not in ("smc_triple_tp", "scalping_pro", "smc_ob_bos", "volume_profile", "mtf_align", "tv_confluence", "ema_cross", "sma_cross", "rsi_reversal", "bb_rsi", "macd_trend", "stochastic", "donchian", "sr_breakout", "ema_trend"):
                stype = "ema_cross"
            new_id = f"custom_{int(time.time() * 1000)}"
            new_strat = {
                "id": new_id,
                "name": name[:50],
                "type": stype,
                "fast_ema": max(2, min(100, int(data.get("fast_ema", 9)))),
                "slow_ema": max(1, min(200, int(data.get("slow_ema", 21)))),
                "trend_ema": max(10, min(200, int(data.get("trend_ema", 50)))),
                "rsi_period": max(3, min(50, int(data.get("rsi_period", 14)))),
                "rsi_buy": max(1.0, min(99.0, float(data.get("rsi_buy", 68.0)))),
                "rsi_sell": max(1.0, min(99.0, float(data.get("rsi_sell", 32.0)))),
                "builtin": False,
            }
            self.state.setdefault("strategies", []).append(new_strat)
            self.state["active_strategy_id"] = new_id
            self._save(force_gist=True)
            self._notify_clients()
            return {"strategy": new_strat, "active_strategy_id": new_id}

    def update_strategy(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.update_cond:
            strat_id = str(data.get("id") or "").strip()
            strategies = self.state.get("strategies") or []
            target = next((s for s in strategies if s["id"] == strat_id), None)
            if not target:
                return {"error": "الاستراتيجية غير موجودة"}
            if "name" in data and str(data["name"]).strip():
                target["name"] = str(data["name"]).strip()[:50]
            if "type" in data:
                stype = str(data["type"])
                if stype in ("smc_triple_tp", "scalping_pro", "smc_ob_bos", "volume_profile", "mtf_align", "tv_confluence", "ema_cross", "sma_cross", "rsi_reversal", "bb_rsi", "macd_trend", "stochastic", "donchian", "sr_breakout", "ema_trend"):
                    target["type"] = stype
            if "fast_ema" in data:
                target["fast_ema"] = max(2, min(100, int(data["fast_ema"])))
            if "slow_ema" in data:
                target["slow_ema"] = max(1, min(200, int(data["slow_ema"])))
            if "trend_ema" in data:
                target["trend_ema"] = max(10, min(200, int(data["trend_ema"])))
            if "rsi_period" in data:
                target["rsi_period"] = max(3, min(50, int(data["rsi_period"])))
            if "rsi_buy" in data:
                target["rsi_buy"] = max(1.0, min(99.0, float(data["rsi_buy"])))
            if "rsi_sell" in data:
                target["rsi_sell"] = max(1.0, min(99.0, float(data["rsi_sell"])))
            self._save(force_gist=True)
            self._notify_clients()
            return {"strategy": target}

    def delete_strategy(self, strat_id: str) -> Dict[str, Any]:
        with self.update_cond:
            strategies = self.state.get("strategies") or []
            target = next((s for s in strategies if s["id"] == strat_id), None)
            if not target:
                return {"error": "الاستراتيجية غير موجودة"}
            if len(strategies) <= 1:
                return {"error": "يجب الإبقاء على استراتيجية واحدة على الأقل"}
            remaining = [s for s in strategies if s["id"] != strat_id]
            self.state["strategies"] = remaining
            if target.get("builtin"):
                deleted_ids = self.state.setdefault("deleted_strategy_ids", [])
                if strat_id not in deleted_ids:
                    deleted_ids.append(strat_id)
            if self.state.get("active_strategy_id") == strat_id:
                self.state["active_strategy_id"] = remaining[0]["id"]
            self._save(force_gist=True)
            self._notify_clients()
            return {"status": "deleted", "active_strategy_id": self.state["active_strategy_id"]}

    def update_mt5_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.update_cond:
            mt5 = self.state.setdefault("mt5_config", {})
            mode = str(data.get("mode") or mt5.get("mode", "demo"))
            if mode not in ("demo", "metaapi", "webhook"):
                mode = "demo"
            mt5["mode"] = mode
            mt5["login"] = str(data.get("login") or "").strip()
            mt5["server"] = str(data.get("server") or "").strip()
            mt5["bridge_url"] = str(data.get("bridge_url") or "").strip()
            if "metaapi_token" in data and data["metaapi_token"] != "":
                mt5["metaapi_token"] = str(data["metaapi_token"]).strip()
            mt5["metaapi_account_id"] = str(data.get("metaapi_account_id") or "").strip()
            mt5["enabled"] = (mode != "demo")
            if mode == "demo":
                mt5["last_sync_status"] = "يعمل على الحساب التجريبي الداخلي (Demo)"
            elif mode == "metaapi":
                mt5["last_sync_status"] = (
                    f"جاهز لإرسال الصفقات إلى MetaApi (الحساب: {mt5['login'] or mt5['metaapi_account_id']})"
                    if (mt5.get("metaapi_token") and mt5.get("metaapi_account_id"))
                    else "أدخل MetaApi Token و Account ID للتفعيل"
                )
            else:
                mt5["last_sync_status"] = (
                    f"جاهز لإرسال الإشارات إلى جسر MT5 ({mt5['bridge_url']})"
                    if mt5.get("bridge_url")
                    else "أدخل رابط جسر MT5 / Webhook للتفعيل"
                )
            self._save(force_gist=True)
            self._notify_clients()
            return {"mt5_config": mt5}

    def restore_state(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.update_cond:
            if not isinstance(data, dict):
                return {"error": "Invalid backup"}
            for k in PERSIST_KEYS:
                if k in data:
                    self.state[k] = data[k]
            self._save(force_gist=True)
            self._init_ai_model_on_boot()
            self._notify_clients()
            return {"status": "restored"}

    def train_ai_model(self) -> Dict[str, Any]:
        with self.lock:
            closed = list(self.state.get("closed_positions") or [])
        res = train_from_closed_positions(closed)
        if "error" not in res:
            with self.update_cond:
                self._notify_clients()
        return res

    def upload_ai_model(self, data: Dict[str, Any]) -> Dict[str, Any]:
        filename = str(data.get("filename") or "").strip()
        b64 = str(data.get("content_b64") or "").strip()
        if not filename or not b64:
            return {"error": "اختر ملف نموذج صالحاً أولاً"}
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64)
        except Exception:
            return {"error": "تعذر فك ترميز الملف المرفوع"}
        res = save_uploaded_model(filename, raw_bytes)
        if "error" not in res:
            with self.update_cond:
                self._notify_clients()
        return res

    def reset_demo(self) -> Dict[str, Any]:
        with self.update_cond:
            self.state = self._build_fresh_state()
            self._save(force_gist=True)
            self._notify_clients()
            return {"status": "reset"}


ENGINE = CloudTradingEngine()


def background_loop() -> None:
    interval = float(os.environ.get("BOT_INTERVAL_SEC", "2.0"))
    while True:
        time.sleep(max(0.8, interval))
        try:
            ENGINE.step()
        except Exception as exc:
            print(f"[BOT WARN] {exc}")


class VortexRequestHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw else {}

    def _handle_sse_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        last_ver = -1
        try:
            while True:
                snap = ENGINE.wait_for_update(last_ver, timeout=10.0)
                last_ver = snap.get("version", last_ver)
                payload = f"data: {json.dumps(snap, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/health", "/api/state"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        if parsed.path == "/":
            self.path = "/index.html"
        super().do_HEAD()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/stream":
            self._handle_sse_stream()
            return
        if parsed.path == "/api/state":
            self._send_json(ENGINE.get_snapshot())
            return
        if parsed.path == "/health":
            self._send_json({"status": "ok", "ticks": ENGINE.state.get("ticks", 0)})
            return
        if parsed.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        data = self._read_json()
        if parsed.path == "/api/bot_config":
            self._send_json(ENGINE.update_bot_config(data))
            return
        if parsed.path == "/api/toggle_bot":
            self._send_json(ENGINE.update_bot_config({"bot_enabled": not ENGINE.state["bot_enabled"]}))
            return
        if parsed.path == "/api/select":
            self._send_json(ENGINE.select_pair_and_tf(data.get("symbol"), data.get("timeframe")))
            return
        if parsed.path == "/api/strategy/select":
            self._send_json(ENGINE.select_strategy(str(data.get("id") or "")))
            return
        if parsed.path == "/api/strategy/add":
            self._send_json(ENGINE.add_strategy(data))
            return
        if parsed.path == "/api/strategy/update":
            self._send_json(ENGINE.update_strategy(data))
            return
        if parsed.path == "/api/strategy/delete":
            self._send_json(ENGINE.delete_strategy(str(data.get("id") or "")))
            return
        if parsed.path == "/api/mt5_config":
            self._send_json(ENGINE.update_mt5_config(data))
            return
        if parsed.path == "/api/timeframe":
            self._send_json(ENGINE.select_pair_and_tf(None, data.get("timeframe")))
            return
        if parsed.path == "/api/trade":
            self._send_json(
                ENGINE.open_manual_trade(
                    str(data.get("symbol", "XAU/USD")),
                    str(data.get("side", "BUY")),
                    str(data.get("timeframe", "15M")),
                )
            )
            return
        if parsed.path == "/api/close_trade":
            self._send_json(ENGINE.close_manual_trade(int(data.get("id", 0))))
            return
        if parsed.path == "/api/restore_state":
            self._send_json(ENGINE.restore_state(data))
            return
        if parsed.path == "/api/ai/train":
            self._send_json(ENGINE.train_ai_model())
            return
        if parsed.path == "/api/ai/upload":
            self._send_json(ENGINE.upload_ai_model(data))
            return
        if parsed.path == "/api/reset":
            self._send_json(ENGINE.reset_demo())
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    worker = threading.Thread(target=background_loop, daemon=True)
    worker.start()

    server = ThreadingHTTPServer(("0.0.0.0", port), VortexRequestHandler)
    print(f"Vortex FX Pro Cloud Server running on http://0.0.0.0:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down cleanly...")
        server.server_close()


if __name__ == "__main__":
    main()
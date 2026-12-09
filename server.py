#!/usr/bin/env python3
"""
Vortex FX Pro Cloud Server (Real Market OHLC + User-Controlled 24/7 Bot)
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATE_FILE = BASE_DIR / "cloud_bot_state.json"

TIMEFRAMES = ["1M", "5M", "15M", "1H", "4H", "1D"]

ASSETS_CONFIG: Dict[str, Dict[str, Any]] = {
    "XAU/USD": {
        "name": "الذهب / الدولار",
        "yahoo": "GC=F",
        "yahoo_alt": "XAUUSD=X",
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

        candles = raw[-60:]
        live_price = round(float(meta.get("regularMarketPrice") or candles[-1]["c"]), decimals)
        prev_close = round(float(meta.get("chartPreviousClose") or candles[0]["o"]), decimals)
        candles[-1]["c"] = live_price
        candles[-1]["h"] = max(candles[-1]["h"], live_price)
        candles[-1]["l"] = min(candles[-1]["l"], live_price)
        return candles, live_price, prev_close
    except Exception:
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


class CloudTradingEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.update_cond = threading.Condition(self.lock)
        self.version = 0
        self.last_fetch_ts: Dict[str, float] = {}
        self.state: Dict[str, Any] = {}
        self._load_or_init()

    def _build_fresh_state(self) -> Dict[str, Any]:
        prices: Dict[str, float] = {}
        open_prices: Dict[str, float] = {}
        candles_by_pair: Dict[str, List[Dict[str, Any]]] = {}
        levels_by_pair: Dict[str, Dict[str, float]] = {}
        trends_by_pair: Dict[str, Dict[str, str]] = {}

        for sym, cfg in ASSETS_CONFIG.items():
            c_list = make_synthetic_candles(cfg["fallback_price"], cfg["volatility"], cfg["decimals"], 60)
            candles_by_pair[sym] = c_list
            open_prices[sym] = c_list[0]["o"]
            prices[sym] = c_list[-1]["c"]
            levels_by_pair[sym] = calc_pivot_levels(c_list, cfg["decimals"])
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
            "bot_enabled": False,
            "bot_stop_reason": "",
            "active_pair": "XAU/USD",
            "active_timeframe": "15M",
            "bot_config": {
                "allowed_symbols": ["XAU/USD"],
                "lot_size": 0.05,
                "sl_pips": 25.0,
                "tp_pips": 50.0,
                "max_daily_loss_usd": 150.0,
                "target_preset": "system",
            },
            "data_source": "fallback",
            "next_trade_id": 1,
            "ticks": 0,
            "prices": prices,
            "open_prices": open_prices,
            "candles": candles_by_pair,
            "levels": levels_by_pair,
            "trends": trends_by_pair,
            "open_positions": [],
            "closed_positions": [],
            "last_update_utc": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        }

    def _load_or_init(self) -> None:
        if STATE_FILE.exists():
            try:
                loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                fresh = self._build_fresh_state()
                fresh.update(loaded)
                self.state = fresh
                return
            except Exception:
                pass
        self.state = self._build_fresh_state()
        self._save()

    def _save(self) -> None:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_FILE)

    def _notify_clients(self) -> None:
        self.version += 1
        self.update_cond.notify_all()

    def _refresh_symbol_market_data(self, sym: str, tf: str) -> bool:
        cfg = ASSETS_CONFIG[sym]
        interval, range_str = TF_TO_YAHOO.get(tf, ("15m", "5d"))
        res = fetch_yahoo_candles(cfg["yahoo"], interval, range_str, cfg["decimals"], resample_4h=(tf == "4H"))
        if res is None and cfg["yahoo_alt"] != cfg["yahoo"]:
            res = fetch_yahoo_candles(cfg["yahoo_alt"], interval, range_str, cfg["decimals"], resample_4h=(tf == "4H"))

        if res is not None:
            candles, live_price, prev_close = res
            with self.update_cond:
                self.state["candles"][sym] = candles
                self.state["prices"][sym] = live_price
                self.state["open_prices"][sym] = prev_close
                self.state["levels"][sym] = calc_pivot_levels(candles, cfg["decimals"])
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
            allowed = list(self.state["bot_config"].get("allowed_symbols") or [])
            symbols_to_refresh = list(dict.fromkeys([active_pair] + allowed))

        now = time.time()
        any_live = False
        for sym in symbols_to_refresh:
            min_gap = 3.0 if sym == active_pair else 10.0
            if now - self.last_fetch_ts.get(f"{sym}:{active_tf}", 0.0) >= min_gap:
                self.last_fetch_ts[f"{sym}:{active_tf}"] = now
                if self._refresh_symbol_market_data(sym, active_tf):
                    any_live = True

        with self.update_cond:
            self.state["ticks"] += 1
            tick_idx = self.state["ticks"]
            now_iso = datetime.now(timezone.utc).strftime("%H:%M:%S")
            self.state["last_update_utc"] = f"{now_iso} UTC"

            if not any_live and self.state.get("data_source") != "live":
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
                        if len(candles) > 60:
                            self.state["candles"][sym] = candles[-60:]
                    self.state["levels"][sym] = calc_pivot_levels(self.state["candles"][sym], cfg["decimals"])

            still_open: List[Dict[str, Any]] = []
            for pos in self.state["open_positions"]:
                sym = pos["symbol"]
                cfg = ASSETS_CONFIG[sym]
                price = self.state["prices"][sym]
                side = pos["side"]
                closes = [c["c"] for c in self.state["candles"][sym]]
                ema9 = compute_ema(closes, 9)
                ema21 = compute_ema(closes, 21)

                close_code: Optional[str] = None
                close_reason: Optional[str] = None

                if side == "BUY":
                    if price <= pos["sl"]:
                        close_code = "SL"
                        close_reason = f"وصل السعر لوقف الخسارة ({pos['sl']})"
                    elif price >= pos["tp"]:
                        close_code = "TP"
                        close_reason = f"تحقق هدف الربح ({pos['tp']})"
                    elif len(closes) >= 25 and ema9 < ema21 and (tick_idx - pos["entry_tick"]) >= 8:
                        close_code = "SIGNAL"
                        close_reason = "تقاطع عكسي هابط (EMA9 < EMA21)"
                else:
                    if price >= pos["sl"]:
                        close_code = "SL"
                        close_reason = f"وصل السعر لوقف الخسارة ({pos['sl']})"
                    elif price <= pos["tp"]:
                        close_code = "TP"
                        close_reason = f"تحقق هدف الربح ({pos['tp']})"
                    elif len(closes) >= 25 and ema9 > ema21 and (tick_idx - pos["entry_tick"]) >= 8:
                        close_code = "SIGNAL"
                        close_reason = "تقاطع عكسي صاعد (EMA9 > EMA21)"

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

            max_loss = float(self.state["bot_config"].get("max_daily_loss_usd", 150.0))
            if self.state["bot_enabled"] and self.state["daily_pnl"] <= -abs(max_loss):
                self.state["bot_enabled"] = False
                self.state["bot_stop_reason"] = f"تم إيقاف البوت تلقائياً: وصلت الخسارة اليومية إلى ${abs(self.state['daily_pnl']):.2f}"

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
                    if len(closes) < 25:
                        continue
                    ema9_prev = compute_ema(closes[:-1], 9)
                    ema21_prev = compute_ema(closes[:-1], 21)
                    ema9_curr = compute_ema(closes, 9)
                    ema21_curr = compute_ema(closes, 21)
                    rsi = compute_rsi(closes, 14)
                    price = closes[-1]

                    side: Optional[str] = None
                    entry_reason = ""
                    if ema9_prev <= ema21_prev and ema9_curr > ema21_curr and rsi < 68.0:
                        side = "BUY"
                        entry_reason = f"تقاطع صاعد EMA9>EMA21 + RSI {rsi:.1f}"
                    elif ema9_prev >= ema21_prev and ema9_curr < ema21_curr and rsi > 32.0:
                        side = "SELL"
                        entry_reason = f"تقاطع هابط EMA9<EMA21 + RSI {rsi:.1f}"

                    if side:
                        sl_dist = sl_pips * cfg["pip_size"]
                        tp_dist = tp_pips * cfg["pip_size"]
                        sl = round(price - sl_dist if side == "BUY" else price + sl_dist, cfg["decimals"])
                        tp = round(price + tp_dist if side == "BUY" else price - tp_dist, cfg["decimals"])
                        tid = self.state["next_trade_id"]
                        self.state["next_trade_id"] += 1
                        self.state["open_positions"].append(
                            {
                                "id": tid,
                                "symbol": sym,
                                "side": side,
                                "lots": lots,
                                "entry": price,
                                "sl": sl,
                                "tp": tp,
                                "entry_tick": tick_idx,
                                "entry_reason": entry_reason,
                                "opened_at": now_iso,
                                "timeframe": self.state["active_timeframe"],
                                "mode": "آلي",
                            }
                        )
                        open_syms.add(sym)

            self._save()
            self._notify_clients()

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                **self.state,
                "assets_config": ASSETS_CONFIG,
                "timeframes": TIMEFRAMES,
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
            if "target_preset" in data:
                cfg["target_preset"] = str(data["target_preset"])
            if "bot_enabled" in data:
                want_on = bool(data["bot_enabled"])
                if want_on and not cfg["allowed_symbols"]:
                    return {"error": "اختر عملة واحدة على الأقل قبل تشغيل البوت"}
                self.state["bot_enabled"] = want_on
                if want_on:
                    self.state["bot_stop_reason"] = ""
            self._save()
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
            self._save()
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
                    self._save()
                    self._notify_clients()
                    return {"closed": closed}
            return {"error": "Trade not found"}

    def reset_demo(self) -> Dict[str, Any]:
        with self.update_cond:
            self.state = self._build_fresh_state()
            self._save()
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

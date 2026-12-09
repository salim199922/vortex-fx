#!/usr/bin/env python3
"""
Vortex FX Cloud Server (24/7 Real-Time SSE Streaming + Automated Bot)
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATE_FILE = BASE_DIR / "cloud_bot_state.json"

TIMEFRAMES = ["1M", "5M", "15M", "1H", "4H", "1D"]

ASSETS_CONFIG: Dict[str, Dict[str, Any]] = {
    "XAU/USD": {
        "name": "الذهب / الدولار",
        "price": 3774.28,
        "volatility": 1.65,
        "pip_size": 0.10,
        "pip_value_per_lot": 10.0,
        "decimals": 2,
        "spread": "2.5 pips",
    },
    "BTC/USD": {
        "name": "بيتكوين / الدولار",
        "price": 47497.58,
        "volatility": 42.0,
        "pip_size": 10.0,
        "pip_value_per_lot": 10.0,
        "decimals": 2,
        "spread": "18 pts",
    },
    "EUR/USD": {
        "name": "اليورو / الدولار",
        "price": 1.086875,
        "volatility": 0.00035,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "decimals": 5,
        "spread": "0.8 pips",
    },
    "GBP/USD": {
        "name": "الجنيه / الدولار",
        "price": 1.301815,
        "volatility": 0.00042,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "decimals": 5,
        "spread": "1.1 pips",
    },
    "USD/JPY": {
        "name": "الدولار / الين",
        "price": 160.7595,
        "volatility": 0.045,
        "pip_size": 0.01,
        "pip_value_per_lot": 6.22,
        "decimals": 3,
        "spread": "1.0 pips",
    },
    "USD/CHF": {
        "name": "الدولار / الفرنك",
        "price": 0.855515,
        "volatility": 0.00032,
        "pip_size": 0.0001,
        "pip_value_per_lot": 11.69,
        "decimals": 5,
        "spread": "1.2 pips",
    },
    "AUD/USD": {
        "name": "الأسترالي / الدولار",
        "price": 0.658300,
        "volatility": 0.00028,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "decimals": 5,
        "spread": "1.0 pips",
    },
    "USD/CAD": {
        "name": "الدولار / الكندي",
        "price": 1.424645,
        "volatility": 0.00033,
        "pip_size": 0.0001,
        "pip_value_per_lot": 7.02,
        "decimals": 5,
        "spread": "1.3 pips",
    },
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


class CloudTradingEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.update_cond = threading.Condition(self.lock)
        self.version = 0
        self.state: Dict[str, Any] = {}
        self._load_or_init()

    def _build_fresh_state(self) -> Dict[str, Any]:
        prices: Dict[str, float] = {}
        open_prices: Dict[str, float] = {}
        history: Dict[str, List[float]] = {}
        for sym, cfg in ASSETS_CONFIG.items():
            base = float(cfg["price"])
            hist = [base]
            for _ in range(59):
                step = random.gauss(0, cfg["volatility"] * 0.45)
                hist.append(round(max(cfg["pip_size"], hist[-1] + step), cfg["decimals"]))
            history[sym] = hist
            open_prices[sym] = hist[0]
            prices[sym] = hist[-1]

        return {
            "initial_balance": 10000.0,
            "demo_balance": 10000.0,
            "bot_enabled": True,
            "active_timeframe": "15M",
            "risk_pct": 1.5,
            "sl_pips": 25.0,
            "tp_pips": 50.0,
            "max_open_trades": 4,
            "next_trade_id": 1,
            "ticks": 0,
            "prices": prices,
            "open_prices": open_prices,
            "history": history,
            "open_positions": [],
            "closed_positions": [],
            "last_update_utc": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        }

    def _load_or_init(self) -> None:
        if STATE_FILE.exists():
            try:
                self.state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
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

    def _calc_lots(self, sym: str) -> float:
        cfg = ASSETS_CONFIG[sym]
        risk_usd = self.state["demo_balance"] * (self.state["risk_pct"] / 100.0)
        lots = risk_usd / (self.state["sl_pips"] * cfg["pip_value_per_lot"])
        return round(max(0.01, min(lots, 10.0)), 2)

    def step(self) -> None:
        with self.update_cond:
            self.state["ticks"] += 1
            tick_idx = self.state["ticks"]
            now_iso = datetime.now(timezone.utc).strftime("%H:%M:%S")
            self.state["last_update_utc"] = f"{now_iso} UTC"

            for sym, cfg in ASSETS_CONFIG.items():
                prev = float(self.state["prices"][sym])
                drift = random.gauss(0, cfg["volatility"] * 0.65)
                nxt = round(max(cfg["pip_size"], prev + drift), cfg["decimals"])
                self.state["prices"][sym] = nxt
                hist = self.state["history"][sym]
                hist.append(nxt)
                if len(hist) > 120:
                    self.state["history"][sym] = hist[-120:]

            still_open: List[Dict[str, Any]] = []
            for pos in self.state["open_positions"]:
                sym = pos["symbol"]
                cfg = ASSETS_CONFIG[sym]
                price = self.state["prices"][sym]
                side = pos["side"]
                hist = self.state["history"][sym]
                ema9 = compute_ema(hist, 9)
                ema21 = compute_ema(hist, 21)

                close_reason: Optional[str] = None
                close_code: Optional[str] = None

                if side == "BUY":
                    if price <= pos["sl"]:
                        close_code = "SL"
                        close_reason = f"وصل السعر لوقف الخسارة ({pos['sl']})"
                    elif price >= pos["tp"]:
                        close_code = "TP"
                        close_reason = f"تحقق هدف الربح ({pos['tp']})"
                    elif len(hist) >= 25 and ema9 < ema21 and (tick_idx - pos["entry_tick"]) >= 6:
                        close_code = "SIGNAL"
                        close_reason = "تقاطع عكسي هابط (EMA9 < EMA21)"
                else:
                    if price >= pos["sl"]:
                        close_code = "SL"
                        close_reason = f"وصل السعر لوقف الخسارة ({pos['sl']})"
                    elif price <= pos["tp"]:
                        close_code = "TP"
                        close_reason = f"تحقق هدف الربح ({pos['tp']})"
                    elif len(hist) >= 25 and ema9 > ema21 and (tick_idx - pos["entry_tick"]) >= 6:
                        close_code = "SIGNAL"
                        close_reason = "تقاطع عكسي صاعد (EMA9 > EMA21)"

                if close_code:
                    diff = (price - pos["entry"]) if side == "BUY" else (pos["entry"] - price)
                    pips = diff / cfg["pip_size"]
                    pnl = round(pips * cfg["pip_value_per_lot"] * pos["lots"], 2)
                    self.state["demo_balance"] = round(self.state["demo_balance"] + pnl, 2)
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

            if self.state["bot_enabled"] and len(self.state["open_positions"]) < self.state["max_open_trades"]:
                open_syms = {p["symbol"] for p in self.state["open_positions"]}
                for sym, cfg in ASSETS_CONFIG.items():
                    if sym in open_syms:
                        continue
                    if len(self.state["open_positions"]) >= self.state["max_open_trades"]:
                        break
                    hist = self.state["history"][sym]
                    if len(hist) < 25:
                        continue
                    ema9_prev = compute_ema(hist[:-1], 9)
                    ema21_prev = compute_ema(hist[:-1], 21)
                    ema9_curr = compute_ema(hist, 9)
                    ema21_curr = compute_ema(hist, 21)
                    rsi = compute_rsi(hist, 14)
                    price = hist[-1]

                    side: Optional[str] = None
                    entry_reason = ""
                    if ema9_prev <= ema21_prev and ema9_curr > ema21_curr and rsi < 68.0:
                        side = "BUY"
                        entry_reason = f"تقاطع صاعد EMA9>EMA21 + RSI {rsi:.1f}"
                    elif ema9_prev >= ema21_prev and ema9_curr < ema21_curr and rsi > 32.0:
                        side = "SELL"
                        entry_reason = f"تقاطع هابط EMA9<EMA21 + RSI {rsi:.1f}"

                    if side:
                        lots = self._calc_lots(sym)
                        sl_dist = self.state["sl_pips"] * cfg["pip_size"]
                        tp_dist = self.state["tp_pips"] * cfg["pip_size"]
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

    def toggle_bot(self, enabled: Optional[bool] = None) -> Dict[str, Any]:
        with self.update_cond:
            if enabled is None:
                self.state["bot_enabled"] = not self.state["bot_enabled"]
            else:
                self.state["bot_enabled"] = bool(enabled)
            self._save()
            self._notify_clients()
            return {"bot_enabled": self.state["bot_enabled"]}

    def set_timeframe(self, tf: str) -> Dict[str, Any]:
        with self.update_cond:
            if tf in TIMEFRAMES:
                self.state["active_timeframe"] = tf
                self._save()
                self._notify_clients()
            return {"active_timeframe": self.state["active_timeframe"]}

    def open_manual_trade(self, sym: str, side: str, tf: str) -> Dict[str, Any]:
        with self.update_cond:
            if sym not in ASSETS_CONFIG or side not in ("BUY", "SELL"):
                return {"error": "Invalid symbol or side"}
            cfg = ASSETS_CONFIG[sym]
            price = self.state["prices"][sym]
            lots = self._calc_lots(sym)
            sl_dist = self.state["sl_pips"] * cfg["pip_size"]
            tp_dist = self.state["tp_pips"] * cfg["pip_size"]
            sl = round(price - sl_dist if side == "BUY" else price + sl_dist, cfg["decimals"])
            tp = round(price + tp_dist if side == "BUY" else price - tp_dist, cfg["decimals"])
            rsi = compute_rsi(self.state["history"][sym], 14)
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
    interval = float(os.environ.get("BOT_INTERVAL_SEC", "1.0"))
    while True:
        time.sleep(max(0.4, interval))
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
        if parsed.path == "/api/toggle_bot":
            self._send_json(ENGINE.toggle_bot(data.get("enabled")))
            return
        if parsed.path == "/api/timeframe":
            self._send_json(ENGINE.set_timeframe(str(data.get("timeframe", "15M"))))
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
    print(f"Vortex FX Cloud Platform (Real-Time SSE) running on http://0.0.0.0:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down cleanly...")
        server.server_close()


if __name__ == "__main__":
    main()

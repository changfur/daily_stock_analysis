# -*- coding: utf-8 -*-
"""Relative strength (excess return / Alpha) vs market benchmark calculator.

Computes 5-trading-day and 20-trading-day excess returns of a stock relative to
its home-market benchmark (e.g. ``^TWII`` for Taiwan, ``^GSPC`` for US) using
the stock's already-fetched daily closes and an in-process cached benchmark
history (one fetch per market per run, strictly fail-open).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# market -> (yfinance_symbol, zh_name, en_name)
MARKET_BENCHMARKS: Dict[str, Tuple[str, str, str]] = {
    "tw": ("^TWII", "台湾加权指数", "TAIEX"),
    "us": ("^GSPC", "标普500指数", "S&P 500"),
    "hk": ("^HSI", "恒生指数", "Hang Seng"),
    "jp": ("^N225", "日经225", "Nikkei 225"),
    "kr": ("^KS11", "韩国综合指数", "KOSPI"),
}


def _period_return_pct(closes: Sequence[float], lookback: int) -> Optional[float]:
    if len(closes) <= lookback:
        return None
    try:
        end = float(closes[-1])
        start = float(closes[-(lookback + 1)])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(end) and math.isfinite(start)) or start <= 0:
        return None
    return round((end - start) / start * 100.0, 2)


def compute_relative_strength(
    stock_closes: Sequence[float],
    bench_closes: Sequence[float],
    *,
    benchmark_symbol: str,
    benchmark_name_zh: str,
    benchmark_name_en: str,
) -> Optional[Dict[str, Any]]:
    """Compute 5d and 20d excess returns (RS Alpha) of stock vs benchmark."""
    s5 = _period_return_pct(stock_closes, 5)
    b5 = _period_return_pct(bench_closes, 5)
    s20 = _period_return_pct(stock_closes, 20)
    b20 = _period_return_pct(bench_closes, 20)

    alpha_5d = round(s5 - b5, 2) if (s5 is not None and b5 is not None) else None
    alpha_20d = round(s20 - b20, 2) if (s20 is not None and b20 is not None) else None
    if alpha_5d is None and alpha_20d is None:
        return None

    primary = alpha_20d if alpha_20d is not None else alpha_5d
    if primary is not None and primary >= 5.0:
        regime = "strong_outperform"
    elif primary is not None and primary >= 1.5:
        regime = "outperform"
    elif primary is not None and primary <= -5.0:
        regime = "strong_underperform"
    elif primary is not None and primary <= -1.5:
        regime = "underperform"
    else:
        regime = "inline"

    return {
        "benchmark_symbol": benchmark_symbol,
        "benchmark_name_zh": benchmark_name_zh,
        "benchmark_name_en": benchmark_name_en,
        "stock_ret_5d": s5,
        "bench_ret_5d": b5,
        "rs_alpha_5d": alpha_5d,
        "stock_ret_20d": s20,
        "bench_ret_20d": b20,
        "rs_alpha_20d": alpha_20d,
        "regime": regime,
    }


class RelativeStrengthFetcher:
    """Thread-safe in-process cached benchmark fetcher for Relative Strength."""

    def __init__(self, *, cache_ttl_seconds: int = 900) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._lock = threading.Lock()
        self._bench_cache: Dict[str, Tuple[float, List[float]]] = {}
        self._inflight: Dict[str, threading.Lock] = {}

    def _get_symbol_lock(self, symbol: str) -> threading.Lock:
        with self._lock:
            lock = self._inflight.get(symbol)
            if lock is None:
                lock = threading.Lock()
                self._inflight[symbol] = lock
            return lock

    def _read_cached(self, symbol: str) -> Optional[List[float]]:
        with self._lock:
            entry = self._bench_cache.get(symbol)
            if entry is not None and (time.time() - entry[0]) < self._cache_ttl:
                return list(entry[1])
        return None

    def _fetch_benchmark_closes(self, symbol: str) -> Optional[List[float]]:
        cached = self._read_cached(symbol)
        if cached is not None:
            return cached
        with self._get_symbol_lock(symbol):
            cached = self._read_cached(symbol)
            if cached is not None:
                return cached
            try:
                import yfinance as yf

                hist = yf.Ticker(symbol).history(period="3mo", auto_adjust=False)
                if hist is None or hist.empty or "Close" not in hist.columns:
                    return None
                closes = [
                    float(v)
                    for v in hist["Close"].dropna().tolist()
                    if math.isfinite(float(v)) and float(v) > 0
                ]
                if len(closes) < 6:
                    return None
                with self._lock:
                    self._bench_cache[symbol] = (time.time(), closes)
                return list(closes)
            except Exception as exc:  # noqa: BLE001 - fail-open
                logger.info("[rel-strength] benchmark %s fetch failed: %s", symbol, exc)
                return None

    def get_relative_strength(
        self,
        market: str,
        stock_closes: Sequence[float],
    ) -> Optional[Dict[str, Any]]:
        """Compute stock RS vs its home-market benchmark, or ``None`` if unsupported/unavailable."""
        meta = MARKET_BENCHMARKS.get((market or "").strip().lower())
        if meta is None or not stock_closes or len(stock_closes) < 6:
            return None
        symbol, name_zh, name_en = meta
        bench_closes = self._fetch_benchmark_closes(symbol)
        if not bench_closes:
            return None
        return compute_relative_strength(
            stock_closes,
            bench_closes,
            benchmark_symbol=symbol,
            benchmark_name_zh=name_zh,
            benchmark_name_en=name_en,
        )

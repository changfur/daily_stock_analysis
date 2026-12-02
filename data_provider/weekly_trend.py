# -*- coding: utf-8 -*-
"""Weekly-timeframe trend & daily/weekly multi-timeframe resonance calculator.

Computes weekly moving averages (W-MA5 / W-MA10 / W-MA20), weekly MACD(12,26,9),
weekly Wilder RSI(14), and daily-vs-weekly resonance classification so medium-
to long-term analysis can distinguish "weekly bull + daily pullback" from
"weekly bear + daily dead-cat bounce".

Strictly fail-open: returns ``None`` for newly listed stocks (<10 weekly bars)
or when weekly data cannot be fetched.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from src.utils.rsi import wilder_rsi

logger = logging.getLogger(__name__)

_OFFSHORE_MARKETS = frozenset({"tw", "us", "hk", "jp", "kr"})


def _to_yf_symbol(code: str, market: str) -> str:
    c = (code or "").strip().upper()
    if not c:
        return ""
    if market == "hk":
        digits = c.replace("HK", "").replace(".HK", "").lstrip("0") or "0"
        return f"{digits.zfill(4)}.HK"
    if market == "tw":
        if c.endswith((".TW", ".TWO")):
            return c
        return f"{c}.TW"
    if market == "jp" and not c.endswith(".T"):
        return f"{c}.T"
    if market == "kr" and not c.endswith((".KS", ".KQ")):
        return f"{c}.KS"
    if market == "us" and "." in c:
        return c.replace(".", "-")
    return c


def resample_daily_to_weekly(daily_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Resample a daily OHLCV DataFrame into Friday-anchored weekly bars."""
    if daily_df is None or daily_df.empty or "close" not in daily_df.columns:
        return None
    df = daily_df.copy()
    if "date" in df.columns:
        df["_dt"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["_dt"]).set_index("_dt")
    elif isinstance(df.index, pd.DatetimeIndex):
        pass
    else:
        return None
    if df.empty:
        return None
    df = df.sort_index()
    agg: Dict[str, str] = {"close": "last"}
    if "open" in df.columns:
        agg["open"] = "first"
    if "high" in df.columns:
        agg["high"] = "max"
    if "low" in df.columns:
        agg["low"] = "min"
    if "volume" in df.columns:
        agg["volume"] = "sum"
    for col in agg:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    weekly = df.resample("W-FRI").agg(agg).dropna(subset=["close"])
    return weekly if not weekly.empty else None


def classify_timeframe_resonance(weekly_trend: str, daily_trend_status: Optional[str]) -> str:
    """Combine weekly structural direction with daily trend status."""
    wt = (weekly_trend or "").strip().lower()
    dt = (daily_trend_status or "").strip().lower()

    daily_bull = any(
        tok in dt for tok in ("strong_bull", "bull", "强势多头", "多头排列", "弱势多头")
    ) and not any(tok in dt for tok in ("bear", "空头"))
    daily_bear = any(
        tok in dt for tok in ("strong_bear", "bear", "空头", "弱势空头")
    )

    weekly_bull = wt in ("bull", "weak_bull")
    weekly_bear = wt in ("bear", "weak_bear")

    if weekly_bull and daily_bull:
        return "bull_resonance"
    if weekly_bull and (daily_bear or not daily_bull):
        return "bull_pullback_opportunity"
    if weekly_bear and daily_bull:
        return "bear_rebound_trap"
    if weekly_bear and daily_bear:
        return "bear_resonance"
    return "neutral_consolidation"


def compute_weekly_trend(
    weekly_df: pd.DataFrame,
    *,
    daily_trend_status: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Compute weekly MA5/MA10/MA20, weekly MACD(12,26,9), weekly RSI(14) & resonance."""
    if weekly_df is None or weekly_df.empty:
        return None
    close_col = "close" if "close" in weekly_df.columns else ("Close" if "Close" in weekly_df.columns else None)
    if close_col is None:
        return None

    closes = pd.to_numeric(weekly_df[close_col], errors="coerce").dropna()
    closes = closes[closes > 0]
    weeks_count = len(closes)
    if weeks_count < 10:
        return None

    latest_close = float(closes.iloc[-1])
    if not math.isfinite(latest_close) or latest_close <= 0:
        return None

    w_ma5 = round(float(closes.tail(5).mean()), 2)
    w_ma10 = round(float(closes.tail(10).mean()), 2)
    w_ma20 = round(float(closes.tail(20).mean()), 2) if weeks_count >= 20 else None

    bias_w_ma10 = round((latest_close - w_ma10) / w_ma10 * 100.0, 2) if w_ma10 > 0 else None
    bias_w_ma20 = (
        round((latest_close - w_ma20) / w_ma20 * 100.0, 2)
        if (w_ma20 is not None and w_ma20 > 0)
        else None
    )

    if w_ma20 is not None:
        if w_ma5 > w_ma10 > w_ma20 and latest_close >= w_ma10:
            weekly_trend = "bull"
        elif latest_close > w_ma20 and (w_ma5 >= w_ma10 or w_ma10 >= w_ma20):
            weekly_trend = "weak_bull"
        elif w_ma5 < w_ma10 < w_ma20 and latest_close <= w_ma10:
            weekly_trend = "bear"
        elif latest_close < w_ma20 and (w_ma5 <= w_ma10 or w_ma10 <= w_ma20):
            weekly_trend = "weak_bear"
        else:
            weekly_trend = "consolidation"
    else:
        if latest_close > w_ma5 > w_ma10:
            weekly_trend = "bull"
        elif latest_close > w_ma10:
            weekly_trend = "weak_bull"
        elif latest_close < w_ma5 < w_ma10:
            weekly_trend = "bear"
        elif latest_close < w_ma10:
            weekly_trend = "weak_bear"
        else:
            weekly_trend = "consolidation"

    # Weekly MACD(12, 26, 9) when >= 26 weekly bars exist
    w_macd_dif: Optional[float] = None
    w_macd_dea: Optional[float] = None
    w_macd_bar: Optional[float] = None
    w_macd_state: Optional[str] = None
    if weeks_count >= 26:
        ema12 = closes.ewm(span=12, adjust=False).mean()
        ema26 = closes.ewm(span=26, adjust=False).mean()
        dif_s = ema12 - ema26
        dea_s = dif_s.ewm(span=9, adjust=False).mean()
        bar_s = (dif_s - dea_s) * 2.0
        dif_v, dea_v, bar_v = float(dif_s.iloc[-1]), float(dea_s.iloc[-1]), float(bar_s.iloc[-1])
        if all(math.isfinite(v) for v in (dif_v, dea_v, bar_v)):
            w_macd_dif = round(dif_v, 2)
            w_macd_dea = round(dea_v, 2)
            w_macd_bar = round(bar_v, 2)
            if dif_v >= 0 and dea_v >= 0:
                w_macd_state = "above_zero_bull" if dif_v >= dea_v else "above_zero_fading"
            elif dif_v < 0 and dea_v < 0:
                w_macd_state = "below_zero_rebound" if dif_v > dea_v else "below_zero_bear"
            else:
                w_macd_state = "crossing_zero_up" if dif_v > dea_v else "crossing_zero_down"

    # Weekly Wilder RSI(14) when >= 15 weekly bars exist
    w_rsi_14: Optional[float] = None
    if weeks_count >= 15:
        try:
            rsi_series = wilder_rsi(closes, period=14)
            rsi_v = float(rsi_series.iloc[-1])
            if math.isfinite(rsi_v):
                w_rsi_14 = round(rsi_v, 1)
        except Exception:
            w_rsi_14 = None

    resonance = classify_timeframe_resonance(weekly_trend, daily_trend_status)

    return {
        "weeks_count": weeks_count,
        "weekly_close": round(latest_close, 2),
        "w_ma5": w_ma5,
        "w_ma10": w_ma10,
        "w_ma20": w_ma20,
        "bias_w_ma10_pct": bias_w_ma10,
        "bias_w_ma20_pct": bias_w_ma20,
        "weekly_trend": weekly_trend,
        "w_macd_dif": w_macd_dif,
        "w_macd_dea": w_macd_dea,
        "w_macd_bar": w_macd_bar,
        "w_macd_state": w_macd_state,
        "w_rsi_14": w_rsi_14,
        "resonance": resonance,
    }


class WeeklyTrendFetcher:
    """Thread-safe in-process cached weekly bar fetcher / resampler (fail-open)."""

    def __init__(self, *, cache_ttl_seconds: int = 900) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, pd.DataFrame]] = {}
        self._inflight: Dict[str, threading.Lock] = {}

    def _get_symbol_lock(self, symbol: str) -> threading.Lock:
        with self._lock:
            lock = self._inflight.get(symbol)
            if lock is None:
                lock = threading.Lock()
                self._inflight[symbol] = lock
            return lock

    def _read_cached(self, symbol: str) -> Optional[pd.DataFrame]:
        with self._lock:
            entry = self._cache.get(symbol)
            if entry is not None and (time.time() - entry[0]) < self._cache_ttl:
                return entry[1].copy()
        return None

    def _fetch_weekly_df_yf(self, symbol: str) -> Optional[pd.DataFrame]:
        cached = self._read_cached(symbol)
        if cached is not None:
            return cached
        with self._get_symbol_lock(symbol):
            cached = self._read_cached(symbol)
            if cached is not None:
                return cached
            try:
                import yfinance as yf

                hist = yf.Ticker(symbol).history(period="1y", interval="1wk", auto_adjust=True)
                if hist is None or hist.empty:
                    return None
                df = hist.copy()
                if "Close" in df.columns and "close" not in df.columns:
                    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
                if "close" not in df.columns or len(df) < 10:
                    return None
                with self._lock:
                    self._cache[symbol] = (time.time(), df)
                return df.copy()
            except Exception as exc:  # noqa: BLE001 - fail-open
                logger.info("[weekly-trend] %s fetch failed: %s", symbol, exc)
                return None

    def get_weekly_trend(
        self,
        code: str,
        market: str,
        daily_df: Optional[pd.DataFrame] = None,
        *,
        daily_trend_status: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Compute weekly trend & daily/weekly resonance, reusing daily_df when long enough."""
        weekly_df: Optional[pd.DataFrame] = None
        if daily_df is not None and len(daily_df) >= 100:
            weekly_df = resample_daily_to_weekly(daily_df)

        mkt = (market or "").strip().lower()
        if (weekly_df is None or len(weekly_df) < 10) and mkt in _OFFSHORE_MARKETS:
            yf_symbol = _to_yf_symbol(code, mkt)
            if yf_symbol:
                weekly_df = self._fetch_weekly_df_yf(yf_symbol)

        if weekly_df is None:
            return None
        return compute_weekly_trend(weekly_df, daily_trend_status=daily_trend_status)

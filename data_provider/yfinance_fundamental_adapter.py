# -*- coding: utf-8 -*-
"""
Yfinance fundamental adapter for HK/US markets (fail-open).

Mirrors the bundle shape of `AkshareFundamentalAdapter.get_fundamental_bundle`
so it can be plugged into `data_provider.base.get_fundamental_context()`
without changing downstream consumers. Adds HK/US-specific fields:

- ``earnings.financial_report.currency`` — financial statement currency
  (``USD`` / ``HKD`` / ``CNY``) from ``info.financialCurrency``. For HK ADRs
  yfinance commonly reports ``financialCurrency=CNY`` while trades settle in
  HKD, so this differs from the dividend currency below.
- ``earnings.dividend.currency`` — trading / dividend currency from
  ``info.currency`` (e.g. HKD for 0700.HK). Used to suffix 港元/美元/元 for
  per-share cash dividends and to scope the TTM yield denominator.
- ``earnings.dividend.ttm_dividend_yield_pct`` — computed as
  ``ttm_cash_dividend_per_share / latest_price * 100``, both sides in the
  trading currency (info.currentPrice/regularMarketPrice/previousClose).
  ``info.dividendYield`` is only used as a last-resort fallback and is
  passed through as-is (current yfinance reports it in percent units).
- ``belong_boards`` — derived from ``info.sector`` + ``info.industry``; the CN
  pipeline derives it from AkShare 板块名单, this is the HK/US analogue.

This adapter intentionally treats every yfinance call as best-effort and never
raises to caller. Partial data is allowed; downstream `_infer_block_status` will
mark the block as ``partial`` when only some fields are populated.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from .us_index_mapping import get_us_stock_yf_symbol

logger = logging.getLogger(__name__)


_INCOME_REVENUE_KEYS = ("Total Revenue", "TotalRevenue", "Revenue")
_INCOME_NET_PROFIT_KEYS = (
    "Net Income Common Stockholders",
    "Net Income From Continuing Operation Net Minority Interest",
    "Net Income",
    "NetIncome",
)
_CASHFLOW_OP_KEYS = (
    "Operating Cash Flow",
    "Cash Flow From Continuing Operating Activities",
    "Total Cash From Operating Activities",
)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result:  # NaN guard
        return None
    return result


def _ratio_to_pct(value: Any) -> Optional[float]:
    """yfinance returns ratios as decimal (0.166 = 16.6%); convert to percent."""
    raw = _safe_float(value)
    if raw is None:
        return None
    return round(raw * 100.0, 4)


def _pick_row(df: pd.DataFrame, keys) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    for key in keys:
        if key in df.index:
            try:
                return df.loc[key]
            except KeyError:
                continue
    return None


def _latest_value(row: Optional[pd.Series]) -> Optional[float]:
    if row is None or row.empty:
        return None
    try:
        return _safe_float(row.iloc[0])
    except IndexError:
        return None


def _yoy_from_row(row: Optional[pd.Series]) -> Optional[float]:
    """Statement-derived YoY: requires the same quarter one year earlier.

    The prior-year quarter is matched by date (within 45 days), not by
    position, so a quarter missing from the statement cannot shift the base.
    yfinance ``quarterly_*_stmt`` returns 4 quarters by default, so this
    typically returns None and callers fall back to ``info.revenueGrowth`` /
    ``info.earningsGrowth`` (already TTM YoY ratios). Doing QoQ via ``iloc[1]``
    is wrong for seasonal businesses — explicitly refuse it.
    """
    if row is None or row.empty:
        return None
    try:
        dates = pd.to_datetime(row.index)
    except (TypeError, ValueError):
        return None
    series = pd.Series(row.values, index=dates).sort_index(ascending=False)
    latest_date = series.index[0]
    latest = _safe_float(series.iloc[0])
    target = latest_date - pd.DateOffset(years=1)
    candidates = [(abs((d - target).days), d) for d in series.index[1:] if abs((d - target).days) <= 45]
    if not candidates:
        return None
    prev_year = _safe_float(series[min(candidates)[1]])
    if latest is None or prev_year in (None, 0):
        return None
    return round((latest - prev_year) / abs(prev_year) * 100.0, 4)


def _epoch_to_date(value: Any, tz_name: Optional[str] = None) -> Optional[str]:
    raw = _safe_float(value)
    if raw is None:
        return None
    tz: Any = timezone.utc
    if tz_name:
        try:
            from zoneinfo import ZoneInfo

            tz = ZoneInfo(tz_name)
        except Exception:
            tz = timezone.utc
    try:
        return datetime.fromtimestamp(raw, tz=tz).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _convert_to_yf_symbol(stock_code: str) -> str:
    """Convert internal code to yfinance ticker. Lightweight inline reproduction
    of YFinanceFetcher._convert_stock_code to avoid pulling the full fetcher
    into the fundamental path.
    """
    code = (stock_code or "").strip().upper()
    if not code:
        return code
    yf_symbol = get_us_stock_yf_symbol(code)
    if yf_symbol:
        return yf_symbol
    if code.startswith("HK"):
        digits = code[2:].lstrip("0") or "0"
        return f"{digits.zfill(4)}.HK"
    if "." in code:
        return code
    # Assume US ticker by default for non-HK / non-CN callers
    return code


class YfinanceFundamentalAdapter:
    """HK/US fundamental adapter backed by yfinance.

    Returns the same bundle keys as :class:`AkshareFundamentalAdapter` so the
    aggregation in :func:`data_provider.base.get_fundamental_context` can stay
    market-agnostic.
    """

    def get_fundamental_bundle(self, stock_code: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "status": "not_supported",
            "growth": {},
            "earnings": {},
            "institution": {},
            "boards": {},
            "belong_boards": [],
            "source_chain": [],
            "errors": [],
        }

        try:
            import yfinance as yf
        except Exception as exc:
            result["errors"].append(f"import_yfinance:{type(exc).__name__}")
            return result

        symbol = _convert_to_yf_symbol(stock_code)
        if not symbol:
            result["errors"].append("empty_symbol")
            return result

        ticker = yf.Ticker(symbol)
        info: Dict[str, Any] = {}
        try:
            info = ticker.get_info() if hasattr(ticker, "get_info") else (ticker.info or {})
            if not isinstance(info, dict):
                info = {}
        except Exception as exc:
            result["errors"].append(f"info:{type(exc).__name__}:{exc}")
            info = {}

        # Financial statements (income/cashflow) are reported in `financialCurrency`;
        # for HK ADRs that is often CNY even when the stock trades in HKD. Dividends
        # and live price are paid/quoted in `currency` — keep them separate so the
        # renderer can suffix per-block currency tags correctly.
        financial_currency = str(info.get("financialCurrency") or info.get("currency") or "").upper() or None
        dividend_currency = str(info.get("currency") or info.get("financialCurrency") or "").upper() or None

        # ---------------- growth block ----------------
        growth_payload: Dict[str, Any] = {
            "revenue_yoy": _ratio_to_pct(info.get("revenueGrowth")),
            "net_profit_yoy": _ratio_to_pct(info.get("earningsGrowth")),
            "roe": _ratio_to_pct(info.get("returnOnEquity")),
            "gross_margin": _ratio_to_pct(info.get("grossMargins")),
        }
        if any(v is not None for v in growth_payload.values()):
            result["growth"] = growth_payload
            result["source_chain"].append("growth:yfinance.info")

        # ---------------- financial_report ----------------
        report_date: Optional[str] = None
        revenue_latest: Optional[float] = None
        net_profit_latest: Optional[float] = None
        operating_cash_flow_latest: Optional[float] = None
        revenue_row = None
        net_profit_row = None

        try:
            income_df = ticker.quarterly_income_stmt
        except Exception as exc:
            result["errors"].append(f"quarterly_income_stmt:{type(exc).__name__}")
            income_df = None
        if income_df is not None and not income_df.empty:
            try:
                if all(hasattr(col, "to_pydatetime") or isinstance(col, (datetime, pd.Timestamp)) for col in income_df.columns):
                    income_df = income_df.reindex(columns=sorted(income_df.columns, reverse=True))
                first_col = income_df.columns[0]
                ts = pd.to_datetime(first_col, errors="coerce")
                if pd.notna(ts):
                    report_date = ts.date().isoformat()
            except Exception:
                pass
            revenue_row = _pick_row(income_df, _INCOME_REVENUE_KEYS)
            net_profit_row = _pick_row(income_df, _INCOME_NET_PROFIT_KEYS)
            revenue_latest = _latest_value(revenue_row)
            net_profit_latest = _latest_value(net_profit_row)

        try:
            cashflow_df = ticker.quarterly_cashflow
        except Exception as exc:
            result["errors"].append(f"quarterly_cashflow:{type(exc).__name__}")
            cashflow_df = None
        if cashflow_df is not None and not cashflow_df.empty:
            operating_cash_flow_latest = _latest_value(_pick_row(cashflow_df, _CASHFLOW_OP_KEYS))

        # Fallback to TTM aggregates from .info when quarterly statements are
        # unavailable — still produces a non-empty row.
        if revenue_latest is None:
            revenue_latest = _safe_float(info.get("totalRevenue"))
        if operating_cash_flow_latest is None:
            operating_cash_flow_latest = _safe_float(info.get("operatingCashflow"))
        if net_profit_latest is None and revenue_latest is not None:
            margin = _safe_float(info.get("profitMargins"))
            if margin is not None:
                net_profit_latest = revenue_latest * margin

        # Statement-derived YoY (requires the same quarter a year earlier) is preferred
        # over .info ratios; otherwise keep the TTM growth values already set
        # from info.revenueGrowth / info.earningsGrowth above. Refuse QoQ
        # fallback — it produces misleading numbers for seasonal businesses.
        statement_revenue_yoy = _yoy_from_row(revenue_row)
        statement_net_profit_yoy = _yoy_from_row(net_profit_row)
        if statement_revenue_yoy is not None:
            growth_payload["revenue_yoy"] = statement_revenue_yoy
        if statement_net_profit_yoy is not None:
            growth_payload["net_profit_yoy"] = statement_net_profit_yoy
        if any(v is not None for v in growth_payload.values()):
            result["growth"] = growth_payload

        financial_report = {
            "report_date": report_date,
            "revenue": revenue_latest,
            "net_profit_parent": net_profit_latest,
            "operating_cash_flow": operating_cash_flow_latest,
            "roe": growth_payload.get("roe"),
            "currency": financial_currency,
        }
        if any(v is not None and v != "" for v in financial_report.values()):
            result.setdefault("earnings", {})["financial_report"] = financial_report
            result["source_chain"].append("earnings.financial_report:yfinance")

        # ---------------- quarterly 4Q trend & free cash flow (zero extra HTTP calls) ----------------
        try:
            _gross_keys = ("Gross Profit", "GrossProfit")
            _op_inc_keys = ("Operating Income", "OperatingIncome", "EBIT")
            _fcf_keys = ("Free Cash Flow", "FreeCashFlow")
            _capex_keys = ("Capital Expenditure", "Capital Expenditures", "Purchase Of PPE")

            gp_row = _pick_row(income_df, _gross_keys) if income_df is not None and not income_df.empty else None
            op_inc_row = _pick_row(income_df, _op_inc_keys) if income_df is not None and not income_df.empty else None
            op_cf_row = _pick_row(cashflow_df, _CASHFLOW_OP_KEYS) if cashflow_df is not None and not cashflow_df.empty else None
            fcf_row = _pick_row(cashflow_df, _fcf_keys) if cashflow_df is not None and not cashflow_df.empty else None
            capex_row = _pick_row(cashflow_df, _capex_keys) if cashflow_df is not None and not cashflow_df.empty else None

            def _series_by_iso_date(row: Optional[pd.Series]) -> Dict[str, float]:
                out: Dict[str, float] = {}
                if row is None or getattr(row, "empty", True):
                    return out
                for idx, val in row.items():
                    fv = _safe_float(val)
                    if fv is None:
                        continue
                    ts_val = pd.to_datetime(idx, errors="coerce")
                    if pd.notna(ts_val):
                        out[ts_val.date().isoformat()] = fv
                return out

            rev_map = _series_by_iso_date(revenue_row)
            gp_map = _series_by_iso_date(gp_row)
            op_inc_map = _series_by_iso_date(op_inc_row)
            op_cf_map = _series_by_iso_date(op_cf_row)
            fcf_map = _series_by_iso_date(fcf_row)
            capex_map = _series_by_iso_date(capex_row)

            all_q_dates = sorted(set(rev_map.keys()) | set(op_cf_map.keys()) | set(fcf_map.keys()))
            recent_dates = all_q_dates[-4:]
            quarters_list: List[Dict[str, Any]] = []
            for qd in recent_dates:
                rev_v = rev_map.get(qd)
                gp_v = gp_map.get(qd)
                op_v = op_inc_map.get(qd)
                ocf_v = op_cf_map.get(qd)
                fcf_v = fcf_map.get(qd)
                if fcf_v is None and ocf_v is not None and qd in capex_map:
                    # yfinance Capital Expenditure is typically negative; handle either sign safely
                    capex_v = capex_map[qd]
                    fcf_v = ocf_v + capex_v if capex_v <= 0 else ocf_v - capex_v
                gm_pct = round(gp_v / rev_v * 100.0, 2) if (gp_v is not None and rev_v not in (None, 0)) else None
                om_pct = round(op_v / rev_v * 100.0, 2) if (op_v is not None and rev_v not in (None, 0)) else None
                q_item: Dict[str, Any] = {"period": qd}
                if rev_v is not None:
                    q_item["revenue"] = round(rev_v, 2)
                if gm_pct is not None:
                    q_item["gross_margin_pct"] = gm_pct
                if om_pct is not None:
                    q_item["operating_margin_pct"] = om_pct
                if ocf_v is not None:
                    q_item["operating_cash_flow"] = round(ocf_v, 2)
                if fcf_v is not None:
                    q_item["free_cash_flow"] = round(fcf_v, 2)
                quarters_list.append(q_item)

            if len(quarters_list) >= 2:
                q_trend: Dict[str, Any] = {
                    "currency": financial_currency,
                    "quarters": quarters_list,
                }
                # Revenue trajectory: prefer YoY growth to avoid false "contracting" flags on
                # seasonal businesses (e.g. AMZN Q4 holiday peak -> Q1).
                rev_vals = [q["revenue"] for q in quarters_list if q.get("revenue") is not None]
                if len(rev_vals) >= 3:
                    qoq_changes = [
                        round((rev_vals[i] - rev_vals[i - 1]) / abs(rev_vals[i - 1]) * 100.0, 2)
                        for i in range(1, len(rev_vals))
                        if rev_vals[i - 1] != 0
                    ]
                    if qoq_changes:
                        q_trend["revenue_qoq_pct_series"] = qoq_changes
                    ref_yoy = growth_payload.get("revenue_yoy")
                    if ref_yoy is not None:
                        if ref_yoy < 0:
                            q_trend["revenue_momentum"] = "contracting"
                        elif len(qoq_changes) >= 2 and qoq_changes[-1] > qoq_changes[-2] + 1.5 and qoq_changes[-1] > 0:
                            q_trend["revenue_momentum"] = "accelerating"
                        elif ref_yoy >= 10.0:
                            q_trend["revenue_momentum"] = "steady_growth"
                        elif len(qoq_changes) >= 2 and qoq_changes[-1] < qoq_changes[-2] - 2.0 and qoq_changes[-1] < 0:
                            q_trend["revenue_momentum"] = "decelerating"
                        else:
                            q_trend["revenue_momentum"] = "steady_growth"
                    elif rev_vals[-1] > rev_vals[0]:
                        if len(qoq_changes) >= 2 and qoq_changes[-1] > qoq_changes[-2] + 1.5 and qoq_changes[-1] > 0:
                            q_trend["revenue_momentum"] = "accelerating"
                        elif len(qoq_changes) >= 2 and qoq_changes[-1] < qoq_changes[-2] - 2.0:
                            q_trend["revenue_momentum"] = "decelerating"
                        else:
                            q_trend["revenue_momentum"] = "steady_growth"
                    elif qoq_changes and qoq_changes[-1] < 0:
                        q_trend["revenue_momentum"] = "contracting"
                    else:
                        q_trend["revenue_momentum"] = "decelerating"

                gm_vals = [q["gross_margin_pct"] for q in quarters_list if q.get("gross_margin_pct") is not None]
                if len(gm_vals) >= 2:
                    gm_delta = round(gm_vals[-1] - gm_vals[0], 2)
                    q_trend["gross_margin_delta_pp"] = gm_delta
                    if gm_delta >= 1.0:
                        q_trend["gross_margin_trend"] = "expanding"
                    elif gm_delta <= -1.0:
                        q_trend["gross_margin_trend"] = "compressing"
                    else:
                        q_trend["gross_margin_trend"] = "stable"

                fcf_vals = [q["free_cash_flow"] for q in quarters_list if q.get("free_cash_flow") is not None]
                if fcf_vals:
                    pos_cnt = sum(1 for v in fcf_vals if v > 0)
                    q_trend["fcf_positive_quarters"] = pos_cnt
                    q_trend["fcf_total_quarters"] = len(fcf_vals)
                    q_trend["latest_free_cash_flow"] = fcf_vals[-1]

                result.setdefault("earnings", {})["quarterly_trend"] = q_trend
                result["source_chain"].append("earnings.quarterly_trend:yfinance")
        except Exception as exc:
            result["errors"].append(f"quarterly_trend:{type(exc).__name__}")

        # ---------------- EPS surprise streak & analyst estimate revisions (non-ETF, fail-open) ----------------
        quote_type = str(info.get("quoteType") or "").strip().upper()
        if quote_type != "ETF":
            try:
                eh_df = getattr(ticker, "earnings_history", None)
                if isinstance(eh_df, pd.DataFrame) and not eh_df.empty:
                    eh_sorted = eh_df.sort_index().tail(4)
                    surprise_rows: List[Dict[str, Any]] = []
                    for idx, row_s in eh_sorted.iterrows():
                        eps_est = _safe_float(row_s.get("epsEstimate"))
                        eps_act = _safe_float(row_s.get("epsActual"))
                        raw_surp = _safe_float(row_s.get("surprisePercent"))
                        # Compute surprise percentage directly from actual vs estimate whenever possible
                        # to avoid ratio-vs-percent ambiguity on large surprises (>500%).
                        if eps_act is not None and eps_est is not None and abs(eps_est) > 1e-9:
                            surp_pct: Optional[float] = round((eps_act - eps_est) / abs(eps_est) * 100.0, 2)
                        elif raw_surp is not None:
                            surp_pct = round(raw_surp * 100.0, 2) if abs(raw_surp) <= 5.0 else round(raw_surp, 2)
                        else:
                            surp_pct = None
                        if eps_est is None and eps_act is None and surp_pct is None:
                            continue
                        ts_val = pd.to_datetime(idx, errors="coerce")
                        period_str = ts_val.date().isoformat() if pd.notna(ts_val) else str(idx)
                        item: Dict[str, Any] = {"period": period_str}
                        if eps_est is not None:
                            item["eps_estimate"] = round(eps_est, 4)
                        if eps_act is not None:
                            item["eps_actual"] = round(eps_act, 4)
                        if surp_pct is not None:
                            item["surprise_pct"] = surp_pct
                        surprise_rows.append(item)
                    if surprise_rows:
                        beat_cnt = sum(
                            1
                            for r in surprise_rows
                            if (r.get("surprise_pct") is not None and r["surprise_pct"] > 0)
                            or (
                                r.get("eps_actual") is not None
                                and r.get("eps_estimate") is not None
                                and r["eps_actual"] > r["eps_estimate"]
                            )
                        )
                        miss_cnt = sum(
                            1
                            for r in surprise_rows
                            if (r.get("surprise_pct") is not None and r["surprise_pct"] < 0)
                            or (
                                r.get("eps_actual") is not None
                                and r.get("eps_estimate") is not None
                                and r["eps_actual"] < r["eps_estimate"]
                            )
                        )
                        valid_surps = [r["surprise_pct"] for r in surprise_rows if r.get("surprise_pct") is not None]
                        surprise_payload: Dict[str, Any] = {
                            "quarters": surprise_rows,
                            "beat_count": beat_cnt,
                            "miss_count": miss_cnt,
                            "total_quarters": len(surprise_rows),
                        }
                        if valid_surps:
                            surprise_payload["avg_surprise_pct"] = round(sum(valid_surps) / len(valid_surps), 2)
                        result.setdefault("earnings", {})["earnings_surprise"] = surprise_payload
                        result["source_chain"].append("earnings.earnings_surprise:yfinance")
            except Exception as exc:
                result["errors"].append(f"earnings_history:{type(exc).__name__}")

            try:
                rev_df = getattr(ticker, "eps_revisions", None)
                if isinstance(rev_df, pd.DataFrame) and not rev_df.empty:
                    rev_periods: Dict[str, Dict[str, int]] = {}
                    total_up_30 = 0
                    total_down_30 = 0
                    for period_key in ("0q", "+1q", "0y", "+1y"):
                        if period_key not in rev_df.index:
                            continue
                        row_r = rev_df.loc[period_key]
                        up30 = _safe_float(row_r.get("upLast30days"))
                        dn30 = _safe_float(row_r.get("downLast30days"))
                        up7 = _safe_float(row_r.get("upLast7days"))
                        dn7 = _safe_float(row_r.get("downLast7days"))
                        if up30 is None and dn30 is None:
                            continue
                        up30_i = int(up30 or 0)
                        dn30_i = int(dn30 or 0)
                        entry = {"up_30d": up30_i, "down_30d": dn30_i}
                        if up7 is not None or dn7 is not None:
                            entry["up_7d"] = int(up7 or 0)
                            entry["down_7d"] = int(dn7 or 0)
                        rev_periods[period_key] = entry
                        total_up_30 += up30_i
                        total_down_30 += dn30_i
                    if rev_periods:
                        if total_up_30 > total_down_30 and total_up_30 >= 2:
                            direction = "upward"
                        elif total_down_30 > total_up_30 and total_down_30 >= 2:
                            direction = "downward"
                        elif total_up_30 == 0 and total_down_30 == 0:
                            direction = "flat"
                        else:
                            direction = "mixed"
                        result.setdefault("earnings", {})["eps_revisions"] = {
                            "periods": rev_periods,
                            "total_up_30d": total_up_30,
                            "total_down_30d": total_down_30,
                            "direction": direction,
                        }
                        result["source_chain"].append("earnings.eps_revisions:yfinance")
            except Exception as exc:
                result["errors"].append(f"eps_revisions:{type(exc).__name__}")

        # ---------------- dividend block ----------------
        exchange_tz = str(info.get("exchangeTimezoneName") or "").strip() or None
        if not exchange_tz:
            if symbol.endswith((".TW", ".TWO")):
                exchange_tz = "Asia/Taipei"
            elif symbol.endswith(".HK"):
                exchange_tz = "Asia/Hong_Kong"
            elif symbol.endswith(".T"):
                exchange_tz = "Asia/Tokyo"
            elif symbol.endswith((".KS", ".KQ")):
                exchange_tz = "Asia/Seoul"
            elif "." not in symbol:
                exchange_tz = "America/New_York"

        events: List[Dict[str, Any]] = []
        as_of_date = datetime.now(timezone.utc).date()
        upcoming_as_of_date = as_of_date
        if exchange_tz:
            try:
                from zoneinfo import ZoneInfo

                upcoming_as_of_date = datetime.now(ZoneInfo(exchange_tz)).date()
            except Exception:
                upcoming_as_of_date = as_of_date
        try:
            div_series = ticker.dividends
        except Exception as exc:
            result["errors"].append(f"dividends:{type(exc).__name__}")
            div_series = None
        if div_series is not None and not div_series.empty:
            # yfinance 1.2.x returns Ticker.dividends as a single-column DataFrame, not a
            # Series; coerce so `.items()` yields (timestamp, value) rather than
            # (column_name, Series). Otherwise every event is dropped (`_safe_float(Series)`
            # -> None) and TTM silently falls back to the annual-rate estimate.
            if hasattr(div_series, "columns"):
                div_series = div_series.iloc[:, 0]
            try:
                cutoff = pd.Timestamp(as_of_date).tz_localize(div_series.index.tz) - pd.Timedelta(days=365)
                for ts, value in div_series.items():
                    per_share = _safe_float(value)
                    if per_share is None or per_share <= 0:
                        continue
                    try:
                        event_date = pd.Timestamp(ts).date().isoformat()
                    except Exception:
                        continue
                    events.append({
                        "event_date": event_date,
                        "ex_dividend_date": event_date,
                        "record_date": None,
                        "announcement_date": None,
                        "cash_dividend_per_share": per_share,
                        "is_pre_tax": True,
                    })
                ttm_events = []
                for item in events:
                    try:
                        event_ts = pd.Timestamp(item["event_date"]).tz_localize(div_series.index.tz)
                    except Exception:
                        continue
                    if event_ts >= cutoff:
                        ttm_events.append(item)
            except Exception as exc:
                result["errors"].append(f"dividend_window:{type(exc).__name__}")
                ttm_events = []
        else:
            ttm_events = []

        ttm_cash = sum(item["cash_dividend_per_share"] for item in ttm_events) if ttm_events else None
        if ttm_cash is None:
            ttm_cash = _safe_float(info.get("trailingAnnualDividendRate"))

        if events or ttm_cash is not None:
            events.sort(key=lambda item: item.get("event_date") or "", reverse=True)
            dividend_payload: Dict[str, Any] = {
                "events": events[:5],
                "ttm_event_count": len(ttm_events),
                "ttm_cash_dividend_per_share": round(ttm_cash, 6) if ttm_cash is not None else None,
                "coverage": "cash_dividend_pre_tax",
                "currency": dividend_currency,
                "as_of": as_of_date.isoformat(),
            }

            # Yield: prefer recomputing from TTM cash / latest price so the
            # numerator and denominator are consistent (and both in the trading
            # currency). yfinance's `info.dividendYield` is now reported in
            # percent units, but past versions returned a ratio and some ADR
            # payloads still drift — keep it as a last-resort passthrough only.
            latest_price = (
                _safe_float(info.get("currentPrice"))
                or _safe_float(info.get("regularMarketPrice"))
                or _safe_float(info.get("previousClose"))
            )
            yield_pct: Optional[float] = None
            if ttm_cash is not None and latest_price not in (None, 0):
                yield_pct = round(float(ttm_cash) / float(latest_price) * 100.0, 4)
            elif _safe_float(info.get("trailingAnnualDividendYield")) is not None:
                yield_pct = _ratio_to_pct(info.get("trailingAnnualDividendYield"))
            else:
                raw_yield = _safe_float(info.get("dividendYield"))
                if raw_yield is not None:
                    # Pass through as-is; current yfinance already returns percent.
                    yield_pct = round(raw_yield, 4)
            if yield_pct is not None:
                dividend_payload["ttm_dividend_yield_pct"] = yield_pct
            result.setdefault("earnings", {})["dividend"] = dividend_payload
            result["source_chain"].append("earnings.dividend:yfinance")

        # ---------------- analyst consensus & forward valuation ----------------
        consensus_payload: Dict[str, Any] = {}
        forward_pe = _safe_float(info.get("forwardPE"))
        if forward_pe is not None and forward_pe > 0:
            consensus_payload["forward_pe"] = round(forward_pe, 2)
        target_mean = _safe_float(info.get("targetMeanPrice"))
        if target_mean is not None and target_mean > 0:
            consensus_payload["target_mean_price"] = round(target_mean, 2)
        target_high = _safe_float(info.get("targetHighPrice"))
        if target_high is not None and target_high > 0:
            consensus_payload["target_high_price"] = round(target_high, 2)
        target_low = _safe_float(info.get("targetLowPrice"))
        if target_low is not None and target_low > 0:
            consensus_payload["target_low_price"] = round(target_low, 2)
        rec_key = str(info.get("recommendationKey") or "").strip().lower()
        if rec_key and rec_key != "none":
            consensus_payload["recommendation_key"] = rec_key
        analyst_cnt = info.get("numberOfAnalystOpinions")
        try:
            if not isinstance(analyst_cnt, bool) and analyst_cnt is not None and int(analyst_cnt) > 0:
                consensus_payload["analyst_count"] = int(analyst_cnt)
        except (TypeError, ValueError):
            pass
        if consensus_payload:
            if dividend_currency:
                consensus_payload["currency"] = dividend_currency
            result.setdefault("earnings", {})["analyst_consensus"] = consensus_payload
            result["source_chain"].append("earnings.analyst_consensus:yfinance.info")

        # ---------------- upcoming earnings & ex-dividend calendar ----------------
        upcoming_events: Dict[str, Any] = {}
        cal = None
        try:
            cal = getattr(ticker, "calendar", None)
        except Exception:
            cal = None

        def _parse_cal_date(raw_val: Any) -> Optional[Any]:
            if raw_val is None or isinstance(raw_val, bool):
                return None
            if isinstance(raw_val, datetime):
                return raw_val.date()
            if hasattr(raw_val, "year") and hasattr(raw_val, "month") and hasattr(raw_val, "day") and not isinstance(raw_val, (int, float, str)):
                try:
                    return datetime(int(raw_val.year), int(raw_val.month), int(raw_val.day)).date()
                except Exception:
                    return None
            if isinstance(raw_val, (int, float)):
                iso = _epoch_to_date(raw_val, tz_name=exchange_tz)
                return datetime.strptime(iso, "%Y-%m-%d").date() if iso else None
            if isinstance(raw_val, str):
                text = raw_val.strip()[:10]
                try:
                    return datetime.strptime(text, "%Y-%m-%d").date()
                except ValueError:
                    return None
            return None

        earnings_candidates = []
        ex_div_candidate = None
        if isinstance(cal, dict):
            raw_ed = cal.get("Earnings Date")
            if isinstance(raw_ed, (list, tuple)):
                earnings_candidates.extend(raw_ed)
            elif raw_ed is not None:
                earnings_candidates.append(raw_ed)
            ex_div_candidate = cal.get("Ex-Dividend Date")

        if not earnings_candidates and info.get("earningsTimestamp") is not None:
            earnings_candidates.append(info.get("earningsTimestamp"))
        if ex_div_candidate is None and info.get("exDividendDate") is not None:
            ex_div_candidate = info.get("exDividendDate")

        parsed_earnings = sorted(
            d for d in (_parse_cal_date(item) for item in earnings_candidates)
            if d is not None and d >= upcoming_as_of_date
        )
        if parsed_earnings:
            next_ed = parsed_earnings[0]
            upcoming_events["next_earnings_date"] = next_ed.isoformat()
            upcoming_events["days_to_earnings"] = (next_ed - upcoming_as_of_date).days

        parsed_ex_div = _parse_cal_date(ex_div_candidate)
        if parsed_ex_div is not None and parsed_ex_div >= upcoming_as_of_date:
            upcoming_events["next_ex_dividend_date"] = parsed_ex_div.isoformat()
            upcoming_events["days_to_ex_dividend"] = (parsed_ex_div - upcoming_as_of_date).days

        if upcoming_events:
            upcoming_events["as_of"] = upcoming_as_of_date.isoformat()
            result.setdefault("earnings", {})["upcoming_events"] = upcoming_events
            result["source_chain"].append("earnings.upcoming_events:yfinance")

        # ---------------- long-term position (52w range, MA50/MA200, Beta) ----------------
        lt_position: Dict[str, Any] = {}
        spot_price = (
            _safe_float(info.get("currentPrice"))
            or _safe_float(info.get("regularMarketPrice"))
            or _safe_float(info.get("previousClose"))
        )
        w52_high = _safe_float(info.get("fiftyTwoWeekHigh"))
        w52_low = _safe_float(info.get("fiftyTwoWeekLow"))
        ma50_val = _safe_float(info.get("fiftyDayAverage"))
        ma200_val = _safe_float(info.get("twoHundredDayAverage"))
        beta_val = _safe_float(info.get("beta"))

        if w52_high is not None and w52_high > 0:
            lt_position["week52_high"] = round(w52_high, 2)
        if w52_low is not None and w52_low > 0:
            lt_position["week52_low"] = round(w52_low, 2)
        if spot_price is not None and spot_price > 0:
            if w52_high is not None and w52_high > 0:
                lt_position["drawdown_from_52w_high_pct"] = round(
                    (spot_price - w52_high) / w52_high * 100.0, 2
                )
            if (
                w52_high is not None
                and w52_low is not None
                and w52_high > w52_low > 0
            ):
                pos_pct = (spot_price - w52_low) / (w52_high - w52_low) * 100.0
                lt_position["position_in_52w_range_pct"] = round(
                    max(0.0, min(100.0, pos_pct)), 1
                )
        if ma50_val is not None and ma50_val > 0:
            lt_position["ma50"] = round(ma50_val, 2)
            if spot_price is not None and spot_price > 0:
                lt_position["bias_ma50_pct"] = round((spot_price - ma50_val) / ma50_val * 100.0, 2)
        if ma200_val is not None and ma200_val > 0:
            lt_position["ma200"] = round(ma200_val, 2)
            if spot_price is not None and spot_price > 0:
                lt_position["bias_ma200_pct"] = round((spot_price - ma200_val) / ma200_val * 100.0, 2)
        if beta_val is not None and -5.0 <= beta_val <= 10.0:
            lt_position["beta"] = round(beta_val, 2)

        if lt_position:
            if dividend_currency:
                lt_position["currency"] = dividend_currency
            result.setdefault("earnings", {})["long_term_position"] = lt_position
            result["source_chain"].append("earnings.long_term_position:yfinance.info")

        # ---------------- belong_boards (sector + industry) ----------------
        belong_boards: List[Dict[str, Any]] = []
        sector_name = str(info.get("sector") or info.get("sectorDisp") or "").strip()
        if sector_name:
            belong_boards.append({"name": sector_name, "type": "行业"})
        industry_name = str(info.get("industry") or info.get("industryDisp") or "").strip()
        if industry_name and industry_name != sector_name:
            belong_boards.append({"name": industry_name, "type": "概念"})
        if belong_boards:
            result["belong_boards"] = belong_boards
            result["source_chain"].append("belong_boards:yfinance.info")

        has_content = bool(
            result.get("growth")
            or result.get("earnings")
            or result.get("belong_boards")
        )
        result["status"] = "partial" if has_content else "not_supported"
        return result

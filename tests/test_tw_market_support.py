# -*- coding: utf-8 -*-
"""Regression tests for Taiwan (台股) suffix-only market support.

Mirrors tests/test_jp_kr_market_support.py (Issue #1718). Taiwan stocks use the
Yahoo Finance suffix forms ``NNNN.TW`` (TWSE-listed) and ``NNNN.TWO`` (TPEx/OTC),
with a 4-6 digit base (wider than JP ``.T``'s 4-5 to cover ETFs like 00878 /
006208). Bare numeric codes keep their existing A-share semantics.
"""

from unittest.mock import patch

import pandas as pd
from data_provider.base import BaseFetcher, DataFetchError, DataFetcherManager, normalize_stock_code
from data_provider.yfinance_fetcher import YfinanceFetcher
from src.core.trading_calendar import MARKET_EXCHANGE, MARKET_TIMEZONE, get_market_for_stock
from src.market_context import detect_market, get_market_guidelines
from src.services.stock_code_utils import is_code_like, normalize_code


class _FakeFetcher(BaseFetcher):
    def __init__(self, name: str, should_fail: bool = False):
        self.name = name
        self.priority = 0 if name != "YfinanceFetcher" else 4
        self.calls = []
        self.should_fail = should_fail

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        raise NotImplementedError

    def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        raise NotImplementedError

    def get_daily_data(self, stock_code, start_date=None, end_date=None, days=30):
        self.calls.append(stock_code)
        if self.should_fail:
            raise DataFetchError(f"{self.name} should not be called for {stock_code}")
        return pd.DataFrame(
            {
                "date": [pd.Timestamp("2026-06-23")],
                "open": [1.0],
                "high": [1.0],
                "low": [1.0],
                "close": [1.0],
                "volume": [100],
                "amount": [100.0],
                "pct_chg": [0.0],
            }
        )


def test_normalize_and_detect_tw_suffix_codes() -> None:
    assert normalize_stock_code("2330.tw") == "2330.TW"
    assert normalize_stock_code("6505.two") == "6505.TWO"
    assert normalize_stock_code("00878.tw") == "00878.TW"
    assert normalize_stock_code("006208.tw") == "006208.TW"

    assert detect_market("2330.TW") == "tw"
    assert detect_market("0050.TW") == "tw"
    assert detect_market("006208.TW") == "tw"  # 6-digit ETF
    assert detect_market("6505.TWO") == "tw"
    # Bare numeric codes must stay A-share to avoid collision with .TW opt-in.
    assert detect_market("2330") == "cn"

    assert get_market_for_stock("2330.TW") == "tw"
    assert get_market_for_stock("6505.TWO") == "tw"
    # A bare 6-digit code that doubles as a TW ETF (e.g. 006208) must stay
    # A-share without the explicit .TW suffix. (Bare 4-digit codes like "2330"
    # are unrecognized -> None / fail-open, which is existing behavior.)
    assert get_market_for_stock("006208") == "cn"

    assert is_code_like("2330.TW") is True
    assert is_code_like("6505.TWO") is True
    assert normalize_code("6505.TWO") == "6505.TWO"
    assert normalize_code("2330.TW") == "2330.TW"


def test_market_guidelines_for_tw_keep_taiwan_context() -> None:
    tw_guidelines = get_market_guidelines("2330.TW")

    assert "台股" in tw_guidelines
    # Taiwan keeps its own positive framing (±10% limit + three institutional
    # groups); do NOT copy the JP/KR "no A-share price-limit board" wording.
    assert "三大法人" in tw_guidelines
    assert ("±10%" in tw_guidelines) or ("涨跌停" in tw_guidelines)
    # Only China A-share-specific concepts are excluded.
    assert "北向资金" in tw_guidelines
    assert "龙虎榜" in tw_guidelines


def test_yfinance_keeps_tw_suffix_codes_and_indices() -> None:
    fetcher = YfinanceFetcher()

    assert fetcher._convert_stock_code("2330.TW") == "2330.TW"
    assert fetcher._convert_stock_code("6505.TWO") == "6505.TWO"
    assert fetcher._convert_stock_code("006208.TW") == "006208.TW"

    captured = []

    def fake_fetch(_yf, yf_code, name, return_code):
        captured.append((yf_code, name, return_code))
        return {"code": return_code, "name": name, "current": 1.0}

    fetcher._fetch_yf_ticker_data = fake_fetch  # type: ignore[method-assign]

    tw_indices = fetcher.get_main_indices("tw") or []

    assert {item["code"] for item in tw_indices} == {"TWII", "TWOII"}
    assert ("^TWII", "台湾加权指数", "TWII") in captured
    assert ("^TWOII", "台湾柜买指数", "TWOII") in captured


def test_data_fetcher_manager_routes_tw_daily_only_to_yfinance() -> None:
    efinance = _FakeFetcher("EfinanceFetcher", should_fail=True)
    akshare = _FakeFetcher("AkshareFetcher", should_fail=True)
    yfinance = _FakeFetcher("YfinanceFetcher")
    manager = DataFetcherManager(fetchers=[efinance, akshare, yfinance])

    with patch("data_provider.base.record_provider_run_started"), patch("data_provider.base.record_provider_run"):
        tw_df, tw_source = manager.get_daily_data("2330.TW")
        two_df, two_source = manager.get_daily_data("6505.TWO")

    assert tw_source == "YfinanceFetcher"
    assert two_source == "YfinanceFetcher"
    assert not tw_df.empty and not two_df.empty
    assert efinance.calls == []
    assert akshare.calls == []
    assert yfinance.calls == ["2330.TW", "6505.TWO"]


def test_trading_calendar_registers_tw_exchange_and_timezone() -> None:
    assert MARKET_EXCHANGE["tw"] == "XTAI"
    assert MARKET_TIMEZONE["tw"] == "Asia/Taipei"


def test_tw_is_first_class_on_write_paths() -> None:
    """TW is a first-class market on the decision-signal / portfolio / intelligence
    write paths, matching jp/kr.

    Regression guard: the analysis pipeline auto-extracts a DecisionSignal after
    history save (pipeline._extract_decision_signal_after_history_save). If `tw`
    were absent from VALID_MARKETS, _normalize_market("tw") would raise ValueError
    on that main path and the signal would be silently dropped — making tw the
    only yfinance-supported market that can be analyzed but never produces a signal.
    """
    from src.services.decision_signal_service import DecisionSignalService
    from src.services.portfolio_service import VALID_MARKETS
    from src.services.intelligence_service import _ALLOWED_MARKETS

    assert get_market_for_stock("2330.TW") == "tw"  # data layer recognizes tw
    assert DecisionSignalService._normalize_market("tw") == "tw"
    assert "tw" in VALID_MARKETS
    assert "tw" in _ALLOWED_MARKETS


def test_alphanumeric_tw_etf_and_preferred_codes_end_to_end() -> None:
    from api.v1.endpoints.stocks import _validate_stock_code
    from src.agent.stock_scope import extract_stock_code_tokens
    from src.services.stock_code_utils import resolve_daily_stock_identity
    from src.services.stock_list_parser import ParseStatus, parse_analysis_target

    valid_cases = [
        ("00631L.TW", "00631L.TW", "TW"),
        ("00631l.tw", "00631L.TW", "TW"),
        ("00632R.TW", "00632R.TW", "TW"),
        ("00679B.TWO", "00679B.TWO", "TWO"),
        ("00679b.two", "00679B.TWO", "TWO"),
        ("2881A.TW", "2881A.TW", "TW"),
        ("2887Z1.TW", "2887Z1.TW", "TW"),
    ]
    fetcher = YfinanceFetcher()

    for raw, canonical, exchange in valid_cases:
        assert normalize_stock_code(raw) == canonical
        assert detect_market(raw) == "tw"
        assert get_market_for_stock(raw) == "tw"
        assert is_code_like(raw) is True
        assert normalize_code(raw) == canonical
        assert fetcher._convert_stock_code(raw) == canonical
        assert _validate_stock_code(raw) == raw

        identity = resolve_daily_stock_identity(raw)
        assert identity is not None
        assert identity.normalized_code == canonical
        assert identity.market == "tw"

        target = parse_analysis_target(raw)
        assert target.asset_type == ParseStatus.STOCK
        assert target.canonical_id == canonical
        assert target.exchange == exchange

    assert "00631L.TW" in extract_stock_code_tokens("帮我分析 00631L.TW 和 00679B.TWO")
    assert "00679B.TWO" in extract_stock_code_tokens("帮我分析 00631L.TW 和 00679B.TWO")

    efinance = _FakeFetcher("EfinanceFetcher", should_fail=True)
    yfinance = _FakeFetcher("YfinanceFetcher")
    manager = DataFetcherManager(fetchers=[efinance, yfinance])
    with patch("data_provider.base.record_provider_run_started"), patch("data_provider.base.record_provider_run"):
        etf_df, etf_source = manager.get_daily_data("00631L.TW")
    assert etf_source == "YfinanceFetcher"
    assert not etf_df.empty
    assert efinance.calls == []
    assert yfinance.calls == ["00631L.TW"]


def test_tw_main_indices_falls_back_to_tpex_openapi_when_yahoo_twoii_missing() -> None:
    import io
    import json

    fetcher = YfinanceFetcher()

    def fake_fetch(_yf, yf_code, name, return_code):
        if return_code == "TWII":
            return {"code": "TWII", "name": name, "current": 23000.0}
        return None

    fetcher._fetch_yf_ticker_data = fake_fetch  # type: ignore[method-assign]

    tpex_payload = json.dumps([
        {"Date": "20261124", "Open": "276.63", "High": "293.55", "Low": "276.63", "Close": "293.23", "Change": "22.33"},
        {"Date": "20261125", "Open": "290.72", "High": "292.22", "Low": "270.93", "Close": "275.97", "Change": "-17.26"},
    ]).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("data_provider.yfinance_fetcher.urlopen", return_value=_FakeResp(tpex_payload)):
        tw_indices = fetcher.get_main_indices("tw") or []

    by_code = {item["code"]: item for item in tw_indices}
    assert set(by_code) == {"TWII", "TWOII"}
    twoii = by_code["TWOII"]
    assert twoii["current"] == 275.97
    assert twoii["change"] == -17.26
    assert round(twoii["prev_close"], 2) == 293.23
    assert round(twoii["change_pct"], 2) == round(-17.26 / 293.23 * 100.0, 2)


def test_tw_main_indices_falls_back_to_twse_when_yahoo_twii_rate_limited() -> None:
    import io
    import json

    fetcher = YfinanceFetcher()

    def fake_fetch(_yf, yf_code, name, return_code):
        if return_code == "TWOII":
            return {"code": "TWOII", "name": name, "current": 302.13}
        raise RuntimeError("Too Many Requests. Rate limited.")

    fetcher._fetch_yf_ticker_data = fake_fetch  # type: ignore[method-assign]

    mi_5mins_payload = json.dumps({
        "stat": "OK",
        "fields": ["日期", "開盤指數", "最高指數", "最低指數", "收盤指數"],
        "data": [
            ["115/12/08", "38,663.35", "39,253.95", "38,243.98", "38,976.81"],
            ["115/12/09", "38,880.00", "39,100.00", "38,456.00", "38,633.00"],
        ],
    }).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("data_provider.yfinance_fetcher.urlopen", return_value=_FakeResp(mi_5mins_payload)):
        tw_indices = fetcher.get_main_indices("tw") or []

    by_code = {item["code"]: item for item in tw_indices}
    assert set(by_code) == {"TWII", "TWOII"}
    twii = by_code["TWII"]
    assert twii["current"] == 38633.00
    assert twii["open"] == 38880.00
    assert twii["high"] == 39100.00
    assert twii["low"] == 38456.00
    assert round(twii["prev_close"], 2) == 38976.81
    assert round(twii["change"], 2) == round(38633.00 - 38976.81, 2)


def test_tw_twse_index_fallback_uses_fmtqik_on_month_first_day() -> None:
    import io
    import json

    fetcher = YfinanceFetcher()

    mi_single_row = json.dumps({
        "stat": "OK",
        "fields": ["日期", "開盤指數", "最高指數", "最低指數", "收盤指數"],
        "data": [["116/01/02", "38,900.00", "39,120.00", "38,750.00", "39,050.00"]],
    }).encode("utf-8")
    fmtqik_payload = json.dumps([
        {"Date": "1160102", "TAIEX": "39,050.00", "Change": "+150.00"},
    ]).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=10):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "MI_5MINS_HIST" in url:
            return _FakeResp(mi_single_row)
        return _FakeResp(fmtqik_payload)

    with patch("data_provider.yfinance_fetcher.urlopen", side_effect=fake_urlopen):
        twii = fetcher._fetch_twse_index_fallback()

    assert twii is not None
    assert twii["current"] == 39050.00
    assert twii["change"] == 150.00
    assert twii["prev_close"] == 38900.00
    assert twii["open"] == 38900.00
    assert twii["high"] == 39120.00
    assert twii["low"] == 38750.00


def test_yfinance_fetcher_retries_transient_rate_limit_error() -> None:
    import types

    class YFRateLimitError(Exception):
        pass

    fetcher = YfinanceFetcher()
    calls = {"raw": 0, "idx": 0}
    sample_df = pd.DataFrame(
        {
            "Open": [2110.0, 2120.0],
            "High": [2135.0, 2140.0],
            "Low": [2100.0, 2110.0],
            "Close": [2130.0, 2120.0],
            "Volume": [20_000_000, 26_000_000],
        },
        index=pd.to_datetime(["2026-12-08", "2026-12-09"]),
    )

    class _FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            if "period" in kwargs:
                calls["idx"] += 1
                if calls["idx"] == 1:
                    raise YFRateLimitError("Too Many Requests. Rate limited.")
                return sample_df
            calls["raw"] += 1
            if calls["raw"] == 1:
                raise YFRateLimitError("Too Many Requests. Rate limited.")
            return sample_df

    fake_yf = types.SimpleNamespace(Ticker=_FakeTicker)
    with patch.dict("sys.modules", {"yfinance": fake_yf}), patch("time.sleep", return_value=None):
        df = fetcher._fetch_raw_data("2330.TW", "2026-12-01", "2026-12-09")
        idx_item = fetcher._fetch_yf_ticker_data(fake_yf, "^TWII", "台湾加权指数", "TWII")

    assert len(df) == 2
    assert calls["raw"] == 2
    assert idx_item is not None and idx_item["current"] == 2120.0
    assert calls["idx"] == 2


def test_get_stock_name_skips_a_share_fetchers_for_tw_stocks() -> None:
    class _NameFetcher(BaseFetcher):
        def __init__(self, name: str, result: str = ""):
            self.name = name
            self.priority = 0 if name != "YfinanceFetcher" else 4
            self.name_calls = []
            self._result = result

        def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
            raise NotImplementedError

        def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
            raise NotImplementedError

        def get_stock_name(self, stock_code: str):
            self.name_calls.append(stock_code)
            return self._result

    pytdx = _NameFetcher("PytdxFetcher", "should-not-be-called")
    baostock = _NameFetcher("BaostockFetcher", "should-not-be-called")
    yfinance = _NameFetcher("YfinanceFetcher", "YC Inox")
    manager = DataFetcherManager(fetchers=[pytdx, baostock, yfinance])

    resolved = manager.get_stock_name("2034.TW", allow_realtime=False)
    assert resolved == "YC Inox"
    assert pytdx.name_calls == []
    assert baostock.name_calls == []
    assert yfinance.name_calls == ["2034.TW"]


def test_yfinance_resolves_taiwan_chinese_names_from_twse_and_tpex_openapi() -> None:
    import io
    import json
    import data_provider.yfinance_fetcher as yf_mod

    twse_payload = json.dumps([
        {"Code": "2330", "Name": "台積電"},
        {"Code": "0050", "Name": "元大台灣50"},
        {"Code": "00631L", "Name": "元大台灣50正2"},
        {"Code": "2034", "Name": "允強"},
    ]).encode("utf-8")
    tpex_payload = json.dumps([
        {"SecuritiesCompanyCode": "6488", "CompanyName": "環球晶"},
        {"SecuritiesCompanyCode": "00679B", "CompanyName": "元大美債20年"},
    ]).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    calls = []

    def fake_urlopen(req, timeout=10):
        calls.append(req.full_url)
        if "twse.com.tw" in req.full_url:
            return _FakeResp(twse_payload)
        return _FakeResp(tpex_payload)

    fetcher = YfinanceFetcher()
    with (
        patch.dict(yf_mod._TW_NAME_CACHE, {}, clear=True),
        patch.dict(yf_mod._TW_NAME_CACHE_AT, {}, clear=True),
        patch.dict(yf_mod._TW_NAME_FAIL_AT, {}, clear=True),
        patch("data_provider.yfinance_fetcher.urlopen", side_effect=fake_urlopen),
    ):
        assert fetcher.get_stock_name("2330.TW") == "台積電"
        assert fetcher.get_stock_name("0050.TW") == "元大台灣50"
        assert fetcher.get_stock_name("00631L.TW") == "元大台灣50正2"
        assert fetcher.get_stock_name("2034.tw") == "允強"
        assert fetcher.get_stock_name("6488.TWO") == "環球晶"
        assert fetcher.get_stock_name("00679B.TWO") == "元大美債20年"
        # Whole-market table should be cached: only 1 TWSE call + 1 TPEx call total
        assert len(calls) == 2


def test_fetch_yf_ticker_data_expands_5d_and_fast_info_on_single_row_2d() -> None:
    import types

    fetcher = YfinanceFetcher()

    # Case 1: period='2d' returns only 1 row (2026-12-23), period='5d' supplies prior close (2026-12-22)
    df_1row = pd.DataFrame(
        {"Open": [38658.49], "High": [38658.49], "Low": [37263.14], "Close": [37271.13], "Volume": [0.0]},
        index=pd.to_datetime(["2026-12-23"]),
    )
    df_5d = pd.DataFrame(
        {
            "Open": [38600.0, 38658.49],
            "High": [38700.0, 38658.49],
            "Low": [38500.0, 37263.14],
            "Close": [38667.13, 37271.13],
            "Volume": [0.0, 0.0],
        },
        index=pd.to_datetime(["2026-12-22", "2026-12-23"]),
    )

    class _Ticker5d:
        def __init__(self, symbol: str):
            self.symbol = symbol
            self.fast_info = {}

        def history(self, period: str = "2d"):
            return df_1row if period == "2d" else df_5d

    res_5d = fetcher._fetch_yf_ticker_data(types.SimpleNamespace(Ticker=_Ticker5d), "^TWII", "台湾加权指数", "TWII")
    assert res_5d is not None
    assert round(res_5d["change"], 2) == -1396.00
    assert round(res_5d["change_pct"], 2) == round(-1396.00 / 38667.13 * 100.0, 2)
    assert res_5d["data_date"] == "2026-12-23"

    # Case 2: Both 2d and 5d return only 1 row -> falls back to fast_info.previous_close instead of fake 0.00%
    class _TickerFastInfo:
        def __init__(self, symbol: str):
            self.symbol = symbol
            self.fast_info = {"previous_close": 38667.13}

        def history(self, period: str = "2d"):
            return df_1row

    res_fi = fetcher._fetch_yf_ticker_data(types.SimpleNamespace(Ticker=_TickerFastInfo), "^TWII", "台湾加权指数", "TWII")
    assert res_fi is not None
    assert round(res_fi["prev_close"], 2) == 38667.13
    assert round(res_fi["change"], 2) == -1396.00
    assert res_fi["change_pct"] < -3.5


def test_tw_main_indices_adaptively_prefers_twse_post_market_but_keeps_intraday_yahoo() -> None:
    import io
    import json

    assert YfinanceFetcher._parse_tw_date_iso("115/12/23") == "2026-12-23"
    assert YfinanceFetcher._parse_tw_date_iso("1160102") == "2027-01-02"
    assert YfinanceFetcher._parse_tw_date_iso("2026-12-23") == "2026-12-23"

    mi_5mins_payload = json.dumps({
        "stat": "OK",
        "fields": ["日期", "開盤指數", "最高指數", "最低指數", "收盤指數"],
        "data": [
            ["115/12/22", "38,500.00", "38,700.00", "38,400.00", "38,667.13"],
            ["115/12/23", "38,658.49", "38,658.49", "37,263.14", "37,271.13"],
        ],
    }).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # Post-market (settled): Yahoo returned fake 0.00% or drifted change -> upgraded to official TWSE
    fetcher_post = YfinanceFetcher()

    def fake_yf_post(_yf, yf_code, name, return_code):
        if return_code == "TWII":
            return {
                "code": "TWII",
                "name": name,
                "current": 37271.13,
                "change": 0.0,
                "change_pct": 0.0,
                "open": 38658.49,
                "high": 38658.49,
                "low": 37263.14,
                "prev_close": 37271.13,
                "volume": 0.0,
                "amount": 0.0,
                "amplitude": 3.74,
                "data_date": "2026-12-23",
            }
        return {"code": "TWOII", "name": name, "current": 289.94}

    fetcher_post._fetch_yf_ticker_data = fake_yf_post  # type: ignore[method-assign]
    with (
        patch.object(YfinanceFetcher, "_is_tw_post_market_settled", return_value=True),
        patch("data_provider.yfinance_fetcher.urlopen", return_value=_FakeResp(mi_5mins_payload)),
    ):
        indices_post = fetcher_post.get_main_indices("tw") or []

    twii_post = next(i for i in indices_post if i["code"] == "TWII")
    assert twii_post["current"] == 37271.13
    assert round(twii_post["prev_close"], 2) == 38667.13
    assert round(twii_post["change"], 2) == -1396.00
    assert round(twii_post["change_pct"], 2) == round(-1396.00 / 38667.13 * 100.0, 2)

    # Intraday (not settled, Yahoo live quote on 2026-12-24 is newer than TWSE 2026-12-23): keeps live Yahoo
    fetcher_intra = YfinanceFetcher()

    def fake_yf_intra(_yf, yf_code, name, return_code):
        if return_code == "TWII":
            return {
                "code": "TWII",
                "name": name,
                "current": 37600.00,
                "change": 328.87,
                "change_pct": 0.88,
                "open": 37400.00,
                "high": 37650.00,
                "low": 37350.00,
                "prev_close": 37271.13,
                "volume": 0.0,
                "amount": 0.0,
                "amplitude": 0.80,
                "data_date": "2026-12-24",
            }
        return {"code": "TWOII", "name": name, "current": 292.00}

    fetcher_intra._fetch_yf_ticker_data = fake_yf_intra  # type: ignore[method-assign]
    with (
        patch.object(YfinanceFetcher, "_is_tw_post_market_settled", return_value=False),
        patch("data_provider.yfinance_fetcher.urlopen", side_effect=AssertionError("should not hit TWSE intraday")),
    ):
        indices_intra = fetcher_intra.get_main_indices("tw") or []

    twii_intra = next(i for i in indices_intra if i["code"] == "TWII")
    assert twii_intra["current"] == 37600.00
    assert twii_intra["data_date"] == "2026-12-24"


def test_tw_adr_premium_upgrades_stale_yahoo_from_local_stock_daily() -> None:
    import types
    from data_provider.tw_adr_premium import TwAdrPremiumFetcher

    stale_tsm_df = pd.DataFrame(
        {"Close": [358.04]},
        index=pd.to_datetime(["2026-12-21"]),
    )
    fx_df = pd.DataFrame(
        {"Close": [33.044]},
        index=pd.to_datetime(["2026-12-23"]),
    )

    class _FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            return fx_df if self.symbol == "TWD=X" else stale_tsm_df

    fake_yf = types.SimpleNamespace(Ticker=_FakeTicker)
    adr_fetcher = TwAdrPremiumFetcher(cache_ttl_seconds=60)

    with (
        patch.dict("sys.modules", {"yfinance": fake_yf}),
        patch.object(
            TwAdrPremiumFetcher,
            "_expected_latest_close_date",
            side_effect=lambda sym: None if sym == "TWD=X" else "2026-12-22",
        ),
        patch.object(
            adr_fetcher,
            "_read_local_db_close",
            return_value=(347.09, "2026-12-22"),
        ),
    ):
        snap = adr_fetcher.get_adr_premium("2330.TW", local_price=2065.0, local_date="2026-12-23")

    assert snap is not None
    assert snap["adr_date"] == "2026-12-22"
    assert snap["adr_price_usd"] == 347.09
    assert round(snap["premium_pct"], 2) == round(((347.09 * 33.044 / 5) - 2065.0) / 2065.0 * 100.0, 2)


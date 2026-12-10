"""
Live NSE Market Data Feed (Yahoo Finance Chart API via httpx + yfinance fallback + Kotak Neo).

Provides real-time / latest-session NSE equity prices, 5-minute intraday OHLCV
bars, and daily historical candles with thread-safe TTL caching and automatic
fallback to baseline prices when offline or during automated unit tests.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from typing import Any

import httpx
import pandas as pd
from loguru import logger

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

from data.zerodha_client import DEFAULT_MOCK_PRICES


_CACHE_LOCK = threading.Lock()
_QUOTE_CACHE: dict[str, tuple[float, float]] = {}  # symbol -> (timestamp, price)
_INTRADAY_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}  # cache_key -> (timestamp, df)
_DAILY_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}  # cache_key -> (timestamp, df)

QUOTE_TTL_SECONDS = 60.0
INTRADAY_TTL_SECONDS = 60.0
DAILY_TTL_SECONDS = 300.0
IST_TZ = timezone(timedelta(hours=5, minutes=30))


def _is_test_env() -> bool:
    """Detect whether running inside pytest to keep unit tests deterministic and fast."""
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


def _clean_symbol(symbol: str) -> str:
    """Normalize symbol by stripping exchange prefix and suffixes."""
    sym = symbol.split(":")[-1].strip().upper()
    if sym.endswith(".NS"):
        sym = sym[:-3]
    return sym


def _to_yf_ticker(symbol: str) -> str:
    """Convert clean NSE symbol to Yahoo Finance ticker."""
    clean = _clean_symbol(symbol)
    index_map = {
        "NIFTY 50": "^NSEI",
        "NIFTY": "^NSEI",
        "NIFTY BANK": "^NSEBANK",
        "NIFTY IT": "^CNXIT",
        "NIFTY AUTO": "^CNXAUTO",
        "NIFTY PHARMA": "^CNXPHARMA",
        "NIFTY FMCG": "^CNXFMCG",
        "NIFTY METAL": "^CNXMETAL",
        "NIFTY REALTY": "^CNXREALTY",
        "NIFTY ENERGY": "^CNXENERGY",
        "NIFTY INFRA": "^CNXINFRA",
        "INDIA VIX": "^INDIAVIX",
        "HEGRAPHITE": "HEG.NS",
    }
    return index_map.get(clean, f"{clean}.NS")


def _fetch_single_chart_httpx(
    client: httpx.Client,
    sym: str,
    range_str: str,
    interval_str: str,
) -> tuple[str, pd.DataFrame, float | None]:
    """Fetch OHLCV candles and meta price for one symbol via Yahoo v8 chart JSON API."""
    yf_tick = _to_yf_ticker(sym)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_tick}"
    try:
        resp = client.get(
            url,
            params={"range": range_str, "interval": interval_str},
        )
        if resp.status_code != 200:
            return sym, pd.DataFrame(), None

        payload = resp.json()
        results = payload.get("chart", {}).get("result") or []
        if not results:
            return sym, pd.DataFrame(), None

        item = results[0]
        meta = item.get("meta") or {}
        meta_price = meta.get("regularMarketPrice")
        timestamps = item.get("timestamp") or []
        quotes = (item.get("indicators") or {}).get("quote") or []
        if not timestamps or not quotes:
            return sym, pd.DataFrame(), float(meta_price) if meta_price else None

        q = quotes[0]
        opens = q.get("open") or []
        highs = q.get("high") or []
        lows = q.get("low") or []
        closes = q.get("close") or []
        volumes = q.get("volume") or []

        rows: list[dict[str, Any]] = []
        for idx, ts_val in enumerate(timestamps):
            o = opens[idx] if idx < len(opens) else None
            h = highs[idx] if idx < len(highs) else None
            l = lows[idx] if idx < len(lows) else None
            c = closes[idx] if idx < len(closes) else None
            v = volumes[idx] if idx < len(volumes) else 0
            if None in (o, h, l, c):
                continue
            dt_ist = datetime.fromtimestamp(int(ts_val), tz=timezone.utc).astimezone(IST_TZ).replace(tzinfo=None)
            rows.append({
                "timestamp": dt_ist,
                "open": round(float(o), 2),
                "high": round(float(h), 2),
                "low": round(float(l), 2),
                "close": round(float(c), 2),
                "volume": int(v) if v is not None else 0,
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("timestamp").reset_index(drop=True)
            live_p = round(float(df["close"].iloc[-1]), 2)
        elif meta_price is not None:
            live_p = round(float(meta_price), 2)
        else:
            live_p = None
        return sym, df, live_p
    except Exception as exc:
        logger.debug(f"httpx Yahoo chart fetch failed for {sym} ({yf_tick}): {exc}")
        return sym, pd.DataFrame(), None


def _fetch_batch_httpx(
    symbols: list[str],
    range_str: str,
    interval_str: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Concurrently fetch chart frames and LTPs for a list of symbols using httpx."""
    frames: dict[str, pd.DataFrame] = {}
    prices: dict[str, float] = {}
    if not symbols:
        return frames, prices

    try:
        with httpx.Client(
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            timeout=10.0,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=30),
        ) as client:
            max_workers = min(24, max(1, len(symbols)))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for sym, df, price in pool.map(
                    lambda s: _fetch_single_chart_httpx(client, s, range_str, interval_str),
                    symbols,
                ):
                    if not df.empty:
                        frames[sym] = df
                    if price is not None and price > 0:
                        prices[sym] = price
    except Exception as exc:
        logger.warning(f"httpx batch chart fetch error: {exc}")

    return frames, prices


def _extract_symbol_frame(raw: pd.DataFrame, yf_ticker: str, single_ticker: bool) -> pd.DataFrame:
    """Extract a single ticker's DataFrame from yfinance download output."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if yf_ticker in level0:
            return raw[yf_ticker].copy()
        level1 = raw.columns.get_level_values(1)
        if yf_ticker in level1:
            return raw.xs(yf_ticker, axis=1, level=1).copy()
        return pd.DataFrame()

    if single_ticker:
        return raw.copy()
    return pd.DataFrame()


def _normalize_ohlcv(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Standardize OHLCV DataFrame columns, timezone (IST naive), and drop NaNs."""
    if df is None or df.empty:
        return pd.DataFrame()

    sub = df.copy()
    if isinstance(sub.index, pd.DatetimeIndex):
        idx = sub.index
        if idx.tz is not None:
            idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
        sub = sub.reset_index()
        dt_col = sub.columns[0]
        sub = sub.rename(columns={dt_col: timestamp_col})

    rename_map: dict[str, str] = {}
    for col in sub.columns:
        low_c = str(col).strip().lower()
        if low_c in ("date", "datetime", "timestamp") and col != timestamp_col:
            rename_map[col] = timestamp_col
        elif low_c in ("open", "high", "low", "close", "volume"):
            rename_map[col] = low_c
    if rename_map:
        sub = sub.rename(columns=rename_map)

    required = [timestamp_col, "open", "high", "low", "close", "volume"]
    if not all(c in sub.columns for c in required):
        return pd.DataFrame()

    sub = sub[required].dropna(subset=["open", "high", "low", "close"]).copy()
    for col in ("open", "high", "low", "close"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce").round(2)
    sub["volume"] = pd.to_numeric(sub["volume"], errors="coerce").fillna(0).astype(int)
    sub = sub.dropna(subset=["open", "high", "low", "close"])
    sub = sub.sort_values(timestamp_col).reset_index(drop=True)
    return sub


def _try_kotak_ltp(clean_sym: str) -> float | None:
    """Attempt to read LTP from Kotak Neo if session is actively connected."""
    try:
        from data.kotak_client import get_kotak_client
        kotak = get_kotak_client()
        if not kotak.is_connected:
            return None
        resp = kotak.get_quote(clean_sym, exchange="NSE")
        if isinstance(resp, dict):
            data = resp.get("data", resp)
            if isinstance(data, list) and data:
                item = data[0]
                ltp = item.get("ltp") or item.get("last_price")
                if ltp is not None and float(ltp) > 0:
                    return round(float(ltp), 2)
            elif isinstance(data, dict):
                ltp = data.get("ltp") or data.get("last_price")
                if ltp is not None and float(ltp) > 0:
                    return round(float(ltp), 2)
    except Exception:
        pass
    return None


def get_live_prices(
    symbols: list[str],
    force_refresh: bool = False,
    allow_network: bool = True,
) -> dict[str, float]:
    """
    Fetch latest NSE prices for a list of symbols with TTL caching.

    Uses Kotak Neo (if connected and returning valid quotes) and Yahoo Finance
    chart API via httpx (with yfinance fallback), falling back to DEFAULT_MOCK_PRICES.
    """
    clean_syms = [_clean_symbol(s) for s in symbols]
    results: dict[str, float] = {}
    missing: list[str] = []
    now = time.time()

    with _CACHE_LOCK:
        for sym in clean_syms:
            cached = _QUOTE_CACHE.get(sym)
            if not force_refresh and cached and (now - cached[0]) <= QUOTE_TTL_SECONDS:
                results[sym] = cached[1]
            else:
                missing.append(sym)

    if missing and allow_network and not _is_test_env():
        still_missing: list[str] = []
        for sym in missing:
            kotak_price = _try_kotak_ltp(sym)
            if kotak_price is not None:
                results[sym] = kotak_price
                with _CACHE_LOCK:
                    _QUOTE_CACHE[sym] = (now, kotak_price)
            else:
                still_missing.append(sym)

        if still_missing:
            _, httpx_prices = _fetch_batch_httpx(still_missing, range_str="5d", interval_str="5m")
            for sym, price in httpx_prices.items():
                results[sym] = price
                with _CACHE_LOCK:
                    _QUOTE_CACHE[sym] = (now, price)

            unresolved = [s for s in still_missing if s not in results]
            if unresolved and YFINANCE_AVAILABLE:
                yf_map = {sym: _to_yf_ticker(sym) for sym in unresolved}
                tickers = list(dict.fromkeys(yf_map.values()))
                try:
                    raw = yf.download(
                        tickers,
                        period="2d",
                        interval="5m",
                        group_by="ticker",
                        progress=False,
                        threads=True,
                        auto_adjust=True,
                    )
                    single = len(tickers) == 1
                    for sym, yf_tick in yf_map.items():
                        sub = _extract_symbol_frame(raw, yf_tick, single)
                        norm = _normalize_ohlcv(sub)
                        if not norm.empty:
                            price = round(float(norm["close"].iloc[-1]), 2)
                            if price > 0:
                                results[sym] = price
                                with _CACHE_LOCK:
                                    _QUOTE_CACHE[sym] = (now, price)
                except Exception as exc:
                    logger.warning(f"Yahoo Finance fallback quote fetch failed: {exc}")

    for sym in clean_syms:
        if sym not in results:
            results[sym] = float(DEFAULT_MOCK_PRICES.get(sym, 1000.0))

    return results


def get_live_price(symbol: str, force_refresh: bool = False) -> float:
    """Convenience wrapper to fetch a single symbol's latest NSE price."""
    clean = _clean_symbol(symbol)
    return get_live_prices([clean], force_refresh=force_refresh).get(clean, 1000.0)


def get_live_intraday_bars(
    symbols: list[str],
    interval: str = "5m",
    period: str = "5d",
    force_refresh: bool = False,
    allow_network: bool = True,
    use_yfinance_fallback: bool = True,
) -> tuple[dict[str, pd.DataFrame], bool]:
    """
    Fetch real intraday OHLCV bars for multiple NSE symbols in one batch.

    Returns:
        Tuple of (dict mapping symbol -> normalized OHLCV DataFrame, is_live_data bool).
    """
    clean_syms = [_clean_symbol(s) for s in symbols]
    bars_map: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    now = time.time()

    with _CACHE_LOCK:
        for sym in clean_syms:
            key = f"{sym}:{interval}:{period}"
            cached = _INTRADAY_CACHE.get(key)
            if not force_refresh and cached and (now - cached[0]) <= INTRADAY_TTL_SECONDS:
                bars_map[sym] = cached[1].copy()
            else:
                missing.append(sym)

    is_live = bool(bars_map) and not missing

    if missing and allow_network and not _is_test_env():
        httpx_frames, _ = _fetch_batch_httpx(missing, range_str=period, interval_str=interval)
        for sym, norm in httpx_frames.items():
            if len(norm) >= 3:
                bars_map[sym] = norm
                is_live = True
                latest_price = round(float(norm["close"].iloc[-1]), 2)
                with _CACHE_LOCK:
                    _INTRADAY_CACHE[f"{sym}:{interval}:{period}"] = (now, norm.copy())
                    if latest_price > 0:
                        _QUOTE_CACHE[sym] = (now, latest_price)

        still_missing = [s for s in missing if s not in bars_map]
        if still_missing and YFINANCE_AVAILABLE and (use_yfinance_fallback or not bars_map):
            yf_map = {sym: _to_yf_ticker(sym) for sym in still_missing}
            tickers = list(dict.fromkeys(yf_map.values()))
            try:
                raw = yf.download(
                    tickers,
                    period=period,
                    interval=interval,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    auto_adjust=True,
                )
                single = len(tickers) == 1
                for sym, yf_tick in yf_map.items():
                    sub = _extract_symbol_frame(raw, yf_tick, single)
                    norm = _normalize_ohlcv(sub, timestamp_col="timestamp")
                    if not norm.empty and len(norm) >= 3:
                        bars_map[sym] = norm
                        is_live = True
                        latest_price = round(float(norm["close"].iloc[-1]), 2)
                        with _CACHE_LOCK:
                            _INTRADAY_CACHE[f"{sym}:{interval}:{period}"] = (now, norm.copy())
                            if latest_price > 0:
                                _QUOTE_CACHE[sym] = (now, latest_price)
            except Exception as exc:
                logger.warning(f"yfinance fallback intraday bars fetch failed: {exc}")

    return bars_map, is_live


def get_live_daily_candles(
    symbol: str,
    days: int = 90,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> tuple[pd.DataFrame, bool]:
    """
    Fetch real daily OHLCV candles for a symbol with EMA20 and EMA50.

    Returns:
        Tuple of (DataFrame with columns [Date, Open, High, Low, Close, Volume, EMA20, EMA50], is_live bool).
    """
    clean = _clean_symbol(symbol)
    key = f"{clean}:1d:{days}"
    now = time.time()

    with _CACHE_LOCK:
        cached = _DAILY_CACHE.get(key)
        if not force_refresh and cached and (now - cached[0]) <= DAILY_TTL_SECONDS:
            return cached[1].copy(), True

    if allow_network and not _is_test_env():
        range_str = "1y" if days <= 250 else "2y"
        frames, _ = _fetch_batch_httpx([clean], range_str=range_str, interval_str="1d")
        norm = frames.get(clean, pd.DataFrame())

        if norm.empty and YFINANCE_AVAILABLE:
            try:
                yf_tick = _to_yf_ticker(clean)
                hist = yf.Ticker(yf_tick).history(period=f"{max(days, 60)}d", interval="1d", auto_adjust=True)
                norm = _normalize_ohlcv(hist, timestamp_col="timestamp")
            except Exception as exc:
                logger.warning(f"yfinance daily history fetch failed for {clean}: {exc}")

        if not norm.empty:
            df_out = pd.DataFrame({
                "Date": norm["timestamp"].dt.strftime("%Y-%m-%d"),
                "Open": norm["open"],
                "High": norm["high"],
                "Low": norm["low"],
                "Close": norm["close"],
                "Volume": norm["volume"],
            })
            df_out["EMA20"] = df_out["Close"].ewm(span=20, adjust=False).mean()
            df_out["EMA50"] = df_out["Close"].ewm(span=50, adjust=False).mean()
            df_out = df_out.tail(days).reset_index(drop=True)
            with _CACHE_LOCK:
                _DAILY_CACHE[key] = (now, df_out.copy())
                latest_price = round(float(df_out["Close"].iloc[-1]), 2)
                if latest_price > 0:
                    _QUOTE_CACHE[clean] = (now, latest_price)
            return df_out, True

    return pd.DataFrame(), False


def get_live_daily_history_batch(
    symbols: list[str],
    period: str = "2y",
    force_refresh: bool = False,
    allow_network: bool = True,
) -> tuple[dict[str, pd.DataFrame], bool]:
    """
    Batch-download daily OHLCV history (lowercase [timestamp, open, high, low, close, volume])
    for equities and indices with TTL caching.
    """
    clean_syms = [_clean_symbol(s) for s in symbols]
    history_map: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    now = time.time()

    with _CACHE_LOCK:
        for sym in clean_syms:
            key = f"batch:{sym}:1d:{period}"
            cached = _DAILY_CACHE.get(key)
            if not force_refresh and cached and (now - cached[0]) <= DAILY_TTL_SECONDS:
                history_map[sym] = cached[1].copy()
            else:
                missing.append(sym)

    is_live = bool(history_map) and not missing

    if missing and allow_network and not _is_test_env():
        httpx_frames, _ = _fetch_batch_httpx(missing, range_str=period, interval_str="1d")
        for sym, norm in httpx_frames.items():
            if len(norm) >= 20:
                history_map[sym] = norm
                is_live = True
                latest_price = round(float(norm["close"].iloc[-1]), 2)
                with _CACHE_LOCK:
                    _DAILY_CACHE[f"batch:{sym}:1d:{period}"] = (now, norm.copy())
                    if latest_price > 0:
                        _QUOTE_CACHE[sym] = (now, latest_price)

        still_missing = [s for s in missing if s not in history_map]
        if still_missing and YFINANCE_AVAILABLE:
            yf_map = {sym: _to_yf_ticker(sym) for sym in still_missing}
            tickers = list(dict.fromkeys(yf_map.values()))
            try:
                raw = yf.download(
                    tickers,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    auto_adjust=True,
                )
                single = len(tickers) == 1
                for sym, yf_tick in yf_map.items():
                    sub = _extract_symbol_frame(raw, yf_tick, single)
                    norm = _normalize_ohlcv(sub, timestamp_col="timestamp")
                    if not norm.empty and len(norm) >= 20:
                        history_map[sym] = norm
                        is_live = True
                        latest_price = round(float(norm["close"].iloc[-1]), 2)
                        with _CACHE_LOCK:
                            _DAILY_CACHE[f"batch:{sym}:1d:{period}"] = (now, norm.copy())
                            if latest_price > 0:
                                _QUOTE_CACHE[sym] = (now, latest_price)
            except Exception as exc:
                logger.warning(f"yfinance fallback batch daily history fetch failed: {exc}")

    return history_map, is_live


def clear_live_feed_cache() -> None:
    """Clear all live quote and candle caches."""
    with _CACHE_LOCK:
        _QUOTE_CACHE.clear()
        _INTRADAY_CACHE.clear()
        _DAILY_CACHE.clear()

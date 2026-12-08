"""
Singleton Kite Connect wrapper with mock mode, rate limiting, and session management.

Provides a unified interface for interacting with Zerodha Kite Connect API.
When running in paper trading mode or without valid API credentials, the wrapper
seamlessly operates in mock mode, producing realistic market data and simulated
order executions.
"""
from __future__ import annotations

import collections
import random
import threading
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Any

from loguru import logger

from config.settings import get_settings

try:
    from kiteconnect import KiteConnect
    KITE_AVAILABLE = True
except ImportError:
    KiteConnect = None
    KITE_AVAILABLE = False


class RateLimiter:
    """
    Thread-safe sliding-window rate limiter.

    Zerodha Kite Connect enforces an overall rate limit of 10 requests per second.
    This limiter enforces that threshold client-side to prevent HTTP 429 errors.
    """

    def __init__(self, max_per_second: float = 10.0) -> None:
        self.max_per_second = max_per_second
        self._lock = threading.Lock()
        self._timestamps: collections.deque[float] = collections.deque()

    def acquire(self) -> None:
        """Wait if necessary to stay under the rate limit, then record the call."""
        with self._lock:
            now = time.monotonic()
            # Evict timestamps older than 1.0 second
            while self._timestamps and now - self._timestamps[0] >= 1.0:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.max_per_second:
                oldest = self._timestamps[0]
                sleep_duration = 1.0 - (now - oldest) + 0.005
                if sleep_duration > 0:
                    time.sleep(sleep_duration)
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 1.0:
                    self._timestamps.popleft()

            self._timestamps.append(time.monotonic())


# Default baseline prices for mock data generation (aligned with live NSE market prices)
DEFAULT_MOCK_PRICES: dict[str, float] = {
    "NIFTY 50": 25670.00,
    "NIFTY BANK": 63785.55,
    "NIFTY IT": 41600.00,
    "INDIA VIX": 14.30,
    "RELIANCE": 1349.10,
    "TCS": 2600.00,
    "INFY": 1176.70,
    "HDFCBANK": 868.05,
    "ICICIBANK": 1650.00,
    "BAJFINANCE": 1086.00,
    "HINDUNILVR": 2146.70,
    "ITC": 310.55,
    "KOTAKBANK": 519.70,
    "LT": 4132.40,
    "ASIANPAINT": 2546.10,
    "TITAN": 4715.00,
    "NESTLEIND": 1323.80,
    "BHARTIARTL": 2097.40,
    "WIPRO": 193.55,
    "SBIN": 1133.50,
    "MARUTI": 13600.00,
    "SUNPHARMA": 1970.00,
    "ULTRACEMCO": 12817.00,
    "DRREDDY": 1366.90,
    "AXISBANK": 1408.80,
    "TRENT": 3450.00,
    "BEL": 417.50,
    "HAL": 5460.00,
    "ETERNAL": 373.60,
    "NTPC": 325.00,
    "POWERGRID": 266.00,
    "M&M": 3428.20,
    "BAJAJ-AUTO": 10293.00,
    "INDIGO": 5470.00,
    "DIXON": 13187.00,
    "PERSISTENT": 6183.00,
    "POLYCAB": 7545.00,
    "SWIGGY": 193.02,
    "HYUNDAI": 1958.00,
    "WAAREEENER": 2350.00,
}


class KiteClientWrapper:
    """
    Singleton Zerodha Kite Connect client wrapper.

    Handles connection lifecycle, session authentication, rate limiting,
    and automatic failover to mock data when in paper trading mode or
    when credentials are not configured.
    """

    _instance: KiteClientWrapper | None = None
    _init_lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> KiteClientWrapper:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, force_mock: bool | None = None) -> None:
        # Avoid re-initialization on repeated calls to __init__
        if hasattr(self, "_initialized") and self._initialized:
            if force_mock is not None:
                self._mock_mode = force_mock
            return

        self._settings = get_settings()
        self._rate_limiter = RateLimiter(max_per_second=10.0)
        self._kite: Any = None
        self._access_token: str = self._settings.kite_access_token
        self._connected: bool = False
        self._mock_orders: dict[str, list[dict[str, Any]]] = {}
        self._mock_positions: list[dict[str, Any]] = []

        # Determine mock mode:
        # User override, or paper trading setting, or missing credentials / library
        if force_mock is not None:
            self._mock_mode = force_mock
        else:
            self._mock_mode = (
                self._settings.is_paper_mode
                or not self._settings.has_kite_credentials
                or not KITE_AVAILABLE
            )

        self._init_client()
        self._initialized = True

    @classmethod
    def get_instance(cls, force_mock: bool | None = None) -> KiteClientWrapper:
        """Get or initialize the singleton KiteClientWrapper instance."""
        return cls(force_mock=force_mock)

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for testing)."""
        with cls._init_lock:
            cls._instance = None

    @property
    def is_mock(self) -> bool:
        """Return True if running in mock/paper trading mode."""
        return self._mock_mode

    @property
    def is_connected(self) -> bool:
        """Return True if successfully connected to broker or mock active."""
        return self._connected

    @property
    def access_token(self) -> str:
        """Return current Kite access token."""
        return self._access_token

    def _init_client(self) -> None:
        """Initialize the underlying KiteConnect client or mock state."""
        if self._mock_mode:
            logger.info("KiteClientWrapper initialized in MOCK mode (paper trading)")
            self._connected = True
            return

        if not KITE_AVAILABLE:
            logger.warning(
                "kiteconnect package is not installed; falling back to MOCK mode"
            )
            self._mock_mode = True
            self._connected = True
            return

        try:
            self._kite = KiteConnect(api_key=self._settings.kite_api_key)
            if self._access_token:
                self._kite.set_access_token(self._access_token)
                self._connected = True
                logger.info("KiteConnect client initialized with existing access token")
            else:
                logger.info(
                    "KiteConnect initialized without access token; session generation required"
                )
        except Exception as e:
            logger.error(f"Failed to initialize KiteConnect client: {e}. Falling back to MOCK mode")
            self._mock_mode = True
            self._connected = True

    def connect(self) -> bool:
        """
        Verify connection by validating session or pinging profile.

        Returns:
            bool: True if connection is alive or mock mode is active.
        """
        if self._mock_mode:
            self._connected = True
            logger.info("KiteClientWrapper: Mock connection verified successfully")
            return True

        if not self._kite:
            logger.error("KiteConnect client is not initialized")
            return False

        if not self._access_token:
            logger.warning("KiteConnect requires access token to establish connection")
            return False

        try:
            self._rate_limiter.acquire()
            profile = self._kite.profile()
            self._connected = True
            logger.info(f"Connected to Zerodha Kite Connect for user: {profile.get('user_name', 'Unknown')}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Kite Connect: {e}")
            self._connected = False
            return False

    def get_login_url(self) -> str:
        """Return the Kite Connect OAuth login URL."""
        if self._mock_mode or not self._kite:
            return "https://kite.zerodha.com/connect/login?v=3&api_key=MOCK_API_KEY"
        return self._kite.login_url()

    def generate_session(self, request_token: str, api_secret: str | None = None) -> dict[str, Any]:
        """
        Generate access token from request token after user logs in via OAuth.

        Args:
            request_token: Request token received in redirect URL.
            api_secret: API secret (defaults to settings.kite_api_secret).

        Returns:
            dict containing user session data and access_token.
        """
        secret = api_secret or self._settings.kite_api_secret

        if self._mock_mode or not self._kite:
            mock_token = f"mock_token_{uuid.uuid4().hex[:16]}"
            self._access_token = mock_token
            self._connected = True
            logger.info(f"Generated mock session with token: {mock_token}")
            return {
                "access_token": mock_token,
                "user_name": "Paper Trader",
                "user_id": "MOCK01",
                "public_token": "mock_pub_token",
            }

        try:
            self._rate_limiter.acquire()
            data = self._kite.generate_session(request_token, api_secret=secret)
            self._access_token = data.get("access_token", "")
            self._kite.set_access_token(self._access_token)
            self._connected = True
            logger.info("Successfully generated Kite Connect session")
            return data
        except Exception as e:
            logger.error(f"Error generating Kite session: {e}")
            raise

    def set_access_token(self, token: str) -> None:
        """Set the access token explicitly."""
        self._access_token = token
        if self._kite and not self._mock_mode:
            self._kite.set_access_token(token)
            self._connected = True
        logger.info("Access token updated")

    # ─────────────────────────────────────────────────────────────
    # Market Data Methods
    # ─────────────────────────────────────────────────────────────

    def _format_symbol(self, symbol: str, default_exchange: str = "NSE") -> str:
        """Ensure symbol has exchange prefix (e.g. 'NSE:RELIANCE')."""
        symbol = symbol.strip()
        if ":" in symbol:
            return symbol
        return f"{default_exchange}:{symbol}"

    def get_quote(self, symbols: list[str] | str) -> dict[str, Any]:
        """
        Retrieve full quotes including OHLC, depth, volume, and last price.

        Args:
            symbols: Single symbol or list of symbols (e.g. ['NSE:RELIANCE', 'INFY'])

        Returns:
            dict mapping 'EXCHANGE:SYMBOL' to quote details.
        """
        if isinstance(symbols, str):
            symbols = [symbols]

        formatted_symbols = [self._format_symbol(s) for s in symbols]

        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                return self._kite.quote(formatted_symbols)
            except Exception as e:
                logger.warning(f"Kite quote error: {e}. Falling back to mock quote data")

        return self._generate_mock_quote(formatted_symbols)

    def get_ltp(self, symbols: list[str] | str) -> dict[str, Any]:
        """
        Retrieve Last Traded Price (LTP) for given symbols.

        Args:
            symbols: Single symbol or list of symbols.

        Returns:
            dict mapping 'EXCHANGE:SYMBOL' to {'instrument_token': int, 'last_price': float}.
        """
        if isinstance(symbols, str):
            symbols = [symbols]

        formatted_symbols = [self._format_symbol(s) for s in symbols]

        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                return self._kite.ltp(formatted_symbols)
            except Exception as e:
                logger.warning(f"Kite LTP error: {e}. Falling back to mock LTP data")

        # Mock LTP
        result: dict[str, Any] = {}
        for sym in formatted_symbols:
            clean = sym.split(":")[-1]
            base_price = DEFAULT_MOCK_PRICES.get(clean, 1000.0)
            # Add minor deterministic/random jitter (+/- 0.2%)
            jitter = base_price * (random.uniform(-0.002, 0.002))
            price = round(base_price + jitter, 2)
            token = abs(hash(sym)) % 10_000_000
            result[sym] = {
                "instrument_token": token,
                "last_price": price,
            }
        return result

    def get_instruments(self, exchange: str | None = None) -> list[dict[str, Any]]:
        """
        Retrieve complete master list of tradable instruments.

        Args:
            exchange: Optional filter (e.g. 'NSE', 'NFO', 'BSE').

        Returns:
            list of instrument dicts.
        """
        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                instruments = self._kite.instruments(exchange)
                return instruments
            except Exception as e:
                logger.warning(f"Kite instruments error: {e}. Generating mock instruments")

        return self._generate_mock_instruments(exchange)

    def get_historical_data(
        self,
        instrument_token: int | str,
        from_date: str | date | datetime,
        to_date: str | date | datetime,
        interval: str = "day",
        continuous: bool = False,
        oi: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Fetch historical candle data.

        Args:
            instrument_token: Token or symbol identifier.
            from_date: Start date/datetime.
            to_date: End date/datetime.
            interval: Candle interval ('minute', 'day', '15minute', '60minute', etc.).
            continuous: True for continuous futures.
            oi: True to include open interest.

        Returns:
            list of candle dicts: [{'date': ..., 'open': ..., 'high': ..., 'low': ..., 'close': ..., 'volume': ...}]
        """
        if not self._mock_mode and self._kite and self._connected and isinstance(instrument_token, int):
            try:
                self._rate_limiter.acquire()
                return self._kite.historical_data(
                    instrument_token=instrument_token,
                    from_date=from_date,
                    to_date=to_date,
                    interval=interval,
                    continuous=continuous,
                    oi=oi,
                )
            except Exception as e:
                logger.warning(f"Kite historical_data error: {e}. Generating mock candle data")

        return self._generate_mock_historical(
            token_or_symbol=str(instrument_token),
            from_date=from_date,
            to_date=to_date,
            interval=interval,
        )

    # ─────────────────────────────────────────────────────────────
    # Portfolio & Order Management
    # ─────────────────────────────────────────────────────────────

    def get_positions(self) -> dict[str, Any]:
        """
        Retrieve current open day and net positions.

        Returns:
            dict with 'net' and 'day' lists of position dicts.
        """
        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                return self._kite.positions()
            except Exception as e:
                logger.warning(f"Kite positions error: {e}. Returning mock positions")

        return {
            "net": list(self._mock_positions),
            "day": list(self._mock_positions),
        }

    def get_holdings(self) -> list[dict[str, Any]]:
        """
        Retrieve user's long-term equity delivery holdings.

        Returns:
            list of holding dictionaries.
        """
        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                return self._kite.holdings()
            except Exception as e:
                logger.warning(f"Kite holdings error: {e}. Returning mock holdings")

        return [
            {
                "tradingsymbol": "RELIANCE",
                "exchange": "NSE",
                "isin": "INE002A01018",
                "quantity": 25,
                "average_price": 2880.0,
                "last_price": 2985.50,
                "pnl": (2985.50 - 2880.0) * 25,
                "close_price": 2970.0,
                "product": "CNC",
            },
            {
                "tradingsymbol": "INFY",
                "exchange": "NSE",
                "isin": "INE009A01021",
                "quantity": 50,
                "average_price": 1780.0,
                "last_price": 1855.25,
                "pnl": (1855.25 - 1780.0) * 50,
                "close_price": 1840.0,
                "product": "CNC",
            },
            {
                "tradingsymbol": "TCS",
                "exchange": "NSE",
                "isin": "INE467B01029",
                "quantity": 15,
                "average_price": 4050.0,
                "last_price": 4130.00,
                "pnl": (4130.00 - 4050.0) * 15,
                "close_price": 4110.0,
                "product": "CNC",
            },
        ]

    def get_margins(self) -> dict[str, Any]:
        """
        Retrieve available cash and margin limits for equity and commodity.

        Returns:
            dict containing equity and commodity margin breakdown.
        """
        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                return self._kite.margins()
            except Exception as e:
                logger.warning(f"Kite margins error: {e}. Returning mock margins")

        total_cap = self._settings.trading_capital
        eq_ceiling = self._settings.equity_capital_ceiling
        utilised = 75_000.0
        available_cash = total_cap - utilised

        return {
            "equity": {
                "enabled": True,
                "net": total_cap,
                "available": {
                    "adhoc_margin": 0.0,
                    "cash": available_cash,
                    "collateral": 0.0,
                    "intraday_payin": 0.0,
                    "live_balance": available_cash,
                    "opening_balance": total_cap,
                },
                "utilised": {
                    "debits": utilised,
                    "exposure": 25_000.0,
                    "m2m_realised": 0.0,
                    "m2m_unrealised": 2_150.0,
                    "option_premium": 0.0,
                    "span": 50_000.0,
                    "holding_sales": 0.0,
                    "turnover": 0.0,
                },
            },
            "commodity": {
                "enabled": False,
                "net": 0.0,
                "available": {"cash": 0.0},
                "utilised": {},
            },
        }

    def place_order(self, **params: Any) -> dict[str, Any]:
        """
        Place an order through Kite Connect or record it in mock state.

        Supported params:
            variety: 'regular', 'amo', etc.
            exchange: 'NSE', 'NFO', etc.
            tradingsymbol: Symbol name.
            transaction_type: 'BUY' or 'SELL'.
            quantity: Integer quantity.
            product: 'CNC', 'MIS', 'NRML'.
            order_type: 'MARKET', 'LIMIT', 'SL', 'SL-M'.
            price: Limit price.
            trigger_price: Stop-loss trigger price.

        Returns:
            dict: {'order_id': str}
        """
        logger.info(
            f"KiteClientWrapper.place_order called: "
            f"{params.get('transaction_type')} {params.get('quantity')} "
            f"{params.get('tradingsymbol')} @ {params.get('price')} (Mode: {'MOCK' if self._mock_mode else 'LIVE'})"
        )

        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                order_id = self._kite.place_order(**params)
                logger.info(f"Live order placed successfully: Order ID {order_id}")
                return {"order_id": str(order_id)}
            except Exception as e:
                logger.error(f"Live order placement failed: {e}")
                raise

        # Mock order execution
        mock_order_id = f"mock_{uuid.uuid4().hex[:10]}"
        fill_price = params.get("price") or DEFAULT_MOCK_PRICES.get(
            params.get("tradingsymbol", ""), 1000.0
        )
        if fill_price <= 0:
            fill_price = DEFAULT_MOCK_PRICES.get(params.get("tradingsymbol", ""), 1000.0)

        order_record = {
            "order_id": mock_order_id,
            "status": "COMPLETE",
            "tradingsymbol": params.get("tradingsymbol", ""),
            "exchange": params.get("exchange", "NSE"),
            "transaction_type": params.get("transaction_type", "BUY"),
            "quantity": params.get("quantity", 1),
            "filled_quantity": params.get("quantity", 1),
            "pending_quantity": 0,
            "price": params.get("price", 0.0),
            "average_price": fill_price,
            "order_type": params.get("order_type", "LIMIT"),
            "product": params.get("product", "CNC"),
            "order_timestamp": datetime.now().isoformat(),
            "status_message": "Mock paper order executed successfully",
        }

        self._mock_orders[mock_order_id] = [order_record]

        # Update mock position tracking
        qty = params.get("quantity", 1)
        direction = params.get("transaction_type", "BUY")
        signed_qty = qty if direction == "BUY" else -qty

        self._mock_positions.append({
            "tradingsymbol": params.get("tradingsymbol", ""),
            "exchange": params.get("exchange", "NSE"),
            "product": params.get("product", "CNC"),
            "quantity": signed_qty,
            "buy_quantity": qty if direction == "BUY" else 0,
            "sell_quantity": qty if direction == "SELL" else 0,
            "buy_price": fill_price if direction == "BUY" else 0.0,
            "sell_price": fill_price if direction == "SELL" else 0.0,
            "m2m": 0.0,
            "pnl": 0.0,
            "last_price": fill_price,
        })

        logger.info(f"Recorded mock order {mock_order_id} at price {fill_price}")
        return {"order_id": mock_order_id}

    def get_order_history(self, order_id: str) -> list[dict[str, Any]]:
        """
        Fetch status and modification history for a given order ID.

        Args:
            order_id: Broker order identifier.

        Returns:
            list of order transition records.
        """
        if not self._mock_mode and self._kite and self._connected:
            try:
                self._rate_limiter.acquire()
                return self._kite.order_history(order_id)
            except Exception as e:
                logger.warning(f"Kite order_history error: {e}. Checking mock orders")

        if order_id in self._mock_orders:
            return self._mock_orders[order_id]

        # Return default synthetic completed order status if unknown mock id
        return [
            {
                "order_id": order_id,
                "status": "COMPLETE",
                "tradingsymbol": "MOCK",
                "exchange": "NSE",
                "quantity": 1,
                "filled_quantity": 1,
                "average_price": 1000.0,
                "order_timestamp": datetime.now().isoformat(),
                "status_message": "Order completed",
            }
        ]

    # ─────────────────────────────────────────────────────────────
    # Mock Data Generators
    # ─────────────────────────────────────────────────────────────

    def _generate_mock_quote(self, symbols: list[str]) -> dict[str, Any]:
        """Generate realistic quote dict matching Zerodha's exact response structure."""
        quotes: dict[str, Any] = {}
        now = datetime.now()

        for sym in symbols:
            clean = sym.split(":")[-1]
            base = DEFAULT_MOCK_PRICES.get(clean, 1000.0)
            jitter_pct = random.uniform(-0.015, 0.015)
            last_price = round(base * (1 + jitter_pct), 2)
            prev_close = base
            change = round(last_price - prev_close, 2)
            pct_change = round((change / prev_close) * 100, 2)

            high = round(max(last_price, prev_close) * (1 + abs(random.uniform(0.001, 0.012))), 2)
            low = round(min(last_price, prev_close) * (1 - abs(random.uniform(0.001, 0.012))), 2)
            open_price = round(prev_close * (1 + random.uniform(-0.005, 0.005)), 2)
            token = abs(hash(sym)) % 10_000_000

            # Simulated market depth
            depth_buy = [
                {"quantity": 100 * (i + 1), "price": round(last_price - (i * 0.25), 2), "orders": i + 2}
                for i in range(5)
            ]
            depth_sell = [
                {"quantity": 100 * (i + 1), "price": round(last_price + ((i + 1) * 0.25), 2), "orders": i + 2}
                for i in range(5)
            ]

            quotes[sym] = {
                "instrument_token": token,
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "last_price": last_price,
                "net_change": change,
                "ohlc": {
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": prev_close,
                },
                "change": pct_change,
                "volume": random.randint(250_000, 5_000_000),
                "buy_quantity": random.randint(50_000, 500_000),
                "sell_quantity": random.randint(50_000, 500_000),
                "depth": {
                    "buy": depth_buy,
                    "sell": depth_sell,
                },
            }

        return quotes

    def _generate_mock_instruments(self, exchange: str | None = None) -> list[dict[str, Any]]:
        """Generate master list of mock instruments for equities and NIFTY options."""
        instruments: list[dict[str, Any]] = []

        # Equities
        if exchange in (None, "NSE"):
            for sym, base in DEFAULT_MOCK_PRICES.items():
                if "NIFTY" in sym or "VIX" in sym:
                    continue
                instruments.append({
                    "instrument_token": abs(hash(f"NSE:{sym}")) % 10_000_000,
                    "exchange_token": str(random.randint(1000, 9999)),
                    "tradingsymbol": sym,
                    "name": sym,
                    "last_price": base,
                    "expiry": "",
                    "strike": 0.0,
                    "tick_size": 0.05,
                    "lot_size": 1,
                    "instrument_type": "EQ",
                    "segment": "NSE",
                    "exchange": "NSE",
                })

        # NIFTY Index
        if exchange in (None, "NSE"):
            instruments.append({
                "instrument_token": 256265,
                "exchange_token": "256265",
                "tradingsymbol": "NIFTY 50",
                "name": "NIFTY 50",
                "last_price": 24150.0,
                "expiry": "",
                "strike": 0.0,
                "tick_size": 0.05,
                "lot_size": 75,
                "instrument_type": "INDEX",
                "segment": "INDICES",
                "exchange": "NSE",
            })

        # NFO Options contracts around current spot
        if exchange in (None, "NFO"):
            spot = DEFAULT_MOCK_PRICES["NIFTY 50"]
            atm_strike = int(round(spot / 50.0) * 50)
            today = date.today()
            # Calculate next Thursday
            days_ahead = 3 - today.weekday()
            if days_ahead <= 0:
                days_ahead += 7
            expiry_date = today + timedelta(days=days_ahead)
            expiry_str = expiry_date.strftime("%Y-%m-%d")

            for strike in range(atm_strike - 1500, atm_strike + 1550, 50):
                for opt_type in ("CE", "PE"):
                    tsym = f"NIFTY{expiry_date.strftime('%y%b').upper()}{strike}{opt_type}"
                    instruments.append({
                        "instrument_token": abs(hash(tsym)) % 10_000_000,
                        "exchange_token": str(random.randint(10000, 99999)),
                        "tradingsymbol": tsym,
                        "name": "NIFTY",
                        "last_price": 100.0,
                        "expiry": expiry_str,
                        "strike": float(strike),
                        "tick_size": 0.05,
                        "lot_size": 75,
                        "instrument_type": opt_type,
                        "segment": "NFO-OPT",
                        "exchange": "NFO",
                    })

        return instruments

    def _generate_mock_historical(
        self,
        token_or_symbol: str,
        from_date: str | date | datetime,
        to_date: str | date | datetime,
        interval: str = "day",
    ) -> list[dict[str, Any]]:
        """Generate realistic synthetic OHLCV candle series using random walk with drift."""
        # Normalize datetime
        if isinstance(from_date, str):
            dt_from = datetime.fromisoformat(from_date[:10])
        elif isinstance(from_date, date) and not isinstance(from_date, datetime):
            dt_from = datetime.combine(from_date, datetime.min.time())
        else:
            dt_from = from_date

        if isinstance(to_date, str):
            dt_to = datetime.fromisoformat(to_date[:10])
        elif isinstance(to_date, date) and not isinstance(to_date, datetime):
            dt_to = datetime.combine(to_date, datetime.max.time())
        else:
            dt_to = to_date

        # Extract base price
        clean_symbol = token_or_symbol.split(":")[-1]
        base_price = DEFAULT_MOCK_PRICES.get(clean_symbol, 1500.0)

        # Generate timestamps
        timestamps: list[datetime] = []
        if interval in ("day", "1day", "D"):
            cur = dt_from
            while cur <= dt_to:
                # Skip Saturday and Sunday
                if cur.weekday() < 5:
                    timestamps.append(cur)
                cur += timedelta(days=1)
        else:
            # Intraday 15-minute or similar
            step_minutes = 15 if "15" in interval else (60 if "60" in interval else 5)
            cur = dt_from
            while cur <= dt_to:
                if cur.weekday() < 5:
                    day_start = cur.replace(hour=9, minute=15, second=0, microsecond=0)
                    day_end = cur.replace(hour=15, minute=30, second=0, microsecond=0)
                    t = day_start
                    while t < day_end:
                        timestamps.append(t)
                        t += timedelta(minutes=step_minutes)
                cur += timedelta(days=1)

        if not timestamps:
            timestamps = [datetime.now() - timedelta(days=i) for i in reversed(range(10))]

        # Random walk with slight upward drift and realistic volatility
        # Annualized volatility ~20%, daily vol ~ 20% / sqrt(252) ~ 1.26%
        daily_vol = 0.012
        daily_drift = 0.0003  # ~7.5% annual drift
        step_vol = daily_vol if "day" in interval else daily_vol / 5.0

        current_price = base_price * 0.92  # start slightly lower so it reaches base near current date
        candles: list[dict[str, Any]] = []

        random_gen = random.Random(abs(hash(clean_symbol)) % 100000)

        for ts in timestamps:
            shock = random_gen.gauss(daily_drift, step_vol)
            open_p = current_price
            close_p = open_p * (1.0 + shock)

            high_wiggle = abs(random_gen.gauss(0, step_vol * 0.7))
            low_wiggle = abs(random_gen.gauss(0, step_vol * 0.7))
            high_p = max(open_p, close_p) * (1.0 + high_wiggle)
            low_p = min(open_p, close_p) * (1.0 - low_wiggle)

            volume = int(random_gen.lognormvariate(13.0, 0.4))

            candles.append({
                "date": ts.strftime("%Y-%m-%d %H:%M:%S") if "minute" in interval else ts.strftime("%Y-%m-%d"),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": volume,
            })
            current_price = close_p

        return candles


def get_kite_client(force_mock: bool | None = None) -> KiteClientWrapper:
    """Helper function to obtain the KiteClientWrapper singleton."""
    return KiteClientWrapper.get_instance(force_mock=force_mock)

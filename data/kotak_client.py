"""
Kotak Neo Trade API Client Wrapper.

Provides an interface to Kotak Securities Neo API (kotakneoapi),
supporting TOTP 2FA authentication, positions, holdings, margins,
real-time quotes, and order placement.
"""
from __future__ import annotations

import time
from typing import Any
from loguru import logger

try:
    from neo_api_client import NeoAPI
    KOTAK_API_AVAILABLE = True
except ImportError:
    KOTAK_API_AVAILABLE = False
    logger.warning("kotakneoapi is not installed. KotakNeoClientWrapper running in fallback mode.")


class KotakNeoClientWrapper:
    """
    Wrapper for Kotak Neo Trade API.

    Handles two-step 2FA login (totp_login -> totp_validate),
    position retrieval, funds tracking, and order placement.
    """

    _instance: KotakNeoClientWrapper | None = None

    def __init__(self) -> None:
        self._client: Any = None
        self._is_connected: bool = False
        self._consumer_key: str = ""
        self._ucc: str = ""
        self._mobile_number: str = ""
        self._last_login_time: float | None = None
        self._cached_positions: list[dict[str, Any]] = []
        self._cached_limits: dict[str, Any] = {}

    @classmethod
    def get_instance(cls) -> KotakNeoClientWrapper:
        """Return the singleton instance."""
        if cls._instance is None:
            cls._instance = KotakNeoClientWrapper()
        return cls._instance

    @property
    def is_connected(self) -> bool:
        """Check if Kotak Neo session is active."""
        return self._is_connected and self._client is not None

    @property
    def ucc(self) -> str:
        """Return the connected UCC."""
        return self._ucc

    def login(
        self,
        consumer_key: str,
        mobile_number: str,
        ucc: str,
        mpin: str,
        totp: str,
    ) -> tuple[bool, str]:
        """
        Execute 2-step TOTP + MPIN login on Kotak Neo.

        Args:
            consumer_key: API token from Kotak Neo Trade API portal.
            mobile_number: Registered mobile with country code (e.g. '+919876543210' or '9876543210').
            ucc: Kotak Unique Client Code (e.g. 'AB1234').
            mpin: 6-digit MPIN.
            totp: 6-digit TOTP code from Authenticator app.

        Returns:
            tuple[bool, str]: (Success, Message).
        """
        if not KOTAK_API_AVAILABLE:
            return False, "kotakneoapi package is not installed."

        clean_mobile = mobile_number.strip()
        if not clean_mobile.startswith("+"):
            clean_mobile = f"+91{clean_mobile}" if len(clean_mobile) == 10 else clean_mobile

        clean_ucc = ucc.strip().upper()
        clean_mpin = str(mpin).strip()
        clean_totp = str(totp).strip()
        clean_key = consumer_key.strip()

        if not clean_key:
            return False, "Consumer Key cannot be empty."
        if not clean_ucc:
            return False, "UCC cannot be empty."
        if not clean_mpin or len(clean_mpin) != 6:
            return False, "MPIN must be 6 digits."
        if not clean_totp or len(clean_totp) != 6:
            return False, "TOTP must be 6 digits."

        try:
            logger.info(f"Initializing Kotak NeoAPI for UCC: {clean_ucc}")
            client = NeoAPI(
                consumer_key=clean_key,
                environment="prod",
            )

            # Step 1: TOTP Login
            logger.info("Executing Kotak Neo Step 1: totp_login...")
            step1_resp = client.totp_login(
                mobile_number=clean_mobile,
                ucc=clean_ucc,
                totp=clean_totp,
            )
            logger.debug(f"Kotak Neo Step 1 response: {step1_resp}")

            # Step 2: MPIN Validate
            logger.info("Executing Kotak Neo Step 2: totp_validate...")
            step2_resp = client.totp_validate(
                mpin=clean_mpin,
            )
            logger.debug(f"Kotak Neo Step 2 response: {step2_resp}")

            self._client = client
            self._is_connected = True
            self._consumer_key = clean_key
            self._ucc = clean_ucc
            self._mobile_number = clean_mobile
            self._last_login_time = time.time()

            logger.info(f"Successfully authenticated Kotak Neo for {clean_ucc}!")
            return True, f"Successfully connected to Kotak Neo for UCC: {clean_ucc}"

        except Exception as exc:
            error_msg = f"Kotak Neo login failed: {exc}"
            logger.error(error_msg)
            self._is_connected = False
            self._client = None
            return False, error_msg

    def get_limits(self) -> dict[str, Any]:
        """Fetch available funds and margin limits from Kotak Neo."""
        if not self.is_connected:
            return {"available_cash": 0.0, "collateral": 0.0, "total": 0.0}

        try:
            resp = self._client.limits()
            data = resp.get("data", resp) if isinstance(resp, dict) else resp
            cash = 0.0
            collateral = 0.0

            target = data[0] if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict) else (data if isinstance(data, dict) else {})

            # Parse cash / available margin using possible Kotak Neo field keys
            for key in ["Net", "availableMargin", "AvailableMargin", "availableCash", "cash", "cashBalance", "net"]:
                if key in target and target[key] is not None:
                    try:
                        cash = float(str(target[key]).replace(",", ""))
                        break
                    except (ValueError, TypeError):
                        pass

            # Parse collateral
            for key in ["collateralValue", "Collateral", "collateral", "collateralMargin"]:
                if key in target and target[key] is not None:
                    try:
                        collateral = float(str(target[key]).replace(",", ""))
                        break
                    except (ValueError, TypeError):
                        pass

            self._cached_limits = {
                "available_cash": cash,
                "collateral": collateral,
                "total": cash + collateral,
                "raw": data,
            }
            return self._cached_limits
        except Exception as exc:
            logger.warning(f"Error fetching Kotak Neo limits: {exc}")
            return self._cached_limits or {"available_cash": 0.0, "collateral": 0.0, "total": 0.0}

    def get_positions(self) -> list[dict[str, Any]]:
        """Fetch open positions from Kotak Neo."""
        if not self.is_connected:
            return []

        try:
            resp = self._client.positions()
            raw_positions = resp.get("data", resp) if isinstance(resp, dict) else resp
            if isinstance(raw_positions, list):
                self._cached_positions = raw_positions
                return raw_positions
            return []
        except Exception as exc:
            logger.warning(f"Error fetching Kotak Neo positions: {exc}")
            return self._cached_positions

    def get_holdings(self) -> list[dict[str, Any]]:
        """Fetch portfolio holdings from Kotak Neo."""
        if not self.is_connected:
            return []

        try:
            resp = self._client.holdings()
            raw_holdings = resp.get("data", resp) if isinstance(resp, dict) else resp
            if isinstance(raw_holdings, list):
                return raw_holdings
            return []
        except Exception as exc:
            logger.warning(f"Error fetching Kotak Neo holdings: {exc}")
            return []

    def get_quote(self, symbol: str, exchange: str = "NSE") -> dict[str, Any]:
        """Fetch real-time quote for an instrument."""
        if not self.is_connected:
            return {}

        try:
            instrument_tokens = [{"instrument_token": symbol, "exchange_segment": exchange}]
            resp = self._client.quotes(instrument_tokens=instrument_tokens)
            return resp if isinstance(resp, dict) else {}
        except Exception as exc:
            logger.warning(f"Error fetching Kotak Neo quote for {symbol}: {exc}")
            return {}

    def logout(self) -> bool:
        """Log out from Kotak Neo."""
        if self._client:
            try:
                self._client.logout()
            except Exception:
                pass
        self._client = None
        self._is_connected = False
        logger.info("Kotak Neo session logged out.")
        return True


def get_kotak_client() -> KotakNeoClientWrapper:
    """Return the global KotakNeoClientWrapper singleton."""
    return KotakNeoClientWrapper.get_instance()

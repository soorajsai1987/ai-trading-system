"""
Application settings loaded from environment variables.

Uses pydantic-settings BaseSettings for type-safe configuration
with automatic .env file loading.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Project ──
    project_name: str = "AI Trading Intelligence System"
    version: str = "1.0.0"

    # ── Zerodha Kite Connect ──
    kite_api_key: str = ""
    kite_api_secret: str = ""
    kite_access_token: str = ""

    # ── Kotak Neo ──
    kotak_consumer_key: str = ""
    kotak_mobile_number: str = ""
    kotak_ucc: str = ""
    kotak_mpin: str = ""

    # ── LLM ──
    gemini_api_key: str = ""
    llm_model: str = "google-gla:gemini-2.0-flash"

    # ── Database ──
    database_url: str = "sqlite:///./trading.db"

    # ── Trading Capital (INR) ──
    trading_capital: float = 500_000.0
    equity_capital_ceiling: float = 250_000.0
    options_capital_ceiling: float = 125_000.0
    reserve_capital: float = 125_000.0

    # ── Execution Mode ──
    paper_trading: bool = True
    live_execution_enabled: bool = False

    # ── Risk Parameters (INR) ──
    max_risk_per_trade: float = 2_500.0
    max_aggregate_risk: float = 7_500.0
    daily_loss_limit: float = 5_000.0
    monthly_loss_limit: float = 10_000.0
    max_equity_positions: int = 3
    max_options_strategies: int = 1
    options_max_loss_per_strategy: float = 2_500.0

    # ── Approval ──
    approval_expiry_seconds: int = 300
    price_tolerance_percent: float = 1.0

    # ── API Server ──
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # ── Logging ──
    log_level: str = "INFO"
    log_dir: str = "logs"

    # ── Derived Paths ──
    @property
    def project_root(self) -> Path:
        """Return the project root directory."""
        return Path(__file__).resolve().parent.parent

    @property
    def log_path(self) -> Path:
        """Return the log directory path, creating it if necessary."""
        p = self.project_root / self.log_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        """Return the database file path."""
        url = self.database_url
        if url.startswith("sqlite:///"):
            return Path(url.replace("sqlite:///", ""))
        return Path("trading.db")

    @property
    def is_paper_mode(self) -> bool:
        """Return True if the system is in paper-trading mode."""
        return self.paper_trading or not self.live_execution_enabled

    @property
    def has_kite_credentials(self) -> bool:
        """Return True if Kite Connect credentials are configured."""
        return bool(self.kite_api_key and self.kite_api_secret)

    @property
    def has_kotak_credentials(self) -> bool:
        """Return True if Kotak Neo credentials are configured."""
        return bool(self.kotak_consumer_key and self.kotak_ucc and self.kotak_mobile_number)

    @property
    def has_llm_credentials(self) -> bool:
        """Return True if LLM API credentials are configured."""
        return bool(self.gemini_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached singleton Settings instance."""
    return Settings()

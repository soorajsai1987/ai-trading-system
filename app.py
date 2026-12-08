"""
Main entry point for the AI Trading Intelligence System.

Initializes logging, validates risk configurations, initializes database tables,
displays startup diagnostics banner, and launches the FastAPI server.
"""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
from typing import Any

from loguru import logger
import uvicorn

from config.risk_config import RiskPolicy, get_risk_policy
from config.settings import Settings, get_settings
from database.database import create_tables, get_engine


def setup_logging(settings: Settings) -> None:
    """
    Configure Loguru sinks for stdout and rotating log files.

    Args:
        settings: Application settings.
    """
    logger.remove()

    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )

    # Console sink
    logger.add(
        sys.stdout,
        level=settings.log_level.upper(),
        format=log_format,
        colorize=True,
    )

    # File sink (daily rotation, 30 days retention, compressed)
    log_file = settings.log_path / "trading_{time:YYYY-MM-DD}.log"
    logger.add(
        str(log_file),
        level=settings.log_level.upper(),
        format=log_format,
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        encoding="utf-8",
    )

    logger.debug(f"Logging initialized at level {settings.log_level}. Log directory: {settings.log_path}")


def validate_environment(settings: Settings) -> RiskPolicy:
    """
    Validate system settings, API keys, and capital allocation risk rules.

    Args:
        settings: Application configuration.

    Returns:
        RiskPolicy: The validated risk policy.

    Raises:
        ValueError: If capital allocations exceed total trading capital.
    """
    policy = get_risk_policy()
    if not policy.capital.validate_allocations():
        raise ValueError(
            f"Invalid capital allocation: Equity ({policy.capital.equity_ceiling:,.0f}) + "
            f"Options ({policy.capital.options_ceiling:,.0f}) + Reserve ({policy.capital.reserve:,.0f}) "
            f"exceeds total capital ({policy.capital.total:,.0f})!"
        )

    logger.info("Configuration and capital allocation validated successfully.")
    return policy


def print_startup_banner(settings: Settings, policy: RiskPolicy) -> None:
    """
    Print an informational startup diagnostics banner to the console.

    Args:
        settings: Application configuration.
        policy: Risk policy configuration.
    """
    kite_status = "CONFIGURED" if settings.has_kite_credentials else "NOT CONFIGURED (Using simulated paper feeds)"
    llm_status = f"CONFIGURED ({settings.llm_model})" if settings.has_llm_credentials else "NOT CONFIGURED"
    mode_str = "PAPER TRADING (Safe Mode - No Live Broker Orders)" if settings.is_paper_mode else "LIVE TRADING (Orders will execute on broker!)"

    banner = f"""
===================================================================================
       AI TRADING INTELLIGENCE SYSTEM -- v{settings.version}
       Quantitative Engine with Zerodha Kite Connect Integration
===================================================================================
 [Execution Mode]      : {mode_str}
 [Trading Capital]     : INR {policy.capital.total:,.2f}
   - Equity Ceiling    : INR {policy.capital.equity_ceiling:,.2f} (Max {policy.positions.max_equity_positions} positions)
   - Options Ceiling   : INR {policy.capital.options_ceiling:,.2f} (Max {policy.positions.max_options_strategies} strategy)
   - Cash Reserve      : INR {policy.capital.reserve:,.2f}
 [Risk Safeguards]     :
   - Max Risk / Trade  : INR {policy.max_risk_per_trade:,.2f}
   - Aggregate Risk    : INR {policy.max_aggregate_risk:,.2f}
   - Daily Loss Limit  : INR {policy.losses.daily_loss_limit:,.2f}
 [External Integrations]
   - Zerodha Kite      : {kite_status}
   - AI Reasoning (LLM): {llm_status}
 [Database & Storage]  : {settings.database_url}
 [API Server Endpoint] : http://{settings.api_host}:{settings.api_port}
   - Swagger API Docs  : http://{settings.api_host}:{settings.api_port}/docs
   - System Health     : http://{settings.api_host}:{settings.api_port}/health
===================================================================================
"""
    print(banner)


def start_scheduler(settings: Settings) -> Any | None:
    """
    Optionally initialize and start background periodic tasks (e.g., market checks).

    Args:
        settings: Application configuration.

    Returns:
        Scheduler instance if started, else None.
    """
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from database.repository import TradingRepository

        scheduler = BackgroundScheduler()

        def clean_expired_proposals_job() -> None:
            """Periodic job to mark expired proposals."""
            repo = TradingRepository()
            active = repo.get_pending_proposals()
            logger.debug(f"Heartbeat: {len(active)} active proposals in queue.")

        # Run every 60 seconds
        scheduler.add_job(
            clean_expired_proposals_job,
            "interval",
            seconds=60,
            id="clean_expired_proposals",
            replace_existing=True,
        )
        scheduler.start()
        logger.info("Background task scheduler started successfully.")
        return scheduler
    except ImportError:
        logger.debug("APScheduler not installed or disabled; running without background scheduler.")
        return None
    except Exception as exc:
        logger.warning(f"Could not start background scheduler: {exc}")
        return None


def main() -> None:
    """Main application startup procedure."""
    settings = get_settings()

    # 1. Logging
    setup_logging(settings)
    logger.info(f"Starting {settings.project_name} initialization...")

    # 2. Validation
    policy = validate_environment(settings)

    # 3. Database initialization
    create_tables()

    # 4. Diagnostics Banner
    print_startup_banner(settings, policy)

    # 5. Background Scheduler
    scheduler = start_scheduler(settings)

    # 6. Graceful shutdown handler
    def handle_exit(sig: int, frame: Any) -> None:
        logger.info(f"Received shutdown signal ({sig}). Stopping services...")
        if scheduler and scheduler.running:
            scheduler.shutdown(wait=False)
        logger.info("Shutdown complete. Exiting.")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    # 7. Start Uvicorn Server
    logger.info(f"Serving FastAPI on {settings.api_host}:{settings.api_port}...")
    try:
        uvicorn.run(
            "api.main:app",
            host=settings.api_host,
            port=settings.api_port,
            reload=False,
            log_level=settings.log_level.lower(),
        )
    except KeyboardInterrupt:
        logger.info("Application interrupted by user.")
    finally:
        if scheduler and scheduler.running:
            scheduler.shutdown(wait=False)
        logger.info(f"{settings.project_name} terminated.")


if __name__ == "__main__":
    main()

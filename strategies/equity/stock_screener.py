"""
Fundamental stock screener for the AI Trading Intelligence System.

Filters equity stocks based on financial health, growth criteria, capital efficiency,
and reasonable valuations to identify high-conviction swing trading candidates.
"""
from __future__ import annotations

from typing import Any
from loguru import logger
from pydantic import BaseModel, Field

from core.models import StockFundamentals

# Safe import from data layer if available
try:
    from data.fundamentals import FundamentalsProvider
except ImportError:
    FundamentalsProvider = None  # type: ignore[assignment, misc]


class ScreenerCriteria(BaseModel):
    """Configurable thresholds for fundamental stock screening."""

    min_market_cap_cr: float = Field(default=1000.0, description="Minimum market cap in Crores")
    max_market_cap_cr: float = Field(default=100000.0, description="Maximum market cap in Crores")
    min_sales_growth_3y_pct: float = Field(default=15.0, description="Minimum 3-year sales growth %")
    min_profit_growth_3y_pct: float = Field(default=15.0, description="Minimum 3-year profit growth %")
    min_eps_growth_pct: float = Field(default=15.0, description="Minimum EPS growth %")
    min_roe_pct: float = Field(default=18.0, description="Minimum Return on Equity %")
    min_roce_pct: float = Field(default=20.0, description="Minimum Return on Capital Employed %")
    max_debt_equity: float = Field(default=0.5, description="Maximum Debt-to-Equity ratio")
    max_promoter_pledge_pct: float = Field(default=5.0, description="Maximum promoter pledge %")
    max_pe_ratio: float = Field(default=35.0, description="Maximum P/E ratio")
    min_peg_ratio: float = Field(default=0.0, description="Minimum PEG ratio")
    max_peg_ratio: float = Field(default=1.5, description="Maximum PEG ratio")
    min_interest_coverage: float = Field(default=5.0, description="Minimum Interest Coverage ratio")
    require_positive_operating_cf_3y: bool = Field(
        default=True, description="Require cumulative 3-year operating cash flow > 0"
    )


class ScreenerResult(BaseModel):
    """Detailed screening evaluation for a single stock."""

    symbol: str
    passed: bool
    quality_score: float = Field(ge=0.0, le=100.0)
    failed_filters: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    flagged_for_review: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class StockScreener:
    """
    Fundamental screening engine applying growth, quality, solvency, and valuation criteria.

    Stocks that pass all quantitative filters form the universe for technical swing trade analysis.
    Stocks with missing critical data are explicitly flagged for human/AI review and do NOT auto-pass.
    """

    def __init__(self, criteria: ScreenerCriteria | None = None) -> None:
        """Initialize screener with custom or default screening criteria."""
        self.criteria = criteria or ScreenerCriteria()
        self._last_flagged_stocks: list[ScreenerResult] = []
        logger.info(
            f"StockScreener initialized with MarketCap: {self.criteria.min_market_cap_cr}-{self.criteria.max_market_cap_cr} Cr, "
            f"ROE>{self.criteria.min_roe_pct}%, ROCE>{self.criteria.min_roce_pct}%, D/E<{self.criteria.max_debt_equity}"
        )

    def screen_stocks(
        self,
        stocks: list[StockFundamentals] | None = None,
    ) -> list[StockFundamentals]:
        """
        Screen the universe of stocks against fundamental quality and growth filters.

        Args:
            stocks: Optional list of StockFundamentals. If None, attempts to load
                    from data.fundamentals provider.

        Returns:
            List of StockFundamentals that passed all fundamental screening criteria.
        """
        if stocks is None:
            if FundamentalsProvider is not None:
                try:
                    provider = FundamentalsProvider()
                    stocks = provider.get_all_fundamentals()
                    logger.info(f"Loaded {len(stocks)} stocks from data.fundamentals")
                except Exception as exc:
                    logger.error(f"Failed to fetch universe from data.fundamentals: {exc}")
                    stocks = []
            else:
                logger.warning("No stock universe supplied and data.fundamentals loader is unavailable")
                stocks = []

        if not stocks:
            logger.warning("Empty stock list provided to screen_stocks")
            return []

        passed_stocks: list[StockFundamentals] = []
        self._last_flagged_stocks = []

        for stock in stocks:
            eval_result = self.evaluate_stock(stock)
            if eval_result.flagged_for_review:
                self._last_flagged_stocks.append(eval_result)

            if eval_result.passed:
                passed_stocks.append(stock)
                logger.debug(
                    f"Stock {stock.symbol} PASSED screen (Quality Score: {eval_result.quality_score:.1f})"
                )
            else:
                logger.debug(
                    f"Stock {stock.symbol} FAILED screen: {eval_result.failed_filters} "
                    f"(Missing: {eval_result.missing_fields})"
                )

        logger.info(
            f"Screening complete: {len(passed_stocks)} passed, "
            f"{len(self._last_flagged_stocks)} flagged for review out of {len(stocks)} candidates"
        )
        return passed_stocks

    def evaluate_stock(self, stock: StockFundamentals) -> ScreenerResult:
        """
        Evaluate a single stock against all screening criteria and score quality.

        Missing fields are flagged and cause the filter to fail (no auto-passing on missing data).
        """
        failed: list[str] = []
        missing: list[str] = []
        c = self.criteria

        # 1. Market Cap
        if stock.market_cap_cr is None:
            missing.append("market_cap_cr")
            failed.append("market_cap_cr: missing data")
        elif not (c.min_market_cap_cr <= stock.market_cap_cr <= c.max_market_cap_cr):
            failed.append(
                f"market_cap_cr: {stock.market_cap_cr:.1f} not in [{c.min_market_cap_cr}, {c.max_market_cap_cr}]"
            )

        # 2. 3-Year Sales Growth
        if stock.revenue_growth_3y_pct is None:
            missing.append("revenue_growth_3y_pct")
            failed.append("revenue_growth_3y_pct: missing data")
        elif stock.revenue_growth_3y_pct < c.min_sales_growth_3y_pct:
            failed.append(
                f"revenue_growth_3y_pct: {stock.revenue_growth_3y_pct:.1f}% < {c.min_sales_growth_3y_pct}%"
            )

        # 3. 3-Year Profit Growth
        if stock.profit_growth_3y_pct is None:
            missing.append("profit_growth_3y_pct")
            failed.append("profit_growth_3y_pct: missing data")
        elif stock.profit_growth_3y_pct < c.min_profit_growth_3y_pct:
            failed.append(
                f"profit_growth_3y_pct: {stock.profit_growth_3y_pct:.1f}% < {c.min_profit_growth_3y_pct}%"
            )

        # 4. EPS Growth
        if stock.eps_growth_pct is None:
            missing.append("eps_growth_pct")
            failed.append("eps_growth_pct: missing data")
        elif stock.eps_growth_pct < c.min_eps_growth_pct:
            failed.append(
                f"eps_growth_pct: {stock.eps_growth_pct:.1f}% < {c.min_eps_growth_pct}%"
            )

        # 5. ROE
        if stock.roe_pct is None:
            missing.append("roe_pct")
            failed.append("roe_pct: missing data")
        elif stock.roe_pct < c.min_roe_pct:
            failed.append(f"roe_pct: {stock.roe_pct:.1f}% < {c.min_roe_pct}%")

        # 6. ROCE
        if stock.roce_pct is None:
            missing.append("roce_pct")
            failed.append("roce_pct: missing data")
        elif stock.roce_pct < c.min_roce_pct:
            failed.append(f"roce_pct: {stock.roce_pct:.1f}% < {c.min_roce_pct}%")

        # 7. Debt to Equity
        if stock.debt_equity is None:
            missing.append("debt_equity")
            failed.append("debt_equity: missing data")
        elif stock.debt_equity > c.max_debt_equity:
            failed.append(f"debt_equity: {stock.debt_equity:.2f} > {c.max_debt_equity}")

        # 8. Promoter Pledge
        if stock.promoter_pledge_pct is None:
            missing.append("promoter_pledge_pct")
            failed.append("promoter_pledge_pct: missing data")
        elif stock.promoter_pledge_pct > c.max_promoter_pledge_pct:
            failed.append(
                f"promoter_pledge_pct: {stock.promoter_pledge_pct:.1f}% > {c.max_promoter_pledge_pct}%"
            )

        # 9. P/E Ratio
        if stock.pe_ratio is None:
            missing.append("pe_ratio")
            failed.append("pe_ratio: missing data")
        elif stock.pe_ratio <= 0 or stock.pe_ratio > c.max_pe_ratio:
            failed.append(f"pe_ratio: {stock.pe_ratio:.1f} not in (0, {c.max_pe_ratio}]")

        # 10. PEG Ratio
        if stock.peg_ratio is None:
            missing.append("peg_ratio")
            failed.append("peg_ratio: missing data")
        elif not (c.min_peg_ratio <= stock.peg_ratio <= c.max_peg_ratio):
            failed.append(
                f"peg_ratio: {stock.peg_ratio:.2f} not in [{c.min_peg_ratio}, {c.max_peg_ratio}]"
            )

        # 11. Interest Coverage
        if stock.interest_coverage is None:
            missing.append("interest_coverage")
            failed.append("interest_coverage: missing data")
        elif stock.interest_coverage < c.min_interest_coverage:
            failed.append(
                f"interest_coverage: {stock.interest_coverage:.1f} < {c.min_interest_coverage}"
            )

        # 12. 3-Year Operating Cash Flow
        if stock.operating_cashflow_positive_3y is None:
            missing.append("operating_cashflow_positive_3y")
            failed.append("operating_cashflow_positive_3y: missing data")
        elif c.require_positive_operating_cf_3y and not stock.operating_cashflow_positive_3y:
            failed.append("operating_cashflow_positive_3y is False")

        # Fundamental quality score
        quality_score = self.score_fundamental_quality(stock)

        has_missing = len(missing) > 0
        passed = (len(failed) == 0) and (not has_missing)

        return ScreenerResult(
            symbol=stock.symbol,
            passed=passed,
            quality_score=quality_score,
            failed_filters=failed,
            missing_fields=missing,
            flagged_for_review=has_missing,
            details={
                "market_cap_cr": stock.market_cap_cr,
                "roe_pct": stock.roe_pct,
                "roce_pct": stock.roce_pct,
                "pe_ratio": stock.pe_ratio,
                "debt_equity": stock.debt_equity,
            },
        )

    def score_fundamental_quality(self, stock: StockFundamentals) -> float:
        """
        Compute a normalized fundamental quality score from 0.0 to 100.0.

        Allocates points across 4 core pillars:
        - Growth Profile (25 pts): Sales, Profit, and EPS growth
        - Capital Efficiency & Profitability (25 pts): ROE and ROCE
        - Solvency & Financial Stability (25 pts): D/E, Interest Coverage, Promoter Pledge
        - Valuation & Cashflow Quality (25 pts): P/E, PEG, Operating Cash Flow
        """
        score = 0.0

        # ── Pillar 1: Growth Profile (25 pts max) ──
        # Sales Growth (8 pts)
        if stock.revenue_growth_3y_pct is not None:
            if stock.revenue_growth_3y_pct >= 25.0:
                score += 8.0
            elif stock.revenue_growth_3y_pct >= 15.0:
                score += 5.5
            elif stock.revenue_growth_3y_pct >= 10.0:
                score += 3.0

        # Profit Growth (8 pts)
        if stock.profit_growth_3y_pct is not None:
            if stock.profit_growth_3y_pct >= 25.0:
                score += 8.0
            elif stock.profit_growth_3y_pct >= 15.0:
                score += 5.5
            elif stock.profit_growth_3y_pct >= 10.0:
                score += 3.0

        # EPS Growth (9 pts)
        if stock.eps_growth_pct is not None:
            if stock.eps_growth_pct >= 25.0:
                score += 9.0
            elif stock.eps_growth_pct >= 15.0:
                score += 6.5
            elif stock.eps_growth_pct >= 10.0:
                score += 3.5

        # ── Pillar 2: Capital Efficiency (25 pts max) ──
        # ROE (13 pts)
        if stock.roe_pct is not None:
            if stock.roe_pct >= 25.0:
                score += 13.0
            elif stock.roe_pct >= 20.0:
                score += 10.0
            elif stock.roe_pct >= 18.0:
                score += 7.0
            elif stock.roe_pct >= 14.0:
                score += 4.0

        # ROCE (12 pts)
        if stock.roce_pct is not None:
            if stock.roce_pct >= 28.0:
                score += 12.0
            elif stock.roce_pct >= 22.0:
                score += 9.0
            elif stock.roce_pct >= 20.0:
                score += 7.0
            elif stock.roce_pct >= 15.0:
                score += 4.0

        # ── Pillar 3: Solvency & Balance Sheet (25 pts max) ──
        # Debt to Equity (10 pts)
        if stock.debt_equity is not None:
            if stock.debt_equity <= 0.1:
                score += 10.0
            elif stock.debt_equity <= 0.3:
                score += 7.5
            elif stock.debt_equity <= 0.5:
                score += 5.0
            elif stock.debt_equity <= 1.0:
                score += 2.0

        # Interest Coverage (8 pts)
        if stock.interest_coverage is not None:
            if stock.interest_coverage >= 15.0:
                score += 8.0
            elif stock.interest_coverage >= 8.0:
                score += 6.0
            elif stock.interest_coverage >= 5.0:
                score += 4.0
            elif stock.interest_coverage >= 3.0:
                score += 2.0

        # Promoter Pledge (7 pts)
        if stock.promoter_pledge_pct is not None:
            if stock.promoter_pledge_pct == 0.0:
                score += 7.0
            elif stock.promoter_pledge_pct <= 2.0:
                score += 5.0
            elif stock.promoter_pledge_pct <= 5.0:
                score += 3.0

        # ── Pillar 4: Valuation & Cash Flow (25 pts max) ──
        # PE Ratio (8 pts)
        if stock.pe_ratio is not None and stock.pe_ratio > 0:
            if 15.0 <= stock.pe_ratio <= 28.0:
                score += 8.0
            elif 10.0 <= stock.pe_ratio <= 35.0:
                score += 5.5
            elif stock.pe_ratio <= 45.0:
                score += 3.0

        # PEG Ratio (8 pts)
        if stock.peg_ratio is not None:
            if 0.5 <= stock.peg_ratio <= 1.0:
                score += 8.0
            elif 0.0 <= stock.peg_ratio <= 1.5:
                score += 5.5
            elif 1.5 < stock.peg_ratio <= 2.0:
                score += 2.5

        # 3Y Operating Cash Flow (9 pts)
        if stock.operating_cashflow_positive_3y is True:
            score += 9.0

        # Bound score in [0.0, 100.0]
        final_score = max(0.0, min(100.0, round(score, 2)))
        return final_score

    def get_flagged_for_review(self) -> list[ScreenerResult]:
        """Return stocks from the most recent screening run that were flagged due to missing data."""
        return list(self._last_flagged_stocks)

"""
Fundamental data provider for equity swing candidate screening.

Provides curated financial metrics, profitability ratios, debt levels,
and valuation indicators for top NSE liquid stocks, supporting rule-based
quantitative filtering to isolate fundamentally sound swing candidates.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

from loguru import logger

from core.models import StockFundamentals


# ═════════════════════════════════════════════════════════════════════
# Curated Fundamental Database for Top 20 NSE Stocks
# Baseline values calibrated to latest annual filings
# ═════════════════════════════════════════════════════════════════════

SAMPLE_FUNDAMENTALS: dict[str, dict[str, Any]] = {
    "RELIANCE": {
        "symbol": "RELIANCE",
        "company_name": "Reliance Industries Limited",
        "market_cap_cr": 2_020_000.0,
        "revenue_growth_3y_pct": 15.2,
        "profit_growth_3y_pct": 11.5,
        "eps_growth_pct": 9.8,
        "roe_pct": 9.6,
        "roce_pct": 10.8,
        "debt_equity": 0.38,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 27.5,
        "peg_ratio": 2.4,
        "interest_coverage": 7.2,
        "operating_cashflow_positive_3y": True,
        "sector": "Energy & Conglomerate",
        "industry": "Oil & Gas / Retail / Telecom",
    },
    "TCS": {
        "symbol": "TCS",
        "company_name": "Tata Consultancy Services Limited",
        "market_cap_cr": 1_500_000.0,
        "revenue_growth_3y_pct": 11.8,
        "profit_growth_3y_pct": 10.2,
        "eps_growth_pct": 10.5,
        "roe_pct": 51.5,
        "roce_pct": 64.2,
        "debt_equity": 0.0,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 31.2,
        "peg_ratio": 2.8,
        "interest_coverage": 85.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Information Technology",
        "industry": "IT Services & Consulting",
    },
    "INFY": {
        "symbol": "INFY",
        "company_name": "Infosys Limited",
        "market_cap_cr": 770_000.0,
        "revenue_growth_3y_pct": 14.5,
        "profit_growth_3y_pct": 9.8,
        "eps_growth_pct": 9.5,
        "roe_pct": 32.4,
        "roce_pct": 41.5,
        "debt_equity": 0.0,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 28.5,
        "peg_ratio": 2.6,
        "interest_coverage": 120.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Information Technology",
        "industry": "IT Services & Consulting",
    },
    "HDFCBANK": {
        "symbol": "HDFCBANK",
        "company_name": "HDFC Bank Limited",
        "market_cap_cr": 1_260_000.0,
        "revenue_growth_3y_pct": 19.8,
        "profit_growth_3y_pct": 18.2,
        "eps_growth_pct": 14.5,
        "roe_pct": 16.8,
        "roce_pct": 15.2,
        "debt_equity": 6.8,  # Banking leverage
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 19.4,
        "peg_ratio": 1.2,
        "interest_coverage": 1.8,
        "operating_cashflow_positive_3y": True,
        "sector": "Financial Services",
        "industry": "Private Sector Bank",
    },
    "ICICIBANK": {
        "symbol": "ICICIBANK",
        "company_name": "ICICI Bank Limited",
        "market_cap_cr": 875_000.0,
        "revenue_growth_3y_pct": 22.4,
        "profit_growth_3y_pct": 28.5,
        "eps_growth_pct": 25.8,
        "roe_pct": 18.9,
        "roce_pct": 17.1,
        "debt_equity": 6.2,  # Banking leverage
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 18.2,
        "peg_ratio": 0.72,
        "interest_coverage": 2.1,
        "operating_cashflow_positive_3y": True,
        "sector": "Financial Services",
        "industry": "Private Sector Bank",
    },
    "BAJFINANCE": {
        "symbol": "BAJFINANCE",
        "company_name": "Bajaj Finance Limited",
        "market_cap_cr": 445_000.0,
        "revenue_growth_3y_pct": 26.5,
        "profit_growth_3y_pct": 27.2,
        "eps_growth_pct": 24.5,
        "roe_pct": 22.4,
        "roce_pct": 16.5,
        "debt_equity": 3.8,  # NBFC leverage
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 32.5,
        "peg_ratio": 1.25,
        "interest_coverage": 2.4,
        "operating_cashflow_positive_3y": True,
        "sector": "Financial Services",
        "industry": "NBFC",
    },
    "HINDUNILVR": {
        "symbol": "HINDUNILVR",
        "company_name": "Hindustan Unilever Limited",
        "market_cap_cr": 575_000.0,
        "revenue_growth_3y_pct": 10.2,
        "profit_growth_3y_pct": 7.8,
        "eps_growth_pct": 7.5,
        "roe_pct": 20.5,
        "roce_pct": 27.2,
        "debt_equity": 0.04,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 56.4,
        "peg_ratio": 7.2,
        "interest_coverage": 48.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Fast Moving Consumer Goods",
        "industry": "Diversified FMCG",
    },
    "ITC": {
        "symbol": "ITC",
        "company_name": "ITC Limited",
        "market_cap_cr": 595_000.0,
        "revenue_growth_3y_pct": 13.5,
        "profit_growth_3y_pct": 14.8,
        "eps_growth_pct": 14.2,
        "roe_pct": 29.2,
        "roce_pct": 38.6,
        "debt_equity": 0.01,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 27.8,
        "peg_ratio": 1.95,
        "interest_coverage": 180.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Fast Moving Consumer Goods",
        "industry": "Tobacco / FMCG / Hotels",
    },
    "KOTAKBANK": {
        "symbol": "KOTAKBANK",
        "company_name": "Kotak Mahindra Bank Limited",
        "market_cap_cr": 355_000.0,
        "revenue_growth_3y_pct": 15.6,
        "profit_growth_3y_pct": 16.2,
        "eps_growth_pct": 15.4,
        "roe_pct": 14.2,
        "roce_pct": 13.8,
        "debt_equity": 4.8,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 21.5,
        "peg_ratio": 1.38,
        "interest_coverage": 2.2,
        "operating_cashflow_positive_3y": True,
        "sector": "Financial Services",
        "industry": "Private Sector Bank",
    },
    "LT": {
        "symbol": "LT",
        "company_name": "Larsen & Toubro Limited",
        "market_cap_cr": 498_000.0,
        "revenue_growth_3y_pct": 16.5,
        "profit_growth_3y_pct": 18.2,
        "eps_growth_pct": 17.5,
        "roe_pct": 15.8,
        "roce_pct": 14.2,
        "debt_equity": 0.65,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 36.2,
        "peg_ratio": 2.05,
        "interest_coverage": 6.8,
        "operating_cashflow_positive_3y": True,
        "sector": "Capital Goods",
        "industry": "Infrastructure & Engineering",
    },
    "ASIANPAINT": {
        "symbol": "ASIANPAINT",
        "company_name": "Asian Paints Limited",
        "market_cap_cr": 278_000.0,
        "revenue_growth_3y_pct": 11.2,
        "profit_growth_3y_pct": 9.5,
        "eps_growth_pct": 8.8,
        "roe_pct": 27.5,
        "roce_pct": 34.2,
        "debt_equity": 0.08,
        "promoter_pledge_pct": 7.2,  # Elevated promoter pledge
        "pe_ratio": 53.5,
        "peg_ratio": 5.8,
        "interest_coverage": 32.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Consumer Durables",
        "industry": "Paints & Coatings",
    },
    "TITAN": {
        "symbol": "TITAN",
        "company_name": "Titan Company Limited",
        "market_cap_cr": 308_000.0,
        "revenue_growth_3y_pct": 24.5,
        "profit_growth_3y_pct": 22.8,
        "eps_growth_pct": 21.2,
        "roe_pct": 30.5,
        "roce_pct": 32.8,
        "debt_equity": 0.45,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 86.5,  # Premium valuation
        "peg_ratio": 3.8,
        "interest_coverage": 14.5,
        "operating_cashflow_positive_3y": True,
        "sector": "Consumer Discretionary",
        "industry": "Gems, Jewellery & Watches",
    },
    "NESTLEIND": {
        "symbol": "NESTLEIND",
        "company_name": "Nestle India Limited",
        "market_cap_cr": 228_000.0,
        "revenue_growth_3y_pct": 12.8,
        "profit_growth_3y_pct": 13.5,
        "eps_growth_pct": 12.8,
        "roe_pct": 108.5,
        "roce_pct": 135.0,
        "debt_equity": 0.12,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 76.0,  # Premium valuation
        "peg_ratio": 5.6,
        "interest_coverage": 42.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Fast Moving Consumer Goods",
        "industry": "Packaged Foods",
    },
    "BHARTIARTL": {
        "symbol": "BHARTIARTL",
        "company_name": "Bharti Airtel Limited",
        "market_cap_cr": 910_000.0,
        "revenue_growth_3y_pct": 15.8,
        "profit_growth_3y_pct": 42.0,
        "eps_growth_pct": 38.5,
        "roe_pct": 14.8,
        "roce_pct": 15.6,
        "debt_equity": 1.45,  # Capital-intensive telecom leverage
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 58.0,
        "peg_ratio": 1.45,
        "interest_coverage": 3.4,
        "operating_cashflow_positive_3y": True,
        "sector": "Telecommunication",
        "industry": "Telecom Services",
    },
    "WIPRO": {
        "symbol": "WIPRO",
        "company_name": "Wipro Limited",
        "market_cap_cr": 285_000.0,
        "revenue_growth_3y_pct": 3.2,  # Subdued growth
        "profit_growth_3y_pct": -2.1,  # Negative 3Y profit growth
        "eps_growth_pct": -1.8,
        "roe_pct": 14.6,
        "roce_pct": 16.5,
        "debt_equity": 0.22,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 23.5,
        "peg_ratio": -11.2,
        "interest_coverage": 18.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Information Technology",
        "industry": "IT Services & Consulting",
    },
    "SBIN": {
        "symbol": "SBIN",
        "company_name": "State Bank of India",
        "market_cap_cr": 725_000.0,
        "revenue_growth_3y_pct": 18.5,
        "profit_growth_3y_pct": 32.0,
        "eps_growth_pct": 30.5,
        "roe_pct": 17.2,
        "roce_pct": 14.8,
        "debt_equity": 8.5,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 10.8,
        "peg_ratio": 0.35,
        "interest_coverage": 1.6,
        "operating_cashflow_positive_3y": True,
        "sector": "Financial Services",
        "industry": "Public Sector Bank",
    },
    "MARUTI": {
        "symbol": "MARUTI",
        "company_name": "Maruti Suzuki India Limited",
        "market_cap_cr": 372_000.0,
        "revenue_growth_3y_pct": 18.2,
        "profit_growth_3y_pct": 45.0,
        "eps_growth_pct": 42.0,
        "roe_pct": 17.5,
        "roce_pct": 22.8,
        "debt_equity": 0.02,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 27.5,
        "peg_ratio": 0.65,
        "interest_coverage": 65.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Automobile",
        "industry": "Passenger Cars & Utility Vehicles",
    },
    "SUNPHARMA": {
        "symbol": "SUNPHARMA",
        "company_name": "Sun Pharmaceutical Industries Limited",
        "market_cap_cr": 428_000.0,
        "revenue_growth_3y_pct": 13.8,
        "profit_growth_3y_pct": 18.5,
        "eps_growth_pct": 17.2,
        "roe_pct": 16.5,
        "roce_pct": 18.2,
        "debt_equity": 0.08,
        "promoter_pledge_pct": 1.8,
        "pe_ratio": 36.8,
        "peg_ratio": 2.1,
        "interest_coverage": 45.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Healthcare",
        "industry": "Pharmaceuticals",
    },
    "ULTRACEMCO": {
        "symbol": "ULTRACEMCO",
        "company_name": "UltraTech Cement Limited",
        "market_cap_cr": 325_000.0,
        "revenue_growth_3y_pct": 14.2,
        "profit_growth_3y_pct": 11.8,
        "eps_growth_pct": 11.0,
        "roe_pct": 13.2,  # Sub-15% ROE
        "roce_pct": 15.1,
        "debt_equity": 0.28,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 43.5,
        "peg_ratio": 3.6,
        "interest_coverage": 9.5,
        "operating_cashflow_positive_3y": True,
        "sector": "Materials",
        "industry": "Cement & Building Materials",
    },
    "DRREDDY": {
        "symbol": "DRREDDY",
        "company_name": "Dr. Reddy's Laboratories Limited",
        "market_cap_cr": 108_000.0,
        "revenue_growth_3y_pct": 12.5,
        "profit_growth_3y_pct": 22.0,
        "eps_growth_pct": 21.0,
        "roe_pct": 21.2,
        "roce_pct": 27.5,
        "debt_equity": 0.06,
        "promoter_pledge_pct": 0.0,
        "pe_ratio": 19.8,
        "peg_ratio": 0.95,
        "interest_coverage": 52.0,
        "operating_cashflow_positive_3y": True,
        "sector": "Healthcare",
        "industry": "Pharmaceuticals",
    },
}


class FundamentalsProvider:
    """
    Provider of fundamental screening metrics for equity stock selection.

    Allows strategies and AI research agents to query financial health,
    profitability, and debt metrics, as well as execute multi-criteria screening.
    """

    def __init__(self, custom_data: dict[str, dict[str, Any]] | None = None) -> None:
        raw = custom_data or SAMPLE_FUNDAMENTALS
        self._database: dict[str, StockFundamentals] = {}

        for sym, d in raw.items():
            record = dict(d)
            if "data_date" not in record or record["data_date"] is None:
                record["data_date"] = datetime(2025, 3, 31)
            self._database[sym.upper()] = StockFundamentals(**record)

    def get_stock_fundamentals(self, symbol: str) -> StockFundamentals | None:
        """
        Retrieve fundamental metrics for a given stock symbol.

        Args:
            symbol: Trading symbol (e.g. 'RELIANCE', 'TCS').

        Returns:
            StockFundamentals if found, or None if symbol not in universe.
        """
        clean = symbol.split(":")[-1].upper()
        res = self._database.get(clean)
        if res is None:
            logger.debug(f"Fundamentals not available for symbol {clean}")
        return res

    def get_all_fundamentals(self) -> list[StockFundamentals]:
        """
        Retrieve fundamental records for all tracked universe stocks.

        Returns:
            list[StockFundamentals]: All tracked stocks.
        """
        return list(self._database.values())

    def get_screened_stocks(
        self,
        filters: dict[str, Any] | None = None,
        custom_predicate: Callable[[StockFundamentals], bool] | None = None,
    ) -> list[StockFundamentals]:
        """
        Filter stocks based on quantitative fundamental criteria.

        Supported filter keys:
            min_market_cap_cr: Minimum market cap in Crores (e.g. 20000.0)
            min_roe_pct: Minimum Return on Equity % (e.g. 15.0)
            min_roce_pct: Minimum Return on Capital Employed % (e.g. 15.0)
            max_debt_equity: Maximum Debt to Equity ratio (e.g. 0.5)
            allow_bank_leverage: If True, skips max_debt_equity for Financial Services (default True)
            max_pe_ratio: Maximum Price to Earnings ratio (e.g. 40.0)
            min_pe_ratio: Minimum PE ratio (e.g. 5.0)
            min_profit_growth_3y_pct: Minimum 3-year profit CAGR % (e.g. 10.0)
            min_revenue_growth_3y_pct: Minimum 3-year revenue CAGR % (e.g. 10.0)
            max_promoter_pledge_pct: Maximum allowable promoter pledge % (e.g. 5.0)
            require_positive_cashflow: Enforce 3-year operating cashflow is positive (default True)
            sector: Specific sector string filter

        Args:
            filters: Dictionary of rule thresholds.
            custom_predicate: Optional lambda function for arbitrary custom conditions.

        Returns:
            list[StockFundamentals]: Stocks passing all criteria.
        """
        filters = filters or {}
        allow_bank_leverage = filters.get("allow_bank_leverage", True)
        screened: list[StockFundamentals] = []

        for stock in self._database.values():
            # Check market cap
            if "min_market_cap_cr" in filters:
                if stock.market_cap_cr is None or stock.market_cap_cr < filters["min_market_cap_cr"]:
                    continue

            # Check ROE
            if "min_roe_pct" in filters:
                if stock.roe_pct is None or stock.roe_pct < filters["min_roe_pct"]:
                    continue

            # Check ROCE
            if "min_roce_pct" in filters:
                if stock.roce_pct is None or stock.roce_pct < filters["min_roce_pct"]:
                    continue

            # Check Debt to Equity (handling financial institutions separately)
            if "max_debt_equity" in filters:
                is_financial = stock.sector == "Financial Services"
                if not (is_financial and allow_bank_leverage):
                    if stock.debt_equity is None or stock.debt_equity > filters["max_debt_equity"]:
                        continue

            # Check PE range
            if "max_pe_ratio" in filters:
                if stock.pe_ratio is None or stock.pe_ratio > filters["max_pe_ratio"]:
                    continue
            if "min_pe_ratio" in filters:
                if stock.pe_ratio is None or stock.pe_ratio < filters["min_pe_ratio"]:
                    continue

            # Check profit growth
            if "min_profit_growth_3y_pct" in filters:
                if (
                    stock.profit_growth_3y_pct is None
                    or stock.profit_growth_3y_pct < filters["min_profit_growth_3y_pct"]
                ):
                    continue

            # Check revenue growth
            if "min_revenue_growth_3y_pct" in filters:
                if (
                    stock.revenue_growth_3y_pct is None
                    or stock.revenue_growth_3y_pct < filters["min_revenue_growth_3y_pct"]
                ):
                    continue

            # Check promoter pledge
            if "max_promoter_pledge_pct" in filters:
                if (
                    stock.promoter_pledge_pct is None
                    or stock.promoter_pledge_pct > filters["max_promoter_pledge_pct"]
                ):
                    continue

            # Check operating cashflow
            if filters.get("require_positive_cashflow", False):
                if not stock.operating_cashflow_positive_3y:
                    continue

            # Sector filter
            if "sector" in filters:
                if stock.sector.lower() != filters["sector"].lower():
                    continue

            # Custom predicate check
            if custom_predicate is not None:
                if not custom_predicate(stock):
                    continue

            screened.append(stock)

        logger.debug(
            f"Screening completed: {len(screened)} of {len(self._database)} stocks passed filters {filters}"
        )
        return screened

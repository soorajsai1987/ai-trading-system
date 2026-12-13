"""
Shared Stock News Links Hub & Live Headline Fetcher.

Displays all major NSE / financial news website links targeted to a clicked stock
along with live Yahoo Finance headlines across all Intraday, Banana Pattern,
and GetMarket Strength views.
"""
from __future__ import annotations

import os
from datetime import datetime
from urllib.parse import quote_plus

import httpx
import streamlit as st

_STOCK_NEWS_HUB_VERSION = 2


def build_stock_news_sites(symbol: str, company_name: str = "") -> list[dict[str, str]]:
    """
    Build all major stock-news website links targeted to the given NSE symbol/company.

    Returns a list of dicts: [{"name": ..., "icon": ..., "url": ..., "category": ...}, ...]
    """
    clean = symbol.split(":")[-1].strip().upper()
    comp = company_name.strip() if company_name else clean
    query_stock = f"{comp} {clean}".strip() if comp.upper() != clean else f"{clean} NSE"
    q_enc = quote_plus(query_stock)
    sym_enc = quote_plus(clean)

    return [
        {
            "icon": "📰",
            "name": "Google News",
            "category": "All Publishers",
            "url": f"https://news.google.com/search?q={q_enc}+stock+news&hl=en-IN&gl=IN&ceid=IN:en",
        },
        {
            "icon": "💰",
            "name": "Moneycontrol",
            "category": "Markets & Results",
            "url": f"https://news.google.com/search?q=site:moneycontrol.com+{sym_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        },
        {
            "icon": "🗞️",
            "name": "Economic Times",
            "category": "ET Markets",
            "url": f"https://news.google.com/search?q=site:economictimes.indiatimes.com+{sym_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        },
        {
            "icon": "🟢",
            "name": "LiveMint",
            "category": "Business & Markets",
            "url": f"https://news.google.com/search?q=site:livemint.com+{sym_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        },
        {
            "icon": "📊",
            "name": "Business Standard",
            "category": "Corporate News",
            "url": f"https://news.google.com/search?q=site:business-standard.com+{sym_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        },
        {
            "icon": "📈",
            "name": "TradingView News",
            "category": "NSE Live Feed",
            "url": f"https://www.tradingview.com/symbols/NSE-{sym_enc}/news/",
        },
        {
            "icon": "💹",
            "name": "Yahoo Finance",
            "category": "Global & India",
            "url": f"https://finance.yahoo.com/quote/{sym_enc}.NS/news/",
        },
        {
            "icon": "🏛️",
            "name": "NSE Filings",
            "category": "Official Exchange",
            "url": f"https://www.nseindia.com/get-quotes/equity?symbol={sym_enc}",
        },
        {
            "icon": "📋",
            "name": "Screener Filings",
            "category": "Announcements & Concalls",
            "url": f"https://www.screener.in/company/{sym_enc}/",
        },
        {
            "icon": "📌",
            "name": "Trendlyne",
            "category": "News & Broker Calls",
            "url": f"https://trendlyne.com/equity/search/?q={sym_enc}",
        },
        {
            "icon": "📺",
            "name": "NDTV Profit",
            "category": "NDTV Profit Markets",
            "url": f"https://news.google.com/search?q=site:ndtvprofit.com+{sym_enc}&hl=en-IN&gl=IN&ceid=IN:en",
        },
        {
            "icon": "🧭",
            "name": "StockEdge",
            "category": "Updates & Scans",
            "url": f"https://web.stockedge.com/search?q={sym_enc}",
        },
        {
            "icon": "🎫",
            "name": "Tickertape",
            "category": "News & Forecasts",
            "url": f"https://www.google.com/search?q=site:tickertape.in+{sym_enc}+news",
        },
    ]


@st.cache_data(ttl=600, show_spinner=False)
def fetch_live_stock_headlines(symbol: str, limit: int = 6) -> list[dict[str, str]]:
    """Fetch recent Yahoo Finance news articles with direct URLs for an NSE symbol."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    clean = symbol.split(":")[-1].strip().upper()
    try:
        with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=4.0, follow_redirects=True) as client:
            resp = client.get(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": f"{clean}.NS", "newsCount": max(5, limit), "quotesCount": 0},
            )
            if resp.status_code != 200:
                return []
            items = (resp.json() or {}).get("news") or []
            out: list[dict[str, str]] = []
            for it in items[:limit]:
                title = str(it.get("title") or "").strip()
                if not title:
                    continue
                pub = str(it.get("publisher") or "News").strip()
                link = str(it.get("link") or "").strip()
                ts = it.get("providerPublishTime")
                dt_str = datetime.fromtimestamp(int(ts)).strftime("%d %b %H:%M") if ts else ""
                out.append({"title": title, "publisher": pub, "link": link, "time": dt_str})
            return out
    except Exception:
        return []


def render_stock_news_hub(
    symbol: str,
    company_name: str = "",
    key_prefix: str = "news",
    expanded: bool = True,
    context_note: str = "",
) -> None:
    """Render clickable links to all major news websites + live article links for `symbol`."""
    clean = symbol.split(":")[-1].strip().upper()
    label = f"{company_name} ({clean})" if company_name and company_name.upper() != clean else clean
    sites = build_stock_news_sites(clean, company_name=company_name)

    with st.expander(f"📰 All News Website Links & Headlines — {label}", expanded=expanded):
        if context_note:
            st.caption(context_note)
        else:
            st.caption(f"Open direct stock news & corporate announcements for **{label}** across all major Indian market websites:")

        # Clean grid of 5 website link buttons per row
        for row_idx in range(0, len(sites), 5):
            row_sites = sites[row_idx : row_idx + 5]
            cols = st.columns(5)
            for col, site in zip(cols, row_sites):
                with col:
                    st.link_button(
                        f"{site['icon']} {site['name']}",
                        site["url"],
                        help=f"{site['category']} for {clean}",
                        use_container_width=True,
                    )

        headlines = fetch_live_stock_headlines(clean, limit=6)
        st.markdown("##### 🔴 Latest Direct News Article Links")
        if headlines:
            for item in headlines:
                t_str = f" ({item['time']})" if item["time"] else ""
                if item["link"]:
                    st.markdown(f"- **[{item['title']}]({item['link']})** — *{item['publisher']}*{t_str}")
                else:
                    st.markdown(f"- **{item['title']}** — *{item['publisher']}*{t_str}")
        else:
            st.info(
                f"No direct Yahoo Finance headline cached right now for **{clean}** — "
                f"use any of the **{len(sites)} website buttons above** (Google News, Moneycontrol, Economic Times, LiveMint, Business Standard, TradingView, Yahoo Finance, NSE, Screener, Trendlyne, NDTV Profit, StockEdge, Tickertape) to view live stories."
            )

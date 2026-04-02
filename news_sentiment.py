"""
News Sentiment Analyzer
=========================
Fetches financial news headlines and analyzes sentiment.
Stores sentiment in knowledge DB for trading decisions.

Uses free RSS feeds from major financial news sources.
No API keys needed.

Sentiment scoring:
- Positive words (bullish, rally, surge, gain, profit, growth) → +1
- Negative words (crash, drop, fall, loss, crisis, fear, sell-off) → -1
- Weighted by recency: newer news matters more
"""

import warnings
warnings.filterwarnings('ignore')

import re
import os
import json
import sqlite3
import time
import numpy as np
from datetime import datetime, timedelta

DB_PATH = r"C:\claude\knowledge.db"

# Sentiment word lists (financial-specific)
BULLISH_WORDS = {
    'bullish': 2, 'rally': 2, 'surge': 2, 'soar': 2, 'breakout': 2,
    'gain': 1, 'gains': 1, 'profit': 1, 'growth': 1, 'rise': 1, 'rises': 1,
    'rising': 1, 'higher': 1, 'up': 0.5, 'positive': 1, 'recovery': 1.5,
    'bounce': 1.5, 'rebound': 1.5, 'strong': 1, 'strength': 1,
    'buy': 1, 'buying': 1, 'accumulate': 1.5, 'demand': 1,
    'outperform': 1.5, 'upgrade': 1.5, 'beat': 1, 'record': 1.5,
    'boom': 2, 'momentum': 1, 'optimism': 1.5, 'optimistic': 1.5,
    'support': 0.5, 'uptrend': 1.5, 'breakout': 2,
    'all-time high': 2, 'ath': 2, 'moon': 1.5,
    'institutional': 1, 'adoption': 1.5, 'approval': 1.5,
    'etf': 1, 'halving': 1.5,  # crypto specific
}

# Macroeconomic event words (from YouTube: 100 years of S&P data + macro indicators)
MACRO_BULLISH = {
    'rate cut': 2, 'rate cuts': 2, 'dovish': 2, 'easing': 1.5,
    'stimulus': 2, 'quantitative easing': 2, 'qe': 1.5,
    'low inflation': 1.5, 'disinflation': 1, 'soft landing': 2,
    'strong jobs': 1, 'employment growth': 1, 'consumer confidence': 1,
    'gdp growth': 1.5, 'economic recovery': 2, 'expansion': 1,
}

MACRO_BEARISH = {
    'rate hike': -2, 'rate hikes': -2, 'hawkish': -2, 'tightening': -1.5,
    'tapering': -1.5, 'quantitative tightening': -2, 'qt': -1.5,
    'high inflation': -1.5, 'stagflation': -2, 'hard landing': -2,
    'job losses': -1.5, 'unemployment rise': -1.5, 'layoffs': -1,
    'gdp decline': -1.5, 'recession': -2, 'contraction': -1.5,
    'debt ceiling': -1.5, 'government shutdown': -1.5, 'default risk': -2,
    'inverted yield curve': -2, 'vix spike': -1.5,
}

BEARISH_WORDS = {
    'bearish': -2, 'crash': -2, 'collapse': -2, 'plunge': -2, 'plummet': -2,
    'drop': -1, 'drops': -1, 'fall': -1, 'falls': -1, 'falling': -1,
    'decline': -1, 'lower': -1, 'down': -0.5, 'negative': -1,
    'loss': -1, 'losses': -1, 'sell': -1, 'selling': -1, 'selloff': -2,
    'sell-off': -2, 'dump': -1.5, 'dumping': -1.5,
    'fear': -1.5, 'panic': -2, 'crisis': -2, 'recession': -2,
    'weak': -1, 'weakness': -1, 'underperform': -1.5, 'downgrade': -1.5,
    'miss': -1, 'warning': -1.5, 'risk': -1, 'bubble': -1.5,
    'correction': -1, 'downtrend': -1.5, 'breakdown': -2,
    'hack': -2, 'fraud': -2, 'ban': -2, 'regulation': -1,  # crypto specific
    'liquidation': -1.5, 'bankruptcy': -2, 'default': -2,
    'inflation': -1, 'tariff': -1, 'war': -1.5, 'sanction': -1,
}

# Symbol-specific keywords
SYMBOL_KEYWORDS = {
    'BTCUSD': ['bitcoin', 'btc', 'crypto', 'cryptocurrency', 'blockchain', 'halving', 'satoshi'],
    'ETHUSD': ['ethereum', 'eth', 'ether', 'defi', 'smart contract'],
    'XAUUSD': ['gold', 'precious metal', 'safe haven', 'bullion'],
    'XAGUSD': ['silver'],
    'EURUSD': ['euro', 'ecb', 'european', 'eurozone'],
    'GBPUSD': ['pound', 'sterling', 'boe', 'bank of england', 'brexit'],
    'USDJPY': ['yen', 'boj', 'bank of japan', 'japanese'],
    'XTIUSD': ['oil', 'crude', 'wti', 'opec', 'petroleum'],
    'US500': ['s&p', 'sp500', 's&p 500', 'wall street'],
    'USTEC': ['nasdaq', 'tech stocks', 'technology'],
}


def analyze_text_sentiment(text):
    """Score a single text for financial sentiment including macro indicators"""
    text_lower = text.lower()
    score = 0
    matches = []

    for word, weight in BULLISH_WORDS.items():
        count = text_lower.count(word)
        if count > 0:
            score += weight * count
            matches.append(f"+{word}")

    for word, weight in BEARISH_WORDS.items():
        count = text_lower.count(word)
        if count > 0:
            score += weight * count
            matches.append(f"{word}")

    # Macro indicators (weighted 1.5x — macro events move markets more)
    for word, weight in MACRO_BULLISH.items():
        count = text_lower.count(word)
        if count > 0:
            score += weight * count * 1.5
            matches.append(f"+MACRO:{word}")

    for word, weight in MACRO_BEARISH.items():
        count = text_lower.count(word)
        if count > 0:
            score += weight * count * 1.5
            matches.append(f"MACRO:{word}")

    return score, matches


def get_symbol_sentiment(text, symbol):
    """Check if text is relevant to a specific symbol and score it"""
    text_lower = text.lower()
    keywords = SYMBOL_KEYWORDS.get(symbol, [])

    # Check if any keyword matches
    relevant = False
    for kw in keywords:
        if kw in text_lower:
            relevant = True
            break

    if not relevant:
        # General market news still matters, but less
        general_keywords = ['market', 'stock', 'trading', 'economy', 'fed', 'interest rate',
                           'inflation', 'gdp', 'employment', 'jobs']
        for kw in general_keywords:
            if kw in text_lower:
                relevant = True
                break

    if not relevant:
        return 0, False

    score, _ = analyze_text_sentiment(text)
    return score, True


def fetch_news_from_web():
    """
    Fetch financial news headlines from free sources.
    Returns list of {'title': str, 'source': str, 'timestamp': str}
    """
    headlines = []

    try:
        import urllib.request
        import xml.etree.ElementTree as ET

        # RSS feeds (free, no API key)
        feeds = [
            ('https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD&region=US&lang=en-US', 'Yahoo Finance BTC'),
            ('https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US', 'Yahoo Finance SP500'),
            ('https://www.investing.com/rss/news.rss', 'Investing.com'),
        ]

        for url, source in feeds:
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                response = urllib.request.urlopen(req, timeout=10)
                data = response.read().decode('utf-8', errors='ignore')
                root = ET.fromstring(data)

                for item in root.findall('.//item')[:20]:
                    title = item.find('title')
                    pub_date = item.find('pubDate')
                    desc = item.find('description')

                    if title is not None:
                        headlines.append({
                            'title': title.text or '',
                            'description': (desc.text or '')[:500] if desc is not None else '',
                            'source': source,
                            'timestamp': pub_date.text if pub_date is not None else datetime.utcnow().isoformat(),
                        })
            except:
                continue

    except:
        pass

    return headlines


def record_news_sentiment(db_path=DB_PATH):
    """Fetch news, analyze sentiment, store in DB"""
    db = sqlite3.connect(db_path)
    db.execute("""
        CREATE TABLE IF NOT EXISTS news_sentiment (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT,
            title TEXT,
            sentiment_score REAL,
            symbols_relevant TEXT
        )
    """)

    headlines = fetch_news_from_web()
    if not headlines:
        db.close()
        return 0, 0

    count = 0
    total_score = 0

    for h in headlines:
        text = h['title'] + ' ' + h.get('description', '')
        score, matches = analyze_text_sentiment(text)

        # Find relevant symbols
        relevant_syms = []
        for sym, keywords in SYMBOL_KEYWORDS.items():
            for kw in keywords:
                if kw in text.lower():
                    relevant_syms.append(sym)
                    break

        if score != 0 or relevant_syms:
            db.execute("""
                INSERT INTO news_sentiment (timestamp, source, title, sentiment_score, symbols_relevant)
                VALUES (?, ?, ?, ?, ?)
            """, (
                datetime.utcnow().isoformat(),
                h['source'],
                h['title'][:200],
                score,
                json.dumps(relevant_syms),
            ))
            count += 1
            total_score += score

    db.commit()
    db.close()
    return count, total_score


def get_news_score(symbol, hours_back=6, db_path=DB_PATH):
    """
    Get aggregated news sentiment for a symbol over recent hours.
    Returns score (-1 to +1) and details.
    """
    db = sqlite3.connect(db_path)

    cutoff = (datetime.utcnow() - timedelta(hours=hours_back)).isoformat()

    # Get symbol-specific news
    rows = db.execute("""
        SELECT sentiment_score, title, timestamp
        FROM news_sentiment
        WHERE timestamp > ? AND (symbols_relevant LIKE ? OR symbols_relevant LIKE '%"general"%')
        ORDER BY timestamp DESC
        LIMIT 50
    """, (cutoff, f'%"{symbol}"%')).fetchall()

    # Also get general market news
    general = db.execute("""
        SELECT sentiment_score, title, timestamp
        FROM news_sentiment
        WHERE timestamp > ? AND symbols_relevant = '[]'
        ORDER BY timestamp DESC
        LIMIT 20
    """, (cutoff,)).fetchall()

    # Cross-instrument impact: if USD news, affects all USD pairs
    cross = []
    if 'USD' in symbol:
        cross = db.execute("""
            SELECT sentiment_score, title, timestamp
            FROM news_sentiment
            WHERE timestamp > ? AND (
                title LIKE '%fed%' OR title LIKE '%dollar%' OR title LIKE '%treasury%'
                OR title LIKE '%inflation%' OR title LIKE '%interest rate%'
                OR title LIKE '%employment%' OR title LIKE '%jobs%' OR title LIKE '%gdp%'
            )
            ORDER BY timestamp DESC
            LIMIT 10
        """, (cutoff,)).fetchall()

    db.close()

    if not rows and not general and not cross:
        return 0, {'count': 0, 'headlines': []}

    # Weight by recency
    total_score = 0
    total_weight = 0

    for score, title, ts in rows:
        weight = 1.0  # symbol-specific gets full weight
        total_score += score * weight
        total_weight += abs(weight)

    for score, title, ts in general:
        weight = 0.3  # general market gets 30% weight
        total_score += score * weight
        total_weight += abs(weight)

    for score, title, ts in cross:
        weight = 0.5  # cross-instrument USD news gets 50% weight
        # USD-positive news = bearish for XXXUSD pairs, bullish for USDXXX pairs
        if symbol.startswith('USD'):
            total_score += score * weight  # USD strength = this pair up
        else:
            total_score -= score * weight  # USD strength = this pair down
        total_weight += abs(weight)

    if total_weight > 0:
        avg_score = total_score / total_weight
    else:
        avg_score = 0

    # Normalize to -1 to +1
    normalized = np.clip(avg_score / 5, -1, 1)

    details = {
        'count': len(rows) + len(general),
        'raw_score': total_score,
        'normalized': normalized,
        'headlines': [(r[1], r[0]) for r in rows[:5]],
    }

    return normalized, details

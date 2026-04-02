"""
MT5 Account Configuration
==========================
Shared config loaded by all modules. Settings stored in knowledge.db.
Edit via dashboard /settings?tab=account or change defaults here.
"""

import sqlite3
import os

DB_PATH = r"C:\claude\knowledge.db"

# Defaults (used if no DB settings exist)
DEFAULTS = {
    'mt5_path': r"C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe",
    'mt5_login': '52745525',
    'mt5_password': '!Bm$Yy3yXUdSVy',
    'mt5_server': 'ICMarketsSC-Demo',
}


def _ensure_table():
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS mt5_account (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    db.commit()
    db.close()


def get_account():
    """Get MT5 account settings. Returns dict with mt5_path, mt5_login, mt5_password, mt5_server."""
    _ensure_table()
    db = sqlite3.connect(DB_PATH)
    rows = db.execute("SELECT key, value FROM mt5_account").fetchall()
    db.close()
    settings = dict(rows)
    return {
        'mt5_path': settings.get('mt5_path', DEFAULTS['mt5_path']),
        'mt5_login': settings.get('mt5_login', DEFAULTS['mt5_login']),
        'mt5_password': settings.get('mt5_password', DEFAULTS['mt5_password']),
        'mt5_server': settings.get('mt5_server', DEFAULTS['mt5_server']),
    }


def save_account(mt5_path, mt5_login, mt5_password, mt5_server):
    """Save MT5 account settings to DB."""
    _ensure_table()
    db = sqlite3.connect(DB_PATH)
    for key, val in [('mt5_path', mt5_path), ('mt5_login', mt5_login),
                     ('mt5_password', mt5_password), ('mt5_server', mt5_server)]:
        db.execute("INSERT OR REPLACE INTO mt5_account (key, value) VALUES (?, ?)", (key, val))
    db.commit()
    db.close()

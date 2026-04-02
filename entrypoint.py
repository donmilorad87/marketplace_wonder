"""
Entrypoint — Starts the dashboard web server
==============================================
In Docker: python entrypoint.py
Starts the web dashboard on port 8050

Pages:
  http://localhost:8050/          — Home
  http://localhost:8050/signals   — Scan Signal Details
  http://localhost:8050/rankings  — Rankings by Round
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from dashboard import start_dashboard

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8050))
    print(f"Starting Trading Dashboard on port {port}...")
    print(f"  http://localhost:{port}/")
    print(f"  http://localhost:{port}/signals")
    print(f"  http://localhost:{port}/rankings")
    start_dashboard(port=port)

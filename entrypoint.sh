#!/bin/bash
# Entrypoint for Docker container
# Starts the web dashboard

echo "==================================="
echo " Trading Bot Dashboard"
echo " http://localhost:8050/"
echo " http://localhost:8050/signals"
echo " http://localhost:8050/rankings"
echo "==================================="

cd /app
python entrypoint.py

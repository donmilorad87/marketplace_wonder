FROM python:3.12-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY *.py ./
COPY *.txt ./
COPY *.md ./

# Create directories
RUN mkdir -p /app/models /app/history /app/charts

# Expose dashboard port
EXPOSE 8050

# Default: run dashboard
CMD ["python", "entrypoint.py"]

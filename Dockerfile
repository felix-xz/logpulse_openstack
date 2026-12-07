# LogPulse - Streamlit dashboard + 5-agent pipeline
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

# Run the pipeline only if its outputs are missing (it downloads the dataset itself if data/raw is empty),
# then start the dashboard.
CMD ["sh", "-c", "[ -f data/processed/predictions.parquet ] || python pipeline.py; exec streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]

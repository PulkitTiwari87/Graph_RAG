FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[docs]" \
    && useradd --system app && mkdir /data && chown app /data
USER app
ENV GRAPHRAG_DATA_DIR=/data GRAPHRAG_API_HOST=0.0.0.0
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "graphrag", "serve"]

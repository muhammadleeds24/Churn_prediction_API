# ---- build stage: install dependencies and train the model inside the image ----
FROM python:3.12-slim AS build
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
ENV PYTHONPATH=/install/lib/python3.12/site-packages:/app/src
COPY src/ src/
COPY data/raw/ data/raw/
RUN PYTHONPATH=$PYTHONPATH python -m churn_api.train --no-track

# ---- runtime stage: slim image with only what the API needs ----
FROM python:3.12-slim
RUN useradd --create-home appuser
WORKDIR /app
COPY --from=build /install /usr/local
COPY --from=build /app/src src/
COPY --from=build /app/models models/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PORT=8000
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn churn_api.app:app --host 0.0.0.0 --port ${PORT}"]

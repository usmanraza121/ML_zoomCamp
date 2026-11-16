FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=9696
WORKDIR /app

COPY requirements-runtime-lock.txt .
RUN pip install --no-cache-dir -r requirements-runtime-lock.txt

COPY common.py predict.py serve.py ./
# Train locally first. Missing model artifacts intentionally make the build fail.
COPY artifacts/model.joblib ./artifacts/model.joblib

EXPOSE 9696
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '9696') + '/health', timeout=3)"
CMD ["python", "serve.py"]

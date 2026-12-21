FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000
COPY requirements-core.txt .
RUN pip install --no-cache-dir -r requirements-core.txt
COPY drowsiness_core ./drowsiness_core
USER nobody
EXPOSE 8000
CMD ["python", "-m", "drowsiness_core.api"]

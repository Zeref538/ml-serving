FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fetch_models.py models.lock ./
RUN python fetch_models.py
COPY app.py model.py features.py drift.py reference.json ./
RUN useradd api
USER api
# one worker: the models take most of the 512 MB a free server has
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]

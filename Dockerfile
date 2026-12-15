FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src ./src
COPY scripts ./scripts
COPY db ./db
COPY models ./models
COPY data/sample ./data/sample
ENV PYTHONPATH=/app/src PM_STORE=postgres
ARG GIT_SHA=dev
ENV GIT_SHA=$GIT_SHA
EXPOSE 8000
CMD ["uvicorn", "pm.api:app", "--host", "0.0.0.0", "--port", "8000"]

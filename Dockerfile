FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY app.py ./
COPY assets ./assets
COPY configs ./configs
COPY models ./models
COPY examples ./examples

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps .

ENV PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["python", "app.py"]

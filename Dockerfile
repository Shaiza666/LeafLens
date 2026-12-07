FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels for PyTorch keep the image a few GB smaller than the default CUDA build.
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

COPY app.py ./
COPY assets ./assets
COPY configs ./configs
COPY models ./models
COPY examples ./examples

ENV PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860 8000

# Gradio UI by default. For the API: docker run -p 8000:8000 leaflens uvicorn leaflens.api:app --host 0.0.0.0 --port 8000
CMD ["python", "app.py"]

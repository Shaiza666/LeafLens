.PHONY: install lint test train app api export docker

install:
	pip install -r requirements.txt
	pip install -e ".[dev]"

lint:
	ruff check src tests app.py

test:
	pytest

train:
	leaflens train --config configs/mobilenetv3_small.yaml
	leaflens train --config configs/efficientnet_b0.yaml

app:
	python app.py

api:
	uvicorn leaflens.api:app --host 0.0.0.0 --port 8000

export:
	leaflens export --checkpoint models/leaflens.pt --output models/leaflens.onnx

docker:
	docker build -t leaflens .

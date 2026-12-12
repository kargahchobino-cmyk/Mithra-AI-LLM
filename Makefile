.PHONY: help install train train-fast fetch chat web test lint bench clean

help:
	@echo "make install     create .venv and install deps"
	@echo "make fetch       download the latest trained model from Releases"
	@echo "make train       train locally (4000 steps)"
	@echo "make train-fast  smoke-train a tiny model (100 steps)"
	@echo "make chat        terminal chat"
	@echo "make web         web UI on :8000"
	@echo "make test        run the test suite"
	@echo "make bench       benchmark the engine"

install:
	python3 -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -r requirements.txt

fetch:
	./scripts/fetch_model.sh

train:
	.venv/bin/python train.py --steps 4000

train-fast:
	.venv/bin/python train.py --tiny --steps 100

chat:
	.venv/bin/python chat.py

web:
	.venv/bin/python app.py

test:
	.venv/bin/python -m pytest -q tests

bench:
	.venv/bin/python bench.py

clean:
	rm -rf checkpoints __pycache__ mithra/__pycache__ tests/__pycache__ .pytest_cache

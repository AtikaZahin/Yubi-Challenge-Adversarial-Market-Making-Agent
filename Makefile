.PHONY: install test run sample stress tournament docker-build docker-run

install:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

run: sample

sample:
	python -m src.main --mode sample --seed 7

stress:
	python -m src.main --mode stress --seed 7

tournament:
	python -m src.main --mode tournament --seed 7

docker-build:
	docker build -t yubi-mm .

docker-run:
	docker run --rm yubi-mm

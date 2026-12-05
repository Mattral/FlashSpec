.PHONY: lint format test test-gpu test-chaos bench bench-quick bench-cpu docs docs-serve \
        paper docker-build docker-test clean

lint:
	ruff check flashspec benchmarks tests scripts gpu_runs
	ruff format --check flashspec benchmarks tests scripts gpu_runs
	lint-imports

typecheck:
	mypy --strict flashspec

format:
	ruff format flashspec benchmarks tests scripts gpu_runs

test:
	pytest tests/unit tests/integration -x --cov=flashspec --cov-report=term-missing

test-gpu:
	pytest tests/ -m gpu -x --cov=flashspec

test-chaos:
	pytest tests/chaos -x --no-cov

bench:
	python benchmarks/run_all.py --config benchmarks/configs/
	python benchmarks/benchmark_kernels.py --output benchmarks/results/

bench-quick:
	python benchmarks/run_all.py --config benchmarks/configs/ --toy
	python benchmarks/benchmark_kernels.py --toy

bench-cpu:
	python benchmarks/bench_residual.py
	python scripts/demo_bandit_mixed.py
	python benchmarks/run_all.py --config benchmarks/configs/tiny_cpu.yaml

docs:
	mkdocs build

docs-serve:
	mkdocs serve

paper:
	cd paper && make

docker-build:
	docker build -t flashspec:latest .

docker-test:
	docker run flashspec:latest make test

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage htmlcov dist build *.egg-info
	find . -name "*.pyc" -delete

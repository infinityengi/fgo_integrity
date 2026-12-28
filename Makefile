.PHONY: sync verify-host demo assets docs docker-build clean

sync:
	uv sync --extra dev --extra viz --extra data --extra docs

verify-host:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
	uv run --no-sync mypy
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --no-sync pytest -q

demo:
	uv run --no-sync python -m fgo_integrity.cli smoke

assets:
	uv run --no-sync python scripts/generate_portfolio_assets.py

docs:
	uv run --no-sync zensical build --strict

docker-build:
	docker build -t fgo_integrity:dev -f docker/Dockerfile .

clean:
	rm -rf site .pytest_cache .mypy_cache .ruff_cache

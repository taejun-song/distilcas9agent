.PHONY: lint format typecheck check all

lint:
	ruff check src/distilcas9/

format:
	black --check src/distilcas9/

typecheck:
	pyright src/distilcas9/

check: lint format typecheck
	@echo "All quality gates passed."

fix:
	ruff check --fix src/distilcas9/
	black src/distilcas9/

all: check

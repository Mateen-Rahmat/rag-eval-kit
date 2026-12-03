.PHONY: setup lint test db eval eval-pg demo serve clean

setup:
	pip install -e ".[dev,pg,ui]"

lint:
	ruff check .
	ruff format --check .

test:
	AEH_PROVIDER=mock pytest -q

db:
	docker compose up -d --wait

# Compare both chunking strategies on the 30 labelled questions (in-memory store).
eval:
	AEH_PROVIDER=mock rek eval --out runs/eval.json

# Same evaluation against Postgres + pgvector (run `make db` first).
eval-pg:
	AEH_PROVIDER=mock REK_PG_DSN=postgresql://rek:rek@localhost:5432/rek rek --store pg eval --out runs/eval-pg.json

demo:
	AEH_PROVIDER=mock rek ask "How long is the warranty on an espresso machine?"
	AEH_PROVIDER=mock rek ask "Can I use two promo codes on one order?" --strategy fixed

serve:
	AEH_PROVIDER=mock rek serve

clean:
	rm -rf runs .pytest_cache .ruff_cache

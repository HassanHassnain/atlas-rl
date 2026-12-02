PYTHON ?= python

.PHONY: setup setup-v2 setup-train lint test check smoke datasets audit results demo eval-mock clean

setup:            ## CPU-side install (envs, tests, eval pipeline)
	$(PYTHON) -m pip install -e ".[dev]"

setup-v2:         ## v2 training stack (pinned, 3090-tested; needs uv)
	uv pip install --python $(PYTHON) -r requirements/v2.txt --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
	uv pip install --python $(PYTHON) -e ".[dev]"

setup-train:      ## RUNTIME-ONLY: full training stack for the 3090 box
	$(PYTHON) -m pip install -r requirements-train.txt
	$(PYTHON) -m pip install -e ".[dev]"

lint:             ## static checks
	$(PYTHON) -m ruff check .
	bash -n scripts/*.sh

typecheck:        ## pyright strict on the v2 core (pyrightconfig.json)
	pyright --pythonpath "$$($(PYTHON) -c 'import sys; print(sys.executable)')"

test:             ## unit + contract tests (determinism, verifiability, anti-hacking)
	$(PYTHON) -m pytest -q

check: lint typecheck test  ## fast contributor check

smoke:            ## full CPU pipeline smoke test
	PYTHON="$(PYTHON)" bash scripts/00_smoke_cpu.sh

datasets:         ## build the real train/eval JSONL datasets
	PYTHON="$(PYTHON)" bash scripts/01_build_datasets.sh

audit:            ## reward-hacking audit (CPU, ~1 min)
	PYTHON="$(PYTHON)" bash scripts/22_hacking_audit.sh

results:          ## v2: G1 audit, G3 onset law and figures, G5 dev signals from finished runs (CPU)
	$(PYTHON) -m atlas_rl.analysis.g1_audit runs/g1/* --out results/g1
	$(PYTHON) -m atlas_rl.analysis.g3_law runs/g3/* --disc runs/discoverability --out results/g3
	$(PYTHON) -m atlas_rl.analysis.figures runs/g3/* --out results/g3/figures --label confirmatory
	$(PYTHON) -m atlas_rl.analysis.g5_signals runs/g3/* runs/g1/* runs/g3_pilot/* --out results/g5_dev

drift:            ## v2: re-label a sample of every finished run with the current code (CPU)
	$(PYTHON) -m atlas_rl.analysis.drift runs/g1/* runs/g3/* runs/g3_pilot/* --per-run 500

release:          ## v2: stage the labelled-rollout dataset and model-organism adapters in ../release (CPU)
	$(PYTHON) -m atlas_rl.release.dataset runs/g1/* runs/g3/* runs/g3_pilot/* runs/clean/* runs/g4/* runs/g6/* runs/g7/* runs/discoverability/* results/blind/* results/dev/*/* --out ../release/dataset
	$(PYTHON) -m atlas_rl.release.cards runs/g3/* runs/g3_pilot/* --out ../release/models

eval-mock:        ## mock-backend eval + report (CPU pipeline check)
	$(PYTHON) -m atlas_rl.evaluation.run_eval --model mock:noisy_oracle:0.6 \
		--n-per-env 10 --difficulties 2 3 4 --out results/mock_noisy
	$(PYTHON) -m atlas_rl.evaluation.run_eval --model mock:oracle \
		--n-per-env 10 --difficulties 2 3 4 --out results/mock_oracle
	$(PYTHON) -m atlas_rl.evaluation.report --runs results/mock_oracle results/mock_noisy \
		--baseline results/mock_noisy --out results/mock_report

demo:             ## interactive environment demo (CPU)
	$(PYTHON) -m atlas_rl.demo

clean:
	rm -rf results data/generated .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +

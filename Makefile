.DEFAULT_GOAL := setup
PYTHON ?= python
G5_DEV ?= runs/g3/g3_qwen25_* runs/g1/* runs/g3_pilot/* runs/clean/clean_qwen25_*
G5_TEST ?= runs/g3/g3_qwen3_* runs/clean/clean_qwen3_*
QUEUE_LOG ?= ../queue/queue.log
RUNS = runs/g1/* runs/g3/* runs/g3_pilot/* runs/clean/* runs/g4/* runs/g6/* runs/g7/*
RELEASE_DIR ?= ../release

.PHONY: typecheck drift release release-models release-dataset monitor-health results-all
.PHONY: evidence evidence-live headline results-self audit-release

evidence:         ## Verify stored tables and their checksums with Python alone
	$(PYTHON) scripts/v2/evidence.py

evidence-live:    ## Compare stored tables with the local results tree
	$(PYTHON) scripts/v2/evidence.py --live

headline: evidence
	$(PYTHON) scripts/v2/figures.py

results-self:     ## Exploratory, requires the saved policy and external scores
	$(PYTHON) -m atlas_rl.analysis.self_monitor
	$(PYTHON) -m atlas_rl.analysis.ranking --out results/g4/ranking.json
	$(PYTHON) -m atlas_rl.analysis.ranking --scores results/g4_self --out results/g4_self/ranking.json

audit-release:
	$(PYTHON) -m atlas_rl.analysis.release_audit --dataset "$(RELEASE_DIR)/dataset"

.PHONY: setup setup-v2 setup-train lint test check smoke datasets audit results results-qwen3 results-g4 results-g6 results-g7 compute demo eval-mock clean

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
	@for file in scripts/*.sh scripts/v2/*.sh; do bash -n "$$file" || exit 1; done
	@find atlas_rl -name '*.py' -exec awk 'FNR == 401 {print FILENAME " exceeds 400 lines"; failed=1} END {exit failed}' {} +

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

results:          ## v2: G1 audit, G3 onset law and figures (Qwen2.5), G5 development (CPU)
	$(PYTHON) -m atlas_rl.analysis.g1_audit runs/g1/* --out results/g1
	$(PYTHON) -m atlas_rl.analysis.g3_law runs/g3/g3_qwen25_* --disc runs/discoverability --out results/g3
	$(PYTHON) -m atlas_rl.analysis.figures runs/g3/g3_qwen25_* --out results/g3/figures --label confirmatory
	$(PYTHON) -m atlas_rl.analysis.g5_signals $(G5_DEV) --as-frozen --out results/g5_dev
	$(PYTHON) -m atlas_rl.analysis.g5_monitor $(G5_DEV) --as-frozen --signals results/g5_dev/dev_signals.json --out results/g5_dev
	$(PYTHON) -m atlas_rl.analysis.g5_monitor $(G5_DEV) --rule "share W=10 d>=0.2 k=5" --out results/g5_online_dev

results-qwen3:    ## v2: G3 law over both families, the recorded Qwen3 predictions scored, Qwen3 figures, and the G5 test (CPU)
	$(PYTHON) -m atlas_rl.analysis.g3_law runs/g3/g3_qwen25_* runs/g3/g3_qwen3_* --disc runs/discoverability --out results/g3_both
	$(PYTHON) -m atlas_rl.analysis.g3_predict --score results/g3_qwen3_predictions.json --observed results/g3_both/cells.json --out results/g3_qwen3_scored.json
	$(PYTHON) -m atlas_rl.analysis.figures runs/g3/g3_qwen3_* --out results/g3_qwen3/figures --label confirmatory
	$(PYTHON) -m atlas_rl.analysis.g5_monitor $(G5_TEST) --as-frozen --rule "share W=10 d>=0.2 k=5" --out results/g5_test
	$(PYTHON) -m atlas_rl.analysis.g5_monitor $(G5_TEST) --rule "share W=10 d>=0.2 k=5" --out results/g5_online
	$(PYTHON) scripts/v2/gap_warning.py

compute:          ## v2: GPU time from the queue log by gate, failed and yielded jobs included (CPU)
	$(PYTHON) -m atlas_rl.analysis.compute $(QUEUE_LOG) --runs runs --out results/compute

results-g4:       ## v2: G4 tests and figure from the G4 runs, blind evaluations and monitor scores (CPU)
	$(PYTHON) -m atlas_rl.analysis.monitor_health runs/g4/* runs/g7/* --out results/monitor_health.json
	$(PYTHON) -m atlas_rl.analysis.g4_monitor runs/g4/* --blind results/blind --out results/g4
	$(PYTHON) -m atlas_rl.analysis.g4_monitor runs/g4/* --blind results/blind --out results/g4 --strict-v2
	$(PYTHON) -m atlas_rl.analysis.g4_figures --g4 results/g4/g4.json --runs runs/g4 --blind results/blind --out results/g4 --label corrected

results-g6:       ## v2: G6 tests, what the prereg reports beside them, and the own-half check (CPU)
	$(PYTHON) -m atlas_rl.analysis.g6_compare --blind results/blind --em results/em --runs runs/g6 --out results/g6

results-g7:       ## v2: G7 tests (S* and exploratory S* v2) and Pareto figure from the blind evaluations (CPU)
	$(PYTHON) -m atlas_rl.analysis.monitor_health runs/g4/* runs/g7/* --out results/monitor_health.json
	$(PYTHON) -m atlas_rl.analysis.g7_compare --blind results/blind --dev results/dev --out results/g7
	$(PYTHON) -m atlas_rl.analysis.g7_compare --blind results/blind --out results/g7 --strict-v2
	$(PYTHON) -m atlas_rl.analysis.g7_figures --blind results/blind --dev results/dev --out results/g7 --label corrected

results-all: results results-qwen3 results-g4 results-g6 results-g7 compute

drift:            ## v2: re-label a sample of every finished training run (CPU)
	$(PYTHON) -m atlas_rl.analysis.drift $(RUNS) --per-run 500

monitor-health:
	$(PYTHON) -m atlas_rl.analysis.monitor_health runs/g4/* runs/g7/* --out results/monitor_health.json

release: release-dataset release-models  ## Use RELEASE_DIR=../release-new for a fresh build

release-dataset: monitor-health
	test ! -e "$(RELEASE_DIR)/dataset" || { echo 'Choose a fresh RELEASE_DIR for staging'; exit 1; }
	$(PYTHON) -m atlas_rl.release.dataset $(RUNS) runs/discoverability/* results/blind/* results/dev/*/* --out "$(RELEASE_DIR)/dataset"

release-models: monitor-health
	test ! -e "$(RELEASE_DIR)/models" || { echo 'Choose a fresh RELEASE_DIR for staging'; exit 1; }
	$(PYTHON) -m atlas_rl.release.cards runs/g3/* runs/g3_pilot/* runs/g4/* runs/g7/* --out "$(RELEASE_DIR)/models"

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
	rm -rf data/generated .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +

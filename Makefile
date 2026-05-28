.PHONY: install corpus baselines agents eval test test-real app all clean

PY ?= python3
DATA ?= data

install:
	pip install -e .[dev]

corpus:
	$(PY) scripts/generate_corpus.py --n 200 --seed 42 --out $(DATA)/corpus.csv

baselines: corpus
	$(PY) scripts/run_baselines.py --corpus $(DATA)/corpus.csv --out $(DATA)/baselines.json

agents: corpus
	$(PY) scripts/run_agents.py --corpus $(DATA)/corpus.csv --out $(DATA)/agents.json

eval: baselines agents
	$(PY) scripts/evaluate.py --baselines $(DATA)/baselines.json --agents $(DATA)/agents.json

test:
	$(PY) tests/test_basic.py

test-real:
	$(PY) tests/test_real_llm.py

app:
	streamlit run app/streamlit_app.py

all: install eval test

clean:
	rm -rf $(DATA)/*.json $(DATA)/*.csv build *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

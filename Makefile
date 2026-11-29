.PHONY: setup data profile features-name features-record features test evaluate-dry evaluate figures all clean

setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:
	python scripts/01_parse.py

profile:
	python scripts/02_profile.py

features-name:
	python scripts/03a_name_features.py

features-record:
	python scripts/03b_record_features.py

features: features-name features-record

test:
	pytest -q

evaluate-dry:
	python scripts/04_evaluate.py --dry-run

evaluate:
	python scripts/04_evaluate.py

figures:
	python scripts/05_poster_figures.py

all: data profile test

clean:
	rm -f data/interim/*.parquet data/processed/*.parquet

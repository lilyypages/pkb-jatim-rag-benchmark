.PHONY: help test run-b0-b6 run-ablations run-repeatability api

help:
	@echo "Targets:"
	@echo "  test              - Jalankan seluruh unit test (pytest)"
	@echo "  run-b0-b6         - Jalankan benchmark sistem B0-B6"
	@echo "  run-ablations     - Jalankan eksperimen ablasi A1-A7"
	@echo "  run-repeatability - Jalankan pengujian repeatability"
	@echo "  api               - Jalankan FastAPI server"

test:
	pytest -q

run-b0-b6:
	python experiments/run_b0_to_b6.py

run-ablations:
	python experiments/run_ablations.py

run-repeatability:
	python experiments/run_repeatability.py

api:
	uvicorn app.api.main:app --reload
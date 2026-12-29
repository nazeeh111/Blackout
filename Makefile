PYTHON ?= python3
NODE ?= node

.PHONY: test verify portable mac paper research source formal
test:
	$(PYTHON) -B -m unittest discover -v -s tests
	$(NODE) --test tests/web.cjs
	NODE="$(NODE)" $(PYTHON) -B -m tools.interop

verify:
	$(PYTHON) -B verify.py results/*.witness.json
	$(PYTHON) -B verify_lab.py
	$(PYTHON) -B verify_extensions.py
	$(PYTHON) -B verify_learning.py
	$(PYTHON) -B verify_memory.py
	$(PYTHON) -B verify_online.py
	$(PYTHON) -B verify_noise.py
	$(PYTHON) -B verify_design.py
	$(PYTHON) -B verify_windows.py
	$(PYTHON) -B verify_instruments.py
	$(PYTHON) -B verify_circuits.py
	$(PYTHON) -B -m tools.integrity

portable:
	$(PYTHON) -B -m tools.records
	$(PYTHON) -B -m tools.bundle

mac: portable
	bash native/build.sh

paper:
	$(PYTHON) -B -m tools.paper

research:
	@set -e; for experiment in discover boundary dense dense_family timegraph memory physical_search pulses pulse_certificates contrarian identification holdout transfer_hardware expedition dispatch inference envelope operations hardware online recency instruments clock_design windows; do \
		echo "== $$experiment =="; $(PYTHON) -B -m experiments.$$experiment; \
	done
	$(PYTHON) -B -m tools.records

source:
	$(PYTHON) -B -m tools.source

formal:
	bash formal/check.sh

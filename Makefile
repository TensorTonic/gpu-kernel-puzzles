PYTHON ?= python3

.PHONY: check cuda triton list selftest clean

check:
	$(PYTHON) check.py

cuda:
	$(PYTHON) check.py cuda

triton:
	$(PYTHON) check.py triton

list:
	$(PYTHON) check.py list

selftest:
	$(PYTHON) check.py --solutions

clean:
	rm -rf .build

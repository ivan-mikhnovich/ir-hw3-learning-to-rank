PYTHON ?= python3
ARCHIVE := hw3_Mikhnovich.zip
FILES := README.md solution.py requirements.txt

.PHONY: archive
archive:
	$(PYTHON) -m zipfile -c $(ARCHIVE) $(FILES)

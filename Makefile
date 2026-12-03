CC      ?= gcc
PYTHON  ?= python3
OPENMP  ?= 1

BIN_DIR := bin
SRC_DIR := src
TST_DIR := tests
SCR_DIR := scripts

CFLAGS_HOT  := -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -I$(SRC_DIR)
CFLAGS_ENC  := -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -I$(SRC_DIR)
CFLAGS_ASAN := -O2 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror \
               -fsanitize=address,undefined -fno-sanitize-recover=all \
               -fno-omit-frame-pointer -I$(SRC_DIR)

ifeq ($(OPENMP),1)
CFLAGS_DB   := -O3 -march=native -mpopcnt -fopenmp -std=c99 -Wall -Wextra -Werror -I$(SRC_DIR)
else
CFLAGS_DB   := -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -Wno-unknown-pragmas -I$(SRC_DIR)
endif

ENGINES := $(BIN_DIR)/bytefold_search \
           $(BIN_DIR)/bytefold_mw_search \
           $(BIN_DIR)/bytefold_cascade_search \
           $(BIN_DIR)/bytefold_encode_query \
           $(BIN_DIR)/bytefold_encode_db

TESTS   := $(BIN_DIR)/test_biobit_diff \
           $(BIN_DIR)/test_biobit_mw_diff \
           $(BIN_DIR)/test_biobit_cascade_diff

.PHONY: all test audit figures clean

all: $(ENGINES)

$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

$(BIN_DIR)/bytefold_search: $(SRC_DIR)/biobit_search.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_HOT) $< -o $@

$(BIN_DIR)/bytefold_mw_search: $(SRC_DIR)/biobit_mw_search.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_HOT) $< -o $@

$(BIN_DIR)/bytefold_cascade_search: $(SRC_DIR)/biobit_cascade_search.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_HOT) $< -o $@

$(BIN_DIR)/bytefold_encode_query: $(SRC_DIR)/biobit_encode_query.c | $(BIN_DIR)
	$(CC) $(CFLAGS_ENC) $< -o $@ -lm

$(BIN_DIR)/bytefold_encode_db: $(SRC_DIR)/biobit_encode_db.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_DB) $< -o $@ -lm

$(BIN_DIR)/test_biobit_diff: $(TST_DIR)/test_biobit_diff.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_ASAN) $< -o $@

$(BIN_DIR)/test_biobit_mw_diff: $(TST_DIR)/test_biobit_mw_diff.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_ASAN) $< -o $@

$(BIN_DIR)/test_biobit_cascade_diff: $(TST_DIR)/test_biobit_cascade_diff.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_ASAN) $< -o $@

test: $(TESTS)
	@echo "=== [1/4] Core Bit-Serial Differential Tests (ASan + UBSan) ==="
	./$(BIN_DIR)/test_biobit_diff
	@echo "=== [2/4] Multi-Window Differential Tests (ASan + UBSan) ==="
	./$(BIN_DIR)/test_biobit_mw_diff
	@echo "=== [3/4] MSB Cascade Differential Tests (ASan + UBSan) ==="
	./$(BIN_DIR)/test_biobit_cascade_diff
	@echo "=== [4/4] Frozen Evaluator Unit Tests ==="
	$(PYTHON) $(SCR_DIR)/eval_prefilter.py --run-tests
	@echo "[ALL TESTS PASSED]"

audit: $(BIN_DIR)/bytefold_search $(BIN_DIR)/bytefold_mw_search $(BIN_DIR)/bytefold_cascade_search
	@echo "=== ISA Zero-Multiplication Disassembly Audit (objdump -d) ==="
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_1x1
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_2x2
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_4x2
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_general
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_search_one_query
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_search_all_vs_all
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_mw_search biobit_mw_pair_score
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_mw_search biobit_mw_search_one_query
	$(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_cascade_search biobit_cascade_search_one_query
	@echo "[ALL ISA AUDITS PASSED: 0 MULTIPLY INSTRUCTIONS]"

figures:
	$(PYTHON) $(SCR_DIR)/make_figures.py --results-dir results --out-dir figures

clean:
	rm -rf $(BIN_DIR)

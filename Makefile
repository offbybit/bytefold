CC      ?= gcc
PYTHON  ?= python3
OPENMP  ?= 1

BIN_DIR := bin
SRC_DIR := src
TST_DIR := tests
SCR_DIR := scripts

ARCH_FLAGS  ?= -march=native -mpopcnt

CFLAGS_BASE := -std=c99 -D_FILE_OFFSET_BITS=64 \
               -Wall -Wextra -Wconversion -Wsign-conversion -Werror \
               -I$(SRC_DIR)

CFLAGS_HOT  := -O3 $(ARCH_FLAGS) $(CFLAGS_BASE)
CFLAGS_ENC  := -O3 $(ARCH_FLAGS) $(CFLAGS_BASE)
CFLAGS_ASAN := -O2 $(ARCH_FLAGS) $(CFLAGS_BASE) \
               -fsanitize=address,undefined -fno-sanitize-recover=all \
               -fno-omit-frame-pointer

ifeq ($(OPENMP),1)
OMP_FLAGS := -fopenmp
else
OMP_FLAGS := -Wno-unknown-pragmas
endif

CFLAGS_OMP_HOT  := $(CFLAGS_HOT) $(OMP_FLAGS)
CFLAGS_OMP_DB   := $(CFLAGS_ENC) $(OMP_FLAGS)
CFLAGS_OMP_ASAN := $(CFLAGS_ASAN) $(OMP_FLAGS)

COMMON_HDRS := $(SRC_DIR)/biobit_core.h $(SRC_DIR)/bytefold_format.h

ENGINES := $(BIN_DIR)/bytefold_search \
           $(BIN_DIR)/bytefold_mw_search \
           $(BIN_DIR)/bytefold_cascade_search \
           $(BIN_DIR)/bytefold_encode_query \
           $(BIN_DIR)/bytefold_encode_db

TESTS   := $(BIN_DIR)/test_biobit_diff \
           $(BIN_DIR)/test_biobit_mw_diff \
           $(BIN_DIR)/test_biobit_cascade_diff

ASAN_SCALE_BINS := $(BIN_DIR)/bytefold_encode_db_asan \
                   $(BIN_DIR)/bytefold_cascade_search_asan

.PHONY: all test test_scale audit figures clean

all: $(ENGINES)

$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

$(BIN_DIR)/bytefold_search: $(SRC_DIR)/biobit_search.c $(COMMON_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS_HOT) $< -o $@

$(BIN_DIR)/bytefold_mw_search: $(SRC_DIR)/biobit_mw_search.c $(COMMON_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS_HOT) $< -o $@

$(BIN_DIR)/bytefold_cascade_search: $(SRC_DIR)/biobit_cascade_search.c $(COMMON_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS_OMP_HOT) $< -o $@

$(BIN_DIR)/bytefold_encode_query: $(SRC_DIR)/biobit_encode_query.c | $(BIN_DIR)
	$(CC) $(CFLAGS_ENC) $< -o $@ -lm

$(BIN_DIR)/bytefold_encode_db: $(SRC_DIR)/biobit_encode_db.c $(SRC_DIR)/foldseek_db.c $(SRC_DIR)/foldseek_db.h $(COMMON_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS_OMP_DB) $(SRC_DIR)/biobit_encode_db.c $(SRC_DIR)/foldseek_db.c -o $@ -lm

$(BIN_DIR)/bytefold_encode_db_asan: $(SRC_DIR)/biobit_encode_db.c $(SRC_DIR)/foldseek_db.c $(SRC_DIR)/foldseek_db.h $(COMMON_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS_OMP_ASAN) $(SRC_DIR)/biobit_encode_db.c $(SRC_DIR)/foldseek_db.c -o $@ -lm

$(BIN_DIR)/bytefold_cascade_search_asan: $(SRC_DIR)/biobit_cascade_search.c $(COMMON_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS_OMP_ASAN) $< -o $@

$(BIN_DIR)/test_biobit_diff: $(TST_DIR)/test_biobit_diff.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_ASAN) $< -o $@

$(BIN_DIR)/test_biobit_mw_diff: $(TST_DIR)/test_biobit_mw_diff.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_ASAN) $< -o $@

$(BIN_DIR)/test_biobit_cascade_diff: $(TST_DIR)/test_biobit_cascade_diff.c $(SRC_DIR)/biobit_core.h | $(BIN_DIR)
	$(CC) $(CFLAGS_ASAN) $< -o $@

test: all $(TESTS)
	@echo "=== [1/5] Core Bit-Serial Differential Tests (ASan + UBSan) ==="
	./$(BIN_DIR)/test_biobit_diff
	@echo "=== [2/5] Multi-Window Differential Tests (ASan + UBSan) ==="
	./$(BIN_DIR)/test_biobit_mw_diff
	@echo "=== [3/5] MSB Cascade Differential Tests (ASan + UBSan) ==="
	./$(BIN_DIR)/test_biobit_cascade_diff
	@echo "=== [4/5] Compiled Binary vs. Exact Scalar Oracle (default, --low-mem, --disable-csls) ==="
	$(PYTHON) $(TST_DIR)/test_binary_e2e_oracle.py
	@echo "=== [5/5] Frozen Evaluator Unit Tests ==="
	$(PYTHON) $(SCR_DIR)/eval_prefilter.py --run-tests
	@echo "[ALL TESTS PASSED]"

test_scale: all $(ASAN_SCALE_BINS)
	@bash $(SCR_DIR)/test_scale.sh
	@$(MAKE) audit

audit: $(BIN_DIR)/bytefold_search $(BIN_DIR)/bytefold_mw_search $(BIN_DIR)/bytefold_cascade_search
	@echo "=== ISA Zero-Multiplication Disassembly Audit (objdump -d) ==="
	bash $(SCR_DIR)/audit_isa.sh --self-test
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_1x1
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_2x2
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_4x2
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_score_general
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_search_one_query
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_search biobit_search_all_vs_all
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_mw_search biobit_mw_pair_score
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_mw_search biobit_mw_search_one_query
	bash $(SCR_DIR)/audit_isa.sh $(BIN_DIR)/bytefold_cascade_search biobit_cascade_search_one_query
	@echo "[ALL ISA AUDITS PASSED: 0 MULTIPLY INSTRUCTIONS]"

figures:
	$(PYTHON) $(SCR_DIR)/make_fig1_architecture.py
	$(PYTHON) $(SCR_DIR)/make_fig3_crossmodal_ann.py
	$(PYTHON) $(SCR_DIR)/make_fig4_boundaries_hubness.py
	$(PYTHON) $(SCR_DIR)/make_supp_tables_v14_multimodal.py
	$(PYTHON) $(SCR_DIR)/export_source_data.py

clean:
	rm -rf $(BIN_DIR)

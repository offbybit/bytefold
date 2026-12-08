#!/usr/bin/env bash
# Universal ISA disassembly audit script for ByteFold C99 hot loops.
# Verifies STRICT hardware-instruction invariants inside the target scoring
# function(s) AND any compiler-generated clones (.cold / .part.* / .isra.* / .constprop.*)
# via objdump -d:
#   1. MUL = 0 (zero integer, SIMD, FP multiply, FMA, or dot-product instructions)
#   2. FP  = 0 (zero x87 or SSE/AVX floating-point arithmetic, conversion, or compare instructions)
#   3. DIV = 0 (zero integer or floating-point division instructions)
#   4. Call allowlist (zero hidden calls to malloc/free/libm; only stack canary / memset / audited helpers)
#
# Usage:
#   ./audit_isa.sh --self-test
#   ./audit_isa.sh <binary_path> [symbol_name]

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <binary_path> [symbol_name]" >&2
    exit 2
fi

BIN_PATH="$1"
SYMBOL="${2:-}"

if [[ "$BIN_PATH" != "--self-test" && ! -f "$BIN_PATH" ]]; then
    echo "[AUDIT FAIL] Binary not found: $BIN_PATH" >&2
    exit 1
fi

if ! command -v objdump >/dev/null 2>&1; then
    echo "[AUDIT FAIL] objdump not found in PATH" >&2
    exit 1
fi

# 1. Multiply / FMA / dot-product mnemonics (integer, SIMD, x87, SSE/AVX)
MUL_MNEM_REGEX='^(i?mul[bwlq]?|mulx|f?imul[psl]?|fmul[psl]?|mul[sp][sd]|v?p?mul[a-z0-9]*|v?pmadd[a-z0-9]*|vpdp[a-z0-9]*|v?dp[ps][sd]|v?fn?m(add|sub)[a-z0-9]*)$'

# 2. Floating-point arithmetic, conversion, comparison, and x87 mnemonics
FP_MNEM_REGEX='^(v?(add|sub|sqrt|rsqrt|rcp|max|min|hadd|hsub|addsub|round|cmp|u?comi|cvt[a-z0-9]*|andn?|or|xor)[sp][sd]|v?cvt[a-z0-9]*(ps|pd|ss|sd|ph|sh)|f(add|sub|subr|ld|st|stp|com|comp|ucom|chs|abs|sqrt|sin|cos|yl2x|2xm1|scale|prem|rndint|ild|ist)[a-z0-9]*)$'

# 3. Integer and floating-point division mnemonics
DIV_MNEM_REGEX='^(i?div[bwlq]?|f?idiv[psl]?|fdivr?[psl]?|v?div[sp][sd])$'

# 4. Allowed direct call targets inside hot loops (stack guard, zeroing, audited internal helpers)
CALL_ALLOW_REGEX='^(__stack_chk_fail(@plt)?|memset(@plt)?|biobit_[a-zA-Z0-9_]+([.](cold|part|isra|constprop)[.0-9]*)?)$'

check_category() {
    local pat="$1"
    awk -F'\t' -v pat="$pat" '
        /^[[:space:]]*[0-9a-fA-F]+:/ && NF >= 3 {
            asm = $3
            sub(/^[[:space:]]+/, "", asm)
            split(asm, tok, /[[:space:]]+/)
            mnem = tolower(tok[1])
            if (mnem ~ pat) {
                print $0
            }
        }
    '
}

check_calls() {
    awk -F'\t' -v allow="$CALL_ALLOW_REGEX" '
        /^[[:space:]]*[0-9a-fA-F]+:/ && NF >= 3 {
            asm = $3
            sub(/^[[:space:]]+/, "", asm)
            split(asm, tok, /[[:space:]]+/)
            mnem = tolower(tok[1])
            if (mnem ~ /^call[q]?$/) {
                if (match(asm, /<[^>]+>/)) {
                    tgt = substr(asm, RSTART + 1, RLENGTH - 2)
                    if (tgt !~ allow) {
                        print $0
                    }
                } else {
                    # Indirect call inside hot loop is disallowed
                    print $0
                }
            }
        }
    '
}

if [[ "$1" == "--self-test" ]]; then
    SAMPLE=$'    2569:\t48 0f af ce          \timul   %rsi,%rcx\n    256c:\tc5 f9 f5 c1          \tvpmaddwd %xmm1,%xmm0,%xmm0\n    256e:\tf2 0f 58 c1          \taddsd  %xmm1,%xmm0\n    2570:\t48 f7 f9             \tidiv   %rcx\n    2573:\te8 00 00 00 00       \tcall   1050 <malloc@plt>\n    2578:\tf3 48 0f b8 c0       \tpopcnt %rax,%rax'
    M_N="$(printf '%s\n' "$SAMPLE" | check_category "$MUL_MNEM_REGEX" | grep -c . || true)"
    F_N="$(printf '%s\n' "$SAMPLE" | check_category "$FP_MNEM_REGEX" | grep -c . || true)"
    D_N="$(printf '%s\n' "$SAMPLE" | check_category "$DIV_MNEM_REGEX" | grep -c . || true)"
    C_N="$(printf '%s\n' "$SAMPLE" | check_calls | grep -c . || true)"
    if [[ "$M_N" -ne 2 || "$F_N" -ne 1 || "$D_N" -ne 1 || "$C_N" -ne 1 ]]; then
        echo "[SELF-TEST FAIL] expected MUL=2 FP=1 DIV=1 CALL=1, got MUL=$M_N FP=$F_N DIV=$D_N CALL=$C_N" >&2
        exit 1
    fi
    CLEAN_SAMPLE=$'    256d:\tf3 48 0f b8 c0       \tpopcnt %rax,%rax\n    2572:\t48 31 c8             \txor    %rcx,%rax\n    2575:\te8 00 00 00 00       \tcall   1040 <__stack_chk_fail@plt>'
    for pat in "$MUL_MNEM_REGEX" "$FP_MNEM_REGEX" "$DIV_MNEM_REGEX"; do
        if [[ -n "$(printf '%s\n' "$CLEAN_SAMPLE" | check_category "$pat" || true)" ]]; then
            echo "[SELF-TEST FAIL] false positive on clean popcnt/xor sample" >&2
            exit 1
        fi
    done
    if [[ -n "$(printf '%s\n' "$CLEAN_SAMPLE" | check_calls || true)" ]]; then
        echo "[SELF-TEST FAIL] false positive on allowlisted __stack_chk_fail call" >&2
        exit 1
    fi
    echo "[SELF-TEST PASS] audit_isa.sh detected synthetic MUL/FP/DIV/call violations and passed clean popcnt/xor"
    exit 0
fi

TMP_DISASM="$(mktemp)"
trap 'rm -f "$TMP_DISASM"' EXIT

if [[ -n "$SYMBOL" ]]; then
    # Disassemble primary symbol plus any compiler-generated clones (.cold, .part.*, .isra.*, .constprop.*)
    CLONES="$(objdump -t "$BIN_PATH" 2>/dev/null | awk -v sym="$SYMBOL" '
        {
            name = $NF
            if (name == sym || index(name, sym ".") == 1) {
                if (!seen[name]++) print name
            }
        }
    ')"
    if [[ -z "$CLONES" ]]; then
        CLONES="$SYMBOL"
    fi
    : > "$TMP_DISASM"
    FOUND_PRIMARY=0
    while IFS= read -r fn; do
        [[ -z "$fn" ]] && continue
        objdump -d --disassemble="$fn" "$BIN_PATH" >> "$TMP_DISASM"
        if grep -q "<${fn}>:" "$TMP_DISASM"; then
            if [[ "$fn" == "$SYMBOL" ]]; then
                FOUND_PRIMARY=1
            fi
        fi
    done <<< "$CLONES"
    if [[ "$FOUND_PRIMARY" -ne 1 ]]; then
        echo "[AUDIT FAIL] Symbol '${SYMBOL}' not found in ${BIN_PATH}" >&2
        exit 1
    fi
    CLONE_LIST="$(printf '%s' "$CLONES" | tr '\n' ',' | sed 's/,$//')"
    SCOPE_DESC="symbol '${SYMBOL}' (scanned: ${CLONE_LIST})"
else
    objdump -d "$BIN_PATH" > "$TMP_DISASM"
    SCOPE_DESC="entire binary"
fi

INST_LINES="$(grep -E '^[[:space:]]*[0-9a-fA-F]+:' "$TMP_DISASM" || true)"
TOTAL_INST="$(printf '%s\n' "$INST_LINES" | grep -c . || true)"
POPCNT_COUNT="$(printf '%s\n' "$INST_LINES" | awk -F'\t' 'NF>=3 { asm=$3; sub(/^[[:space:]]+/, "", asm); split(asm, t, /[[:space:]]+/); if (tolower(t[1]) ~ /^(v?popcnt[bwdq]?)$/) c++ } END { print c+0 }')"

MUL_VIOL="$(printf '%s\n' "$INST_LINES" | check_category "$MUL_MNEM_REGEX" || true)"
FP_VIOL="$(printf '%s\n' "$INST_LINES" | check_category "$FP_MNEM_REGEX" || true)"
DIV_VIOL="$(printf '%s\n' "$INST_LINES" | check_category "$DIV_MNEM_REGEX" || true)"
CALL_VIOL="$(printf '%s\n' "$INST_LINES" | check_calls || true)"

MUL_N="$(printf '%s\n' "$MUL_VIOL" | grep -c . || true)"
FP_N="$(printf '%s\n' "$FP_VIOL" | grep -c . || true)"
DIV_N="$(printf '%s\n' "$DIV_VIOL" | grep -c . || true)"
CALL_N="$(printf '%s\n' "$CALL_VIOL" | grep -c . || true)"

echo "========================================"
echo " ByteFold Strict ISA Disassembly Audit"
echo "========================================"
echo "Binary : $BIN_PATH"
echo "Scope  : $SCOPE_DESC"
echo "Total instructions : $TOTAL_INST"
echo "POPCNT instructions: $POPCNT_COUNT"
echo "Violations         : MUL=$MUL_N, FP=$FP_N, DIV=$DIV_N, DISALLOWED_CALL=$CALL_N"

if [[ "$TOTAL_INST" -le 0 ]]; then
    echo "[AUDIT FAIL] Disassembly yielded 0 instructions for $SCOPE_DESC in $BIN_PATH" >&2
    exit 1
fi

if [[ "$MUL_N" -gt 0 || "$FP_N" -gt 0 || "$DIV_N" -gt 0 || "$CALL_N" -gt 0 ]]; then
    echo "Status : FAIL"
    echo "----------------------------------------"
    [[ -n "$MUL_VIOL" ]] && { echo "[MUL violations]:"; printf '%s\n' "$MUL_VIOL" | head -n 20; }
    [[ -n "$FP_VIOL" ]] && { echo "[FP violations]:"; printf '%s\n' "$FP_VIOL" | head -n 20; }
    [[ -n "$DIV_VIOL" ]] && { echo "[DIV violations]:"; printf '%s\n' "$DIV_VIOL" | head -n 20; }
    [[ -n "$CALL_VIOL" ]] && { echo "[CALL violations]:"; printf '%s\n' "$CALL_VIOL" | head -n 20; }
    echo "========================================"
    exit 1
else
    echo "Status : PASS (MUL=0, FP=0, DIV=0, CALL_ALLOWLIST=OK)"
    echo "========================================"
    exit 0
fi

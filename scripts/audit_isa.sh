#!/usr/bin/env bash
# Universal ISA disassembly audit script for biobit C99 hot loops.
# Verifies zero multiplication / floating-point multiplication instructions
# inside the target scoring function(s) via objdump -d.
#
# Usage:
#   ./audit_isa.sh <binary_path> [symbol_name]
# Example:
#   ./audit_isa.sh exp01_3di/bin/biobit_v0 score_all_vs_all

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

# Forbidden mnemonics in integer bitwise / popcnt hot loops:
# - Integer/SIMD multiply & dot-product: mul, imul, mulx, fimul*, pmul*, vpmul*, pmadd*, vpmadd*, vpdp*, dpps, dppd, vdpps, vdppd
# - Floating-point multiply / FMA: fmul*, mulss, mulsd, mulps, mulpd, vmul*, vfmadd*, vfmsub*, vfnmadd*, vfnmsub*
FORBIDDEN_MNEM_REGEX='^(i?mul[bwlq]?|mulx|f?imul[psl]?|fmul[psl]?|mul[sp][sd]|v?p?mul[a-z0-9]*|v?pmadd[a-z0-9]*|vpdp[a-z0-9]*|v?dp[ps][sd]|v?fn?m(add|sub)[a-z0-9]*)$'

check_disasm_stream() {
    awk -F'\t' -v pat="$FORBIDDEN_MNEM_REGEX" '
        /^[[:space:]]*[0-9a-fA-F]+:/ && NF >= 3 {
            asm = $3
            sub(/^[[:space:]]+/, "", asm)
            n = split(asm, tok, /[[:space:]]+/)
            mnem = tolower(tok[1])
            if (mnem ~ pat) {
                print $0
            }
        }
    '
}

if [[ "$1" == "--self-test" ]]; then
    SAMPLE=$'    2569:\t48 0f af ce          \timul   %rsi,%rcx\n    256c:\tc5 f9 f5 c1          \tvpmaddwd %xmm1,%xmm0,%xmm0\n    256d:\tf3 48 0f b8 c0       \tpopcnt %rax,%rax'
    HIT="$(printf '%s\n' "$SAMPLE" | check_disasm_stream || true)"
    HIT_N="$(printf '%s\n' "$HIT" | grep -c . || true)"
    if [[ "$HIT_N" -ne 2 ]]; then
        echo "[SELF-TEST FAIL] audit_isa.sh expected 2 forbidden hits (imul + vpmaddwd), got $HIT_N" >&2
        exit 1
    fi
    CLEAN_SAMPLE=$'    256d:\tf3 48 0f b8 c0       \tpopcnt %rax,%rax\n    2572:\t48 31 c8             \txor    %rcx,%rax'
    CLEAN_HIT="$(printf '%s\n' "$CLEAN_SAMPLE" | check_disasm_stream || true)"
    if [[ -n "$CLEAN_HIT" ]]; then
        echo "[SELF-TEST FAIL] audit_isa.sh false-flagged clean popcnt/xor: $CLEAN_HIT" >&2
        exit 1
    fi
    echo "[SELF-TEST PASS] audit_isa.sh detected synthetic imul + vpmaddwd and passed clean popcnt/xor"
    exit 0
fi

TMP_DISASM="$(mktemp)"
trap 'rm -f "$TMP_DISASM"' EXIT

if [[ -n "$SYMBOL" ]]; then
    objdump -d --disassemble="$SYMBOL" "$BIN_PATH" > "$TMP_DISASM"
    if ! grep -q "<${SYMBOL}>:" "$TMP_DISASM"; then
        echo "[AUDIT FAIL] Symbol '${SYMBOL}' not found in ${BIN_PATH}" >&2
        exit 1
    fi
    SCOPE_DESC="symbol '${SYMBOL}'"
else
    objdump -d "$BIN_PATH" > "$TMP_DISASM"
    SCOPE_DESC="entire binary"
fi

# Extract only instruction lines (hex address + colon + bytes + mnemonic)
INST_LINES="$(grep -E '^[[:space:]]*[0-9a-fA-F]+:' "$TMP_DISASM" || true)"
TOTAL_INST="$(printf '%s\n' "$INST_LINES" | grep -c . || true)"
POPCNT_COUNT="$(printf '%s\n' "$INST_LINES" | awk -F'\t' 'NF>=3 { asm=$3; sub(/^[[:space:]]+/, "", asm); split(asm, t, /[[:space:]]+/); if (tolower(t[1]) ~ /^(v?popcnt[bwdq]?)$/) c++ } END { print c+0 }')"

# Check exact mnemonic column ($3 after second tab in objdump -d output)
VIOLATIONS="$(printf '%s\n' "$INST_LINES" | check_disasm_stream || true)"

echo "========================================"
echo " biobit ISA Disassembly Audit"
echo "========================================"
echo "Binary : $BIN_PATH"
echo "Scope  : $SCOPE_DESC"
echo "Total instructions : $TOTAL_INST"
echo "POPCNT instructions: $POPCNT_COUNT"

if [[ "$TOTAL_INST" -le 0 ]]; then
    echo "[AUDIT FAIL] Disassembly yielded 0 instructions for $SCOPE_DESC in $BIN_PATH" >&2
    exit 1
fi

if [[ -n "$VIOLATIONS" ]]; then
    VIOL_COUNT="$(printf '%s\n' "$VIOLATIONS" | grep -c .)"
    echo "Status : FAIL (${VIOL_COUNT} forbidden multiply/FP-mul instructions found)"
    echo "----------------------------------------"
    printf '%s\n' "$VIOLATIONS" | head -n 30
    echo "========================================"
    exit 1
else
    echo "Status : PASS (0 multiply / FP-mul instructions)"
    echo "========================================"
    exit 0
fi

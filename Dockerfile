# Portable x86_64 reproducibility container (runs on x86_64 Linux/Windows & Apple Silicon via Rosetta/QEMU)
FROM --platform=linux/amd64 gcc:13-bookworm

# Disable LeakSanitizer ptrace probe (blocked by default Docker seccomp without SYS_PTRACE)
ENV ASAN_OPTIONS=detect_leaks=0

RUN apt-get update && apt-get install -y --no-install-recommends \
        binutils python3 python3-numpy make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /bytefold
COPY Makefile LICENSE CITATION.cff README.md ./
COPY src ./src
COPY tests ./tests
COPY scripts/audit_isa.sh scripts/eval_prefilter.py scripts/test_scale.sh ./scripts/

RUN chmod +x scripts/*.sh \
    && make clean \
    && make ARCH_FLAGS="-msse4.2 -mpopcnt" all test audit

CMD ["make", "ARCH_FLAGS=-msse4.2 -mpopcnt", "test_scale"]

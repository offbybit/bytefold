#!/usr/bin/env python3
"""
Exact word-count, citation, and NCS compliance auditor for ByteFold manuscript.
"""

import re
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent / "paper"


def strip_latex(tex: str) -> str:
    # Remove comments (unescaped %)
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    # Remove equations (counted separately or ignored in prose word count)
    tex = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", tex, flags=re.S)
    # Remove citations & labels
    tex = re.sub(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{[^}]*\}", "", tex)
    tex = re.sub(r"\\label\{[^}]*\}", "", tex)
    tex = re.sub(r"\\ref\{[^}]*\}", "1", tex)
    tex = re.sub(r"\\url\{[^}]*\}", "URL", tex)
    # Expand custom macros
    tex = tex.replace(r"\ByteFold{}", "ByteFold").replace(r"\ByteFold", "ByteFold")
    tex = tex.replace(r"\Foldseek{}", "Foldseek").replace(r"\Foldseek", "Foldseek")
    tex = tex.replace(r"\AA{}", "A").replace(r"\AA", "A")
    # Unwrap \texorpdfstring{a}{b} -> b
    tex = re.sub(r"\\texorpdfstring\{[^}]*\}\{([^}]*)\}", r"\1", tex)
    # Unwrap common formatting commands keeping content
    for _ in range(4):
        tex = re.sub(r"\\(?:textbf|textit|emph|texttt|textsc|mathrm|text|section\*?|subsection\*?)\{([^{}]*)\}", r" \1 ", tex)
    # Remove remaining LaTeX commands
    tex = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", tex)
    # Remove braces, math markers, tildes
    tex = tex.replace("~", " ")
    tex = re.sub(r"[{}^_$\\]", " ", tex)
    # Collapse whitespace
    tex = re.sub(r"\s+", " ", tex).strip()
    return tex


def count_words(tex: str) -> int:
    clean = strip_latex(tex)
    # Standard academic word count: whitespace-separated tokens containing alphanumeric chars
    # Em-dashes split words if stuck together
    clean = clean.replace("—", " ").replace("---", " ")
    tokens = [t for t in clean.split() if re.search(r"[A-Za-z0-9]", t)]
    return len(tokens)


def main():
    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    bib_tex = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    # Extract Title
    m_title = re.search(r"\\title\{(.*?)\}\s*\n", main_tex, re.S)
    title_w = count_words(m_title.group(1)) if m_title else -1

    # Extract Abstract
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    abs_w = count_words(m_abs.group(1)) if m_abs else -1

    # Extract Main Text
    m_main = re.search(r"%WORDCOUNT_MAIN_START(.*?)%WORDCOUNT_MAIN_END", main_tex, re.S)
    main_txt = m_main.group(1) if m_main else ""
    main_w = count_words(main_txt)

    # Breakdown of Main Text
    m_intro = re.search(r"\\section\*\{Introduction\}(.*?)\\section\*\{Results\}", main_txt, re.S)
    m_res = re.search(r"\\section\*\{Results\}(.*?)\\section\*\{Discussion\}", main_txt, re.S)
    m_disc = re.search(r"\\section\*\{Discussion\}(.*)", main_txt, re.S)
    intro_w = count_words(m_intro.group(1)) if m_intro else 0
    res_w = count_words(m_res.group(1)) if m_res else 0
    disc_w = count_words(m_disc.group(1)) if m_disc else 0

    # Extract Methods
    m_meth = re.search(r"\\section\*\{Methods\}(.*?)\\section\*\{Data availability\}", main_tex, re.S)
    meth_w = count_words(m_meth.group(1)) if m_meth else 0

    # Citations check
    cited_keys = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", main_tex):
        for k in m.group(1).split(","):
            if k.strip():
                cited_keys.add(k.strip())

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_tex))
    missing_keys = sorted(cited_keys - bib_keys)
    unused_keys = sorted(bib_keys - cited_keys)

    # Find TODO_VERIFY_REF entries (strictly matching entry-specific tag lines)
    verify_refs = []
    bib_lines = bib_tex.splitlines()
    for i, line in enumerate(bib_lines):
        if line.strip().startswith("% TODO_VERIFY_REF:"):
            # Find next @entry
            for j in range(i + 1, min(i + 5, len(bib_lines))):
                m = re.match(r"@\w+\{([^,\s]+),", bib_lines[j])
                if m:
                    verify_refs.append((m.group(1), line.strip()))
                    break

    print("=== NCS Manuscript Word-Count & Integrity Audit ===")
    print(f"Title words      : {title_w:4d}  (limit <= 15)         {'PASS' if 1 <= title_w <= 15 else 'FAIL'}")
    print(f"Abstract words   : {abs_w:4d}  (limit <= 150)        {'PASS' if 1 <= abs_w <= 150 else 'FAIL'}")
    print(f"Main Text words  : {main_w:4d}  (target 3150-3450)    {'PASS' if 3150 <= main_w <= 3450 else 'ADJUST'}")
    print(f"  - Introduction : {intro_w:4d}")
    print(f"  - Results      : {res_w:4d}")
    print(f"  - Discussion   : {disc_w:4d}")
    print(f"Methods words    : {meth_w:4d}")
    print(f"References total : {len(bib_keys)} in .bib, {len(cited_keys)} cited in main.tex")
    print(f"Missing BibKeys  : {missing_keys if missing_keys else 'NONE (PASS)'}")
    print(f"Unused BibKeys   : {unused_keys if unused_keys else 'NONE'}")
    print(f"TODO_VERIFY_REF  : {len(verify_refs)} entries:")
    for k, note in verify_refs:
        cited_flag = "CITED" if k in cited_keys else "unused"
        print(f"  - [{cited_flag}] {k}: {note}")

    cl_tex = PAPER_DIR / "cover_letter.tex"
    if cl_tex.exists():
        cl_words = count_words(cl_tex.read_text(encoding="utf-8"))
        print(f"Cover letter tex : {cl_words:4d} words")

    ok = (1 <= title_w <= 15) and (1 <= abs_w <= 150) and (not missing_keys) and (main_w <= 3500)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

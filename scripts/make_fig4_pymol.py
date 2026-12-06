#!/usr/bin/env python3
"""
Export Kabsch-superposed PDB pairs, reproducible PyMOL .pml scripts, and
600-dpi ray-traced 3D structural superposition renders for Nature Figure 4.

Outputs -> exp01_3di/release/paper/figures/fig4_3d_assets/
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np

REL_DIR = Path("/home/liujie/workspace/biobit/exp01_3di/release")
PDB_CACHE = REL_DIR / "results/cloud_bundle_v1.3/afdb_pdb_cache"
ASSETS_DIR = REL_DIR / "paper/figures/fig4_3d_assets"

IMP_SHIM = """import importlib.util, os
def find_module(name, path=None):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise ImportError(name)
    p = os.path.dirname(spec.origin) if spec.submodule_search_locations else spec.origin
    return (None, p, ("", "", 5 if spec.submodule_search_locations else 1))
"""


def load_ca(pdb_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    rns, coords = [], []
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA" and line[16] in (" ", "A"):
                rns.append(int(line[22:26]))
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(rns), np.array(coords, dtype=np.float64)


def kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cP, cQ = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - cP).T @ (Q - cQ))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = cQ - cP @ R.T
    return R, t


def dp_align(S: np.ndarray, gap: float = -0.2):
    n, m = S.shape
    H = np.zeros((n + 1, m + 1), dtype=np.float64)
    tb = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a = H[i - 1, j - 1] + S[i - 1, j - 1]
            b = H[i - 1, j] + gap
            c = H[i, j - 1] + gap
            if a >= b and a >= c and a > 0:
                H[i, j] = a; tb[i, j] = 1
            elif b >= c and b > 0:
                H[i, j] = b; tb[i, j] = 2
            elif c > 0:
                H[i, j] = c; tb[i, j] = 3
    i, j = np.unravel_index(np.argmax(H), H.shape)
    out = []
    while i > 0 and j > 0 and tb[i, j] != 0:
        if tb[i, j] == 1:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif tb[i, j] == 2:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def compute_tm_kabsch(pdb_q: Path, pdb_t: Path) -> Tuple[np.ndarray, np.ndarray, float, int]:
    _, X1 = load_ca(pdb_q)
    _, X2 = load_ca(pdb_t)
    Lmin = min(len(X1), len(X2))
    d0 = max(0.5, 1.24 * ((max(Lmin, 16) - 15) ** (1.0 / 3.0)) - 1.8)
    d02 = d0 * d0

    seeds = []
    for fl in (16, 28):
        if Lmin < fl:
            continue
        for i in range(0, len(X1) - fl + 1, max(4, len(X1) // 18)):
            for j in range(0, len(X2) - fl + 1, max(4, len(X2) // 18)):
                R, t = kabsch(X1[i:i+fl], X2[j:j+fl])
                X1t = X1 @ R.T + t
                sc = float(np.sum(1.0 / (1.0 + np.sum((X1t[i:i+fl] - X2[j:j+fl]) ** 2, axis=1) / d02)))
                seeds.append((sc, R, t))
    seeds.sort(key=lambda x: -x[0])

    best = None
    for _, R, t in seeds[:16]:
        for _ in range(8):
            X1t = X1 @ R.T + t
            D2 = np.sum((X1t[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
            ps = dp_align(1.0 / (1.0 + D2 / d02))
            if len(ps) < 12:
                break
            i1 = np.array([a for a, _ in ps])
            i2 = np.array([b for _, b in ps])
            core = np.sqrt(D2[i1, i2]) <= 5.0
            if core.sum() < 10:
                break
            R, t = kabsch(X1[i1[core]], X2[i2[core]])
        X1t = X1 @ R.T + t
        D2 = np.sum((X1t[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
        ps = dp_align(1.0 / (1.0 + D2 / d02))
        if len(ps) < 12:
            continue
        i1 = np.array([a for a, _ in ps])
        i2 = np.array([b for _, b in ps])
        kd = np.sqrt(D2[i1, i2])
        keep = kd <= 5.0
        if keep.sum() < 12:
            continue
        tm = float(np.sum(1.0 / (1.0 + (kd[keep] ** 2) / d02)) / Lmin)
        rmsd = float(np.sqrt(np.mean(kd[keep] ** 2)))
        if best is None or tm > best[0]:
            best = (tm, R, t, rmsd, int(keep.sum()))
    assert best is not None
    return best[1], best[2], best[3], best[4]


def transform_and_write_pdb(src: Path, dst: Path, R: np.ndarray, t: np.ndarray) -> None:
    """Apply rigid transform (x' = x @ R.T + t) to all ATOM/HETATM records."""
    with open(src, "r", encoding="utf-8", errors="ignore") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            if line.startswith(("ATOM  ", "HETATM")):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                v = np.array([x, y, z], dtype=np.float64) @ R.T + t
                fo.write(f"{line[:30]}{v[0]:8.3f}{v[1]:8.3f}{v[2]:8.3f}{line[54:]}")
            elif line.startswith(("TER", "END", "REMARK", "HEADER", "TITLE", "MODEL", "ENDMDL")):
                fo.write(line)


def build_panel_pml(
    panel: str,
    q_pdb: Path,
    t_pdb: Path,
    out_png: Path,
    q_domain: str,
    t_domain: str,
    extra_highlights: str,
    rot_cmds: str = "",
) -> str:
    return f"""# Auto-generated reproducible PyMOL script for Figure 4 Panel {panel}
reinitialize
load {q_pdb}, query_obj
load {t_pdb}, target_obj

bg_color white
set ray_trace_mode, 1
set ray_trace_gain, 0.08
set ray_trace_color, black
set antialias, 2
set ray_shadows, 0
set depth_cue, 0
set orthoscopic, 1
set spec_reflect, 0.25
set spec_power, 60
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set cartoon_oval_width, 0.26
set cartoon_rect_width, 0.30
set cartoon_loop_radius, 0.22
set stick_radius, 0.28
set valence, 0

set_color oi_blue, [0.000, 0.447, 0.698]
set_color oi_verm, [0.835, 0.369, 0.000]
set_color oi_green, [0.000, 0.620, 0.451]
set_color oi_gold, [0.902, 0.624, 0.000]
set_color oi_purple, [0.800, 0.475, 0.655]
set_color oi_red, [0.800, 0.120, 0.120]

hide everything
select q_dom, query_obj and ({q_domain})
select t_dom, target_obj and ({t_domain})

show cartoon, q_dom
show cartoon, t_dom
color oi_blue, q_dom
color oi_verm, t_dom
set cartoon_transparency, 0.22, t_dom

{extra_highlights}

deselect
orient q_dom or t_dom
{rot_cmds}
zoom q_dom or t_dom, -2.2, complete=1
ray 1600, 1200
png {out_png}, dpi=600
"""


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        {
            "panel": "b",
            "q": "O83763",
            "t": "A0A1L3GJF6",
            "q_dom": "resi 35-182",
            "t_dom": "resi 34-177",
            "highlights": """
# Key conserved beta-jellyroll turn anchors (D76/D75, R129/R127, P144-R146/P140-R142)
select hi_q, query_obj and resi 76+83+129+144+145+146 and not name C+O+N
select hi_t, target_obj and resi 75+82+127+140+141+142 and not name C+O+N
show sticks, hi_q or hi_t
color oi_green, hi_q
color oi_gold, hi_t
""",
            "rot": "turn y, 42\nturn x, -24",
        },
        {
            "panel": "c",
            "q": "O67900",
            "t": "A0A0J1L6H8",
            "q_dom": "resi 20-298",
            "t_dom": "resi 5-330",
            "highlights": """
# Conserved actin-like ATPase core residues (K80/K75, D129-Y130/D124-Y125, D171/D166, E232-D233/E250-D251)
select hi_q, query_obj and resi 80+129+130+171+232+233 and not name C+O+N
select hi_t, target_obj and resi 75+124+125+166+250+251 and not name C+O+N
show sticks, hi_q or hi_t
color oi_green, hi_q
color oi_gold, hi_t
""",
            "rot": "turn x, 15\nturn y, -10",
        },
        {
            "panel": "d",
            "q": "Q09245",
            "t": "A0A9P1IXU7",
            "q_dom": "resi 48-283",
            "t_dom": "resi 43-298",
            "highlights": """
# Rossmann SAM-binding core (VT-G---D) & catalytic pocket (D217/N219/C224/Q225/D251/Y254)
select sam_q, query_obj and resi 123+124+126+130+217+219+224+225+251+254 and not name C+O+N
select sam_t, target_obj and resi 114+115+117+121+225+227+232+233+263+266 and not name C+O+N
show sticks, sam_q or sam_t
color oi_green, sam_q
color oi_gold, sam_t
# C-terminal signature motif FLVNxExxECR (0.30-1.01 A)
select csig_q, query_obj and resi 265-275 and not name C+O+N
select csig_t, target_obj and resi 283-293 and not name C+O+N
show sticks, csig_q or csig_t
color oi_purple, csig_q or csig_t
""",
            "rot": "turn y, 25\nturn x, 10",
        },
        {
            "panel": "e",
            "q": "P29581",
            "t": "Q5JGD9",
            "q_dom": "resi 1-118",
            "t_dom": "resi 5-124",
            "highlights": """
# Substituted canonical Hjc PD-(D/E)XK Mg2+ catalytic quartet:
# Target active site (E10, D34, E47, K49) in red vs Query hydrophobic replacements (I4, V28, M41, L43) in gold
select cat_t, target_obj and resi 10+34+47+49 and not name C+O+N
select cat_q, query_obj and resi 4+28+41+43 and not name C+O+N
show sticks, cat_t or cat_q
color oi_red, cat_t
color oi_gold, cat_q
# Conserved basic DNA-binding residues (K9, K48, R69 vs K15, K55, R76) in emerald green
select dna_q, query_obj and resi 9+48+69 and not name C+O+N
select dna_t, target_obj and resi 15+55+76 and not name C+O+N
show sticks, dna_q or dna_t
color oi_green, dna_q or dna_t
""",
            "rot": "turn x, -20\nturn y, 15",
        },
    ]

    with tempfile.TemporaryDirectory(prefix="pymol_shim_") as shim_dir:
        (Path(shim_dir) / "imp.py").write_text(IMP_SHIM, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = shim_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        for sp in specs:
            p = sp["panel"]
            q, t = sp["q"], sp["t"]
            src_q = PDB_CACHE / f"{q}.pdb"
            src_t = PDB_CACHE / f"{t}.pdb"
            R, tr, rmsd, n_aln = compute_tm_kabsch(src_q, src_t)
            print(f"[Panel {p}] Kabsch aligned {q} -> {t}: n_aln={n_aln}, RMSD={rmsd:.3f} A")

            out_q = ASSETS_DIR / f"panel_{p}_{q}_aligned.pdb"
            out_t = ASSETS_DIR / f"panel_{p}_{t}_ref.pdb"
            transform_and_write_pdb(src_q, out_q, R, tr)
            transform_and_write_pdb(src_t, out_t, np.eye(3), np.zeros(3))

            out_png = ASSETS_DIR / f"panel_{p}_{q}_{t}.png"
            pml_path = ASSETS_DIR / f"render_panel_{p}.pml"
            pml_txt = build_panel_pml(
                p, out_q, out_t, out_png,
                sp["q_dom"], sp["t_dom"], sp["highlights"], sp["rot"],
            )
            pml_path.write_text(pml_txt, encoding="utf-8")

            subprocess.run(["pymol", "-cq", str(pml_path)], env=env, check=True)
            assert out_png.is_file() and out_png.stat().st_size > 10000, f"Failed to render {out_png}"
            print(f"[Panel {p}] Ray-traced -> {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")

    print("[DONE] All 4 Figure 4 PyMOL 3D assets rendered successfully!")


if __name__ == "__main__":
    main()

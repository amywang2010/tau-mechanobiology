"""Coordinate-level tests of the two exposure channels.

The conference manuscript maps droplet deformation to APR exposure through two
inferred transfer functions: a regression slope d(rASA)/d(Rg) for chain
extension, and a mean burial-per-engagement for contact disruption.  This
script tests both at the level of atomic coordinates instead of inference.

Experiment A -- affine deformation of the conformers
----------------------------------------------------
Each full-length conformer is subjected to the volume-preserving prolate map
F = diag(L1, L2, L3) used in the gyration-tensor derivation, and the APR
accessibility is RECOMPUTED from the transformed heavy atoms with the same
Shrake-Rupley protocol as the ensemble stage.  The measured exposure response
is compared with the equilibrium-regression prediction of the manuscript.  The
transformation is not relaxed, so the script also counts the heavy-atom
clashes it creates and repeats the motif average with every clash-bearing
residue removed, which attributes the response to surface geometry instead of
to artificial proximity.

Experiment B -- contact dose-response and threshold sensitivity
---------------------------------------------------------------
For every conformer the non-local contacts of each motif are enumerated at 4, 5
and 6 A, classified by partner chemistry and by whether the contact is
backbone- or side-chain-mediated, and binned by the number of distinct
contacting residues.  The per-bin mean rASA is the empirical exposure response
to contact removal, i.e. a test of the linear-in-f assumption.

Experiment C -- contact accounting of the affine response
---------------------------------------------------------
The contact network of the deformed coordinates is enumerated with the same
protocol, so the measured exposure response is decomposed per conformer into
the contacts the map removes and the exposure change that accompanies them.
Regressing the exposure change on the change in contact count tests whether a
single per-contact cost accounts for the affine result, and whether anything
remains once contact loss is accounted for.

Run:  python scripts/affine_exposure.py [--n-models 100]
Out:  outputs/affine/affine_exposure.json
"""
from __future__ import annotations

import argparse
import io as _io
import json
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tau_mech.constants import (  # noqa: E402
    AGGREGATION_PRONE_MOTIFS,
    REFERENCE_SASA,
    THREE_TO_ONE,
)
from tau_mech.io import is_hydrogen, open_ensemble_pdb, parse_models  # noqa: E402
from tau_mech.sasa import (  # noqa: E402
    compute_sasa,
    residue_sasa,
    vdw_radii_for_elements,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "affine"
OUT.mkdir(parents=True, exist_ok=True)

BACKBONE = {"N", "CA", "C", "O"}
CHARGED = {"ARG", "LYS", "ASP", "GLU", "HIS"}
HYDROPHOBIC = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR", "CYS"}
NONLOCAL_SEP = 5
DEFORMATIONS = (0.2, 0.3, 0.5)


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def plain(n, el):
    return not is_hydrogen(str(n), str(el) if el else None)


def principal_frame(coords, masses=None):
    """Return centroid and rotation whose columns are the principal axes."""
    c = coords.mean(axis=0)
    x = coords - c
    if masses is None:
        masses = np.ones(len(coords))
    w = masses / masses.sum()
    g = (x * w[:, None]).T @ x
    evals, evecs = np.linalg.eigh(g)
    order = np.argsort(evals)[::-1]
    return c, evecs[:, order]


def prolate_stretches(D):
    """Principal stretches of the volume-preserving prolate map."""
    l1 = ((1 + D) / (1 - D)) ** (2 / 3)
    l2 = ((1 - D) / (1 + D)) ** (1 / 3)
    return l1, l2, l2


def affine(D, coords):
    """Apply r -> F r about the centroid, with F aligned to the gyration axes."""
    c, rot = principal_frame(coords)
    l1, l2, l3 = prolate_stretches(D)
    F = np.diag([l1, l2, l3])
    x = (coords - c) @ rot
    return (x @ F.T) @ rot.T + c


def rg(coords, masses=None):
    c = coords.mean(axis=0) if masses is None else np.average(coords, axis=0, weights=masses)
    x = coords - c
    if masses is None:
        return float(np.sqrt((x ** 2).sum(axis=1).mean()))
    w = masses / masses.sum()
    return float(np.sqrt(((x ** 2).sum(axis=1) * w).sum()))


def clash_pairs(coords, resseq, cutoff=2.0, min_sep=3):
    """Heavy-atom pairs closer than ``cutoff`` and >= ``min_sep`` apart in sequence."""
    tree = cKDTree(coords)
    pairs = tree.query_pairs(cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=np.int64)
    keep = np.abs(resseq[pairs[:, 0]] - resseq[pairs[:, 1]]) >= min_sep
    return pairs[keep]


def clash_count(coords, resseq, cutoff=2.0, min_sep=3):
    return int(len(clash_pairs(coords, resseq, cutoff, min_sep)))


def clash_residues(coords, resseq, cutoff=2.0, min_sep=3):
    """Residues with at least one atom in a sub-``cutoff`` pair."""
    pairs = clash_pairs(coords, resseq, cutoff, min_sep)
    return {int(r) for r in resseq[pairs.ravel()]}


# --------------------------------------------------------------------------
# accessibility under the Phase-1 protocol
# --------------------------------------------------------------------------
def residue_arrays(names, resnames, resseqs, elems, coords):
    keep = np.array([plain(n, e) for n, e in zip(names, elems)])
    names, resnames = names[keep], resnames[keep]
    resseqs, elems, coords = resseqs[keep], elems[keep], coords[keep]
    uniq = np.unique(resseqs)
    first = {}
    for r, s in zip(resseqs, resnames):
        first.setdefault(int(r), str(s))
    seq1 = [THREE_TO_ONE.get(first[int(r)], "X") for r in uniq]
    index = {int(r): i for i, r in enumerate(uniq)}
    atom_res = np.array([index[int(r)] for r in resseqs], dtype=np.int64)
    return names, resnames, resseqs, elems, coords, uniq, seq1, atom_res


def rsa(coords, elems, atom_res, seq1):
    radii = vdw_radii_for_elements(elems)
    atom_sasa = compute_sasa(coords, radii)
    res = residue_sasa(atom_sasa, atom_res, len(seq1))
    ref = np.array([REFERENCE_SASA.get(s, REFERENCE_SASA["X"]) for s in seq1])
    return res / ref


def motif_mean(rsa_vec, uniq, lo, hi, exclude=()):
    m = (uniq >= lo) & (uniq <= hi)
    if exclude:
        m = m & ~np.isin(uniq, list(exclude))
    return float(rsa_vec[m].mean()) if m.any() else float("nan")


def motif_clash_residues(uniq, lo, hi, clash_res):
    """Motif residues that carry a clash, as a set of sequence numbers."""
    return {int(r) for r in uniq[(uniq >= lo) & (uniq <= hi)]
            if int(r) in clash_res}


# --------------------------------------------------------------------------
# contact enumeration
# --------------------------------------------------------------------------
def motif_contacts(coords, resseq, names, resnames, uniq, cutoff):
    """Non-local contacts of either motif at ``cutoff``.

    Returns, per motif, the distinct partner residues with the minimum
    heavy-atom distance, plus the atom-level class of the closest pair.
    """
    tree = cKDTree(coords)
    out = {}
    for motif, (lo, hi) in AGGREGATION_PRONE_MOTIFS.items():
        span = (resseq >= lo) & (resseq <= hi)
        if span.sum() == 0:
            out[motif] = None
            continue
        pairs = tree.query_pairs(cutoff, output_type="ndarray")
        if len(pairs):
            d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        else:
            d = np.array([])
        best = {}
        for (i, j), dist in zip(pairs, d):
            for a, b in ((i, j), (j, i)):
                if not span[a]:
                    continue
                if abs(int(resseq[a]) - int(resseq[b])) < NONLOCAL_SEP:
                    continue
                if span[b]:
                    continue
                r = int(resseq[b])
                if r not in best or dist < best[r][0]:
                    best[r] = (float(dist), str(names[a]), str(names[b]),
                               str(resnames[b]))
        if best:
            partners = sorted(best.items())
            kinds = {"side_side": 0, "backbone_involved": 0}
            chem = {"charged": 0, "hydrophobic": 0, "polar": 0}
            for _, (_, na, nb, rn) in partners:
                if na in BACKBONE or nb in BACKBONE:
                    kinds["backbone_involved"] += 1
                else:
                    kinds["side_side"] += 1
                if rn in CHARGED:
                    chem["charged"] += 1
                elif rn in HYDROPHOBIC:
                    chem["hydrophobic"] += 1
                else:
                    chem["polar"] += 1
            out[motif] = {
                "n_partners": len(best),
                "min_distance": float(min(v[0] for v in best.values())),
                "kinds": kinds,
                "chem": chem,
            }
        else:
            out[motif] = {"n_partners": 0, "min_distance": None,
                          "kinds": {"side_side": 0, "backbone_involved": 0},
                          "chem": {"charged": 0, "hydrophobic": 0, "polar": 0}}
    return out


# --------------------------------------------------------------------------
# per-conformer analysis
# --------------------------------------------------------------------------
def analyse_model(model, k):
    names = np.asarray(model["name"], dtype=object)
    resnames = np.asarray(model["resname"], dtype=object)
    resseqs = np.asarray(model["resseq"], dtype=int)
    elems = np.asarray(model["element"], dtype=object)
    coords = np.asarray(model["coords"], dtype=float)

    (names, resnames, resseqs, elems, coords,
     uniq, seq1, atom_res) = residue_arrays(names, resnames, resseqs, elems, coords)

    base = rsa(coords, elems, atom_res, seq1)
    base_bad = clash_residues(coords, resseqs)
    row = {"i": k, "rg": rg(coords), "base": {}, "base_excl": {},
           "base_clash_res": {}, "affine": {}}
    for m, (lo, hi) in AGGREGATION_PRONE_MOTIFS.items():
        bad = motif_clash_residues(uniq, lo, hi, base_bad)
        row["base"][m] = motif_mean(base, uniq, lo, hi)
        row["base_clash_res"][m] = len(bad)
        row["base_excl"][m] = motif_mean(base, uniq, lo, hi, bad)
    row["base_clashes"] = clash_count(coords, resseqs)

    for D in DEFORMATIONS:
        moved = affine(D, coords)
        new = rsa(moved, elems, atom_res, seq1)
        bad_all = clash_residues(moved, resseqs)
        block = {"rg": rg(moved), "clashes": clash_count(moved, resseqs),
                 "excl": {}, "clash_res": {}}
        for m, (lo, hi) in AGGREGATION_PRONE_MOTIFS.items():
            bad = motif_clash_residues(uniq, lo, hi, bad_all)
            block[m] = motif_mean(new, uniq, lo, hi)
            block["clash_res"][m] = len(bad)
            block["excl"][m] = motif_mean(new, uniq, lo, hi, bad)
        row["affine"][f"{D:.2f}"] = block

    # contacts at three cutoffs, on the undeformed structure
    row["contacts"] = {f"{c:.0f}": motif_contacts(coords, resseqs, names,
                                                  resnames, uniq, c)
                       for c in (4.0, 5.0, 6.0)}
    # ... and on each deformed structure (contact accounting)
    for D in DEFORMATIONS:
        moved = affine(D, coords)
        row["affine"][f"{D:.2f}"]["contacts"] = {
            f"{c:.0f}": motif_contacts(moved, resseqs, names, resnames, uniq, c)
            for c in (4.0, 5.0, 6.0)}
    return row


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def inner_pdb(archive):
    """(outer tar name, inner PDB name) of a nested PED archive."""
    with tarfile.open(archive, "r:gz") as tf:
        outer = [m.name for m in tf.getmembers() if m.name.endswith(".tar.gz")]
    with tarfile.open(archive, "r:gz") as tf:
        itf = tarfile.open(fileobj=tf.extractfile(outer[0]), mode="r:gz")
        pdbs = [m.name for m in itf.getmembers() if m.name.endswith(".pdb")]
    return outer[0], pdbs[0]


def worker(job):
    """Analyse one contiguous block of conformers (multiprocessing entry)."""
    archive, outer, inner, start, n = job
    rows = []
    with open_ensemble_pdb(archive, outer, inner) as raw:
        stream = _io.TextIOWrapper(raw, encoding="ascii")
        for k, model in enumerate(parse_models(stream, heavy_only=True,
                                               start_at=start, max_models=n)):
            rows.append(analyse_model(model, start + k))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=str(ROOT / "data" / "PED00422_ensembles.tar.gz"))
    ap.add_argument("--n-models", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=str(OUT / "affine_exposure.json"))
    args = ap.parse_args()

    outer, inner = inner_pdb(args.archive)
    print(f"archive={Path(args.archive).name} inner={inner} n={args.n_models} "
          f"workers={args.workers}")

    if args.workers > 1:
        import multiprocessing as mp
        chunk = int(np.ceil(args.n_models / args.workers))
        jobs = [(args.archive, outer, inner, s, min(chunk, args.n_models - s))
                for s in range(0, args.n_models, chunk)]
        with mp.Pool(len(jobs)) as pool:
            blocks = pool.map(worker, jobs)
            for b in blocks:
                print(f"  block done: {len(b)} conformers", flush=True)
        per_conformer = [r for b in blocks for r in b]
        per_conformer.sort(key=lambda r: r["i"])
    else:
        per_conformer = worker((args.archive, outer, inner, 0, args.n_models))
    print(f"analysed {len(per_conformer)} conformers")

    # ---- aggregate A: measured vs regression-predicted exposure response
    # slopes from the manuscript (rASA per Angstrom), fitted on 1000 conformers
    slopes = {"VQIINK": 4.86e-4, "VQIVYK": 5.45e-4}
    agg_a = {}
    for D in DEFORMATIONS:
        key = f"{D:.2f}"
        clashes = np.array([r["affine"][key]["clashes"] for r in per_conformer])
        block = {"D": D, "motifs": {},
                 "clash_base": float(np.mean([r["base_clashes"] for r in per_conformer])),
                 "clash_affine": float(clashes.mean()),
                 "clash_median": float(np.median(clashes)),
                 "clash_iqr": [float(np.percentile(clashes, 25)),
                               float(np.percentile(clashes, 75))],
                 "clash_max": int(clashes.max()),
                 "clash_zero_fraction": float((clashes == 0).mean())}
        # exact affine dRg/Rg for this D
        u = np.log((1 + D) / (1 - D))
        kin_exact = float(np.sqrt((np.exp(4 * u / 3) + 2 * np.exp(-2 * u / 3)) / 3) - 1)
        block["dRg_over_Rg_exact"] = kin_exact
        for m in AGGREGATION_PRONE_MOTIFS:
            meas = np.array([r["affine"][key][m] - r["base"][m] for r in per_conformer])
            excl = np.array([r["affine"][key]["excl"][m] - r["base_excl"][m]
                             for r in per_conformer])
            nbad = np.array([r["affine"][key]["clash_res"][m] for r in per_conformer])
            rg_i = np.array([r["rg"] for r in per_conformer])
            pred_quad = (8 / 9) * D ** 2 * slopes[m] * rg_i
            pred_exact = kin_exact * slopes[m] * rg_i
            block["motifs"][m] = {
                "measured_mean": float(meas.mean()),
                "measured_sd": float(meas.std(ddof=1)),
                "measured_median": float(np.median(meas)),
                "measured_ci95": [float(np.percentile(meas, 2.5)),
                                  float(np.percentile(meas, 97.5))],
                "fraction_positive": float((meas > 0).mean()),
                "predicted_quadratic_mean": float(pred_quad.mean()),
                "predicted_exact_mean": float(pred_exact.mean()),
                "ratio_measured_over_quadratic": float(meas.mean() / pred_quad.mean()),
                "ratio_measured_over_exact": float(meas.mean() / pred_exact.mean()),
                "corr_measured_predicted": float(np.corrcoef(meas, pred_quad)[0, 1]),
                "measured_mean_excluding_clashes": float(np.nanmean(excl)),
                "measured_median_excluding_clashes": float(np.nanmedian(excl)),
                "corr_clash_count_vs_change": float(np.corrcoef(clashes, meas)[0, 1]),
                "spearman_clash_count_vs_change": float(spearmanr(clashes, meas).statistic),
                "n_conformers_with_motif_clash": int((nbad > 0).sum()),
                "clash_motif_residues_mean": float(nbad.mean()),
            }
        agg_a[key] = block

    # ---- aggregate C: contact accounting of the affine response
    agg_c = {}
    for D in DEFORMATIONS:
        key = f"{D:.2f}"
        block = {"D": D, "cutoffs": {}}
        for cutoff in ("4", "5", "6"):
            cblock = {}
            for m in AGGREGATION_PRONE_MOTIFS:
                d_rsa = np.array([r["affine"][key][m] - r["base"][m]
                                  for r in per_conformer])
                n0 = np.array([r["contacts"][cutoff][m]["n_partners"]
                               for r in per_conformer], dtype=float)
                n1 = np.array([r["affine"][key]["contacts"][cutoff][m]["n_partners"]
                               for r in per_conformer], dtype=float)
                d_n = n1 - n0
                if np.ptp(d_n) == 0:
                    beta, r2 = float("nan"), float("nan")
                else:
                    beta = float(np.polyfit(d_n, d_rsa, 1)[0])
                    r2 = float(np.corrcoef(d_n, d_rsa)[0, 1] ** 2)
                base_cost = float(np.polyfit(
                    n0, np.array([r["base"][m] for r in per_conformer]), 1)[0]) \
                    if np.ptp(n0) else float("nan")
                cblock[m] = {
                    "mean_partners_base": float(n0.mean()),
                    "mean_partners_affine": float(n1.mean()),
                    "mean_delta_partners": float(d_n.mean()),
                    "median_delta_partners": float(np.median(d_n)),
                    "fraction_losing_contacts": float((d_n < 0).mean()),
                    "d_rsa_mean": float(d_rsa.mean()),
                    "slope_d_rsa_on_d_partners": beta,
                    "r2_d_rsa_on_d_partners": r2,
                    "base_slope_per_partner": base_cost,
                    "predicted_from_contact_loss": float(base_cost * d_n.mean())
                    if np.isfinite(base_cost) else float("nan"),
                    "residual_mean": float(d_rsa.mean() - base_cost * d_n.mean())
                    if np.isfinite(base_cost) else float("nan"),
                }
            block["cutoffs"][cutoff] = cblock
        agg_c[key] = block

    # ---- aggregate B: contact dose-response and threshold sensitivity
    agg_b = {}
    for cutoff in ("4", "5", "6"):
        block = {"cutoff_A": float(cutoff)}
        for m in AGGREGATION_PRONE_MOTIFS:
            counts = np.array([r["contacts"][cutoff][m]["n_partners"] for r in per_conformer])
            rsa_v = np.array([r["base"][m] for r in per_conformer])
            bins = {}
            for lo, hi, label in [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 9, "3+")]:
                sel = (counts >= lo) & (counts <= hi)
                if sel.sum() >= 3:
                    bins[label] = {"n": int(sel.sum()),
                                   "mean_rsa": float(rsa_v[sel].mean())}
            slope = float(np.polyfit(counts, rsa_v, 1)[0]) if np.ptp(counts) else float("nan")
            block[m] = {"mean_partners": float(counts.mean()),
                        "median_partners": float(np.median(counts)),
                        "max_partners": int(counts.max()),
                        "slope_per_contact": slope,
                        "bins": bins,
                        "p_engaged": float((counts > 0).mean())}
            # chemistry of the closest partners, aggregated
            chem = {"charged": 0, "hydrophobic": 0, "polar": 0}
            kinds = {"side_side": 0, "backbone_involved": 0}
            for r in per_conformer:
                c = r["contacts"][cutoff][m]
                for key in chem:
                    chem[key] += c["chem"][key]
                for key in kinds:
                    kinds[key] += c["kinds"][key]
            tot = sum(chem.values()) or 1
            block[m]["chem_fraction"] = {k: v / tot for k, v in chem.items()}
            totk = sum(kinds.values()) or 1
            block[m]["kind_fraction"] = {k: v / totk for k, v in kinds.items()}
        agg_b[cutoff] = block

    result = {
        "archive": Path(args.archive).name,
        "n_conformers": len(per_conformer),
        "deformations": list(DEFORMATIONS),
        "experiment_A_affine": agg_a,
        "experiment_B_contacts": agg_b,
        "experiment_C_accounting": agg_c,
        "per_conformer": per_conformer,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)

    print("\n== Experiment A: affine deformation, rASA recomputed")
    for key, b in agg_a.items():
        print(f"  D={key}: dRg/Rg exact={b['dRg_over_Rg_exact']:.3f}  "
              f"clashes {b['clash_base']:.1f} -> {b['clash_affine']:.1f} "
              f"(median {b['clash_median']:.0f}, max {b['clash_max']})")
        for m, s in b["motifs"].items():
            print(f"    {m:6s} measured {s['measured_mean']:+.4f} "
                  f"(med {s['measured_median']:+.4f}, "
                  f"{100*s['fraction_positive']:.0f}% positive) "
                  f"vs quad pred {s['predicted_quadratic_mean']:+.4f} "
                  f"ratio {s['ratio_measured_over_quadratic']:.2f}; "
                  f"exact pred {s['predicted_exact_mean']:+.4f} "
                  f"ratio {s['ratio_measured_over_exact']:.2f}; "
                  f"excl clashes {s['measured_median_excluding_clashes']:+.4f} "
                  f"({s['n_conformers_with_motif_clash']} conformers, "
                  f"rho {s['spearman_clash_count_vs_change']:+.2f})")

    print("\n== Experiment B: contact dose-response")
    for cutoff, b in agg_b.items():
        for m in AGGREGATION_PRONE_MOTIFS:
            s = b[m]
            bins = " ".join(f"{k}:{v['mean_rsa']:.3f}(n={v['n']})"
                            for k, v in s["bins"].items())
            print(f"  {cutoff} A {m:6s} partners={s['mean_partners']:.1f} "
                  f"slope={s['slope_per_contact']:+.4f}/contact  {bins}")
    print("\n== Experiment C: contact accounting of the affine response")
    for key, b in agg_c.items():
        for cutoff, cb in b["cutoffs"].items():
            for m, s in cb.items():
                print(f"  D={key} {cutoff}A {m:6s} partners "
                      f"{s['mean_partners_base']:.2f} -> {s['mean_partners_affine']:.2f} "
                      f"(d={s['mean_delta_partners']:+.2f}, "
                      f"{100*s['fraction_losing_contacts']:.0f}% lose)  "
                      f"d_rASA={s['d_rsa_mean']:+.4f}  "
                      f"slope/dN={s['slope_d_rsa_on_d_partners']:+.4f} "
                      f"R2={s['r2_d_rsa_on_d_partners']:.2f}  "
                      f"pred={s['predicted_from_contact_loss']:+.4f} "
                      f"resid={s['residual_mean']:+.4f}")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()

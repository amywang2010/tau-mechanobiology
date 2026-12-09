"""Probe-point convergence of the Shrake-Rupley exposure measurement.

Exposure is reported at 480 probe points per atom. This check recomputes the
same quantity at 960 and 1920 points on a subset of full-length conformers and
records the difference, so the sampling density rests on a measurement.

Run: python scripts/sasa_convergence.py --n-models 40 --workers 10
Out: outputs/sasa_convergence.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tau_mech.constants import AGGREGATION_PRONE_MOTIFS, ENSEMBLES  # noqa: E402
from tau_mech.descriptors import compute_model_descriptors  # noqa: E402
from tau_mech.features import GraphConfig  # noqa: E402
from tau_mech.io import open_ensemble_pdb, parse_models  # noqa: E402
from tau_mech.numbering import normalize_resnames, resolve_numbering  # noqa: E402
from tau_mech.pipeline import first_atom_per_residue  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "sasa_convergence.json"
POINT_COUNTS = (480, 960, 1920)
BASELINE = 1920


def _measure(job):
    """Descriptors for one conformer at each probe-point count."""
    model, one_letter, tau_resseq, motif_spans, points = job
    out = {}
    for n in points:
        desc = compute_model_descriptors(
            model,
            one_letter,
            len(tau_resseq),
            tau_resseq,
            motif_spans,
            graph_cfg=GraphConfig(),
            n_probe_points=n,
        )
        out[str(n)] = {
            "apr": [float(v) for v in desc["apr_mean_rsa"]],
            "sasa_total": float(np.nansum(desc["res_sasa"])),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="SASA probe-point convergence.")
    ap.add_argument("--ensemble", default="PED00422", choices=list(ENSEMBLES))
    ap.add_argument("--n-models", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--points", type=int, nargs="+", default=list(POINT_COUNTS))
    args = ap.parse_args()

    points = sorted(args.points)
    baseline = max(points)
    ec = ENSEMBLES[args.ensemble]
    archive = ROOT / "data" / ec["archive"]

    t0 = time.time()
    models = []
    numbering = None
    with open_ensemble_pdb(str(archive), ec["member"], ec["inner"]) as raw:
        text = io.TextIOWrapper(raw, encoding="ascii")
        for model in parse_models(text, heavy_only=True, max_models=args.n_models):
            if numbering is None:
                first = first_atom_per_residue(model)
                one_letter = normalize_resnames(model["resname"])[first]
                tau_resseq, motif_spans = resolve_numbering(
                    args.ensemble,
                    model["resseq"][first],
                    one_letter,
                    ec["tau_offset"],
                    expected_motifs=dict(AGGREGATION_PRONE_MOTIFS),
                )
                numbering = (one_letter, tau_resseq, motif_spans)
            models.append(model)

    one_letter, tau_resseq, motif_spans = numbering
    jobs = [(m, one_letter, tau_resseq, motif_spans, points) for m in models]
    with Pool(min(args.workers, len(jobs))) as pool:
        rows = pool.map(_measure, jobs)

    motif_names = list(AGGREGATION_PRONE_MOTIFS)
    summary = {}
    for k, motif in enumerate(motif_names):
        values = {str(n): np.array([r[str(n)]["apr"][k] for r in rows]) for n in points}
        change = {str(n): np.abs(values[str(n)] - values[str(baseline)]) for n in points}
        summary[motif] = {
            "mean": {n: float(values[n].mean()) for n in map(str, points)},
            "mean_abs_change_vs_baseline": {n: float(change[n].mean()) for n in map(str, points)},
            "max_abs_change_vs_baseline": {n: float(change[n].max()) for n in map(str, points)},
            "sd_480": float(values["480"].std(ddof=1)),
            "fraction_change_above_0.005": {
                n: float((change[n] > 0.005).mean()) for n in map(str, points)
            },
        }

    total = {str(n): np.array([r[str(n)]["sasa_total"] for r in rows]) for n in points}
    total_diff = {str(n): float(np.abs(total[str(n)] - total[str(baseline)]).mean()
                                / total[str(baseline)].mean()) for n in points}

    record = {
        "ensemble": args.ensemble,
        "n_models": len(rows),
        "points": list(points),
        "baseline_points": baseline,
        "motifs": summary,
        "sasa_total_relative_change": total_diff,
        "wall_time_s": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k != "motifs"}, indent=2))
    for motif, s in summary.items():
        print(motif, "mean", s["mean"], "mean|d|", s["mean_abs_change_vs_baseline"])


if __name__ == "__main__":
    main()

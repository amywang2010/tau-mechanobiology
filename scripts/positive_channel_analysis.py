"""Supporting analyses for the positive (exposure-raising) channel paper.

This script adds four analyses that the conference manuscript cites.  It reads
only committed records under ``outputs/`` (no re-simulation), so every number
it prints is reproducible from the archive.

1. Re-verification of ensemble statistics and the rASA-vs-Rg sensitivities
   quoted in the manuscript (OLS slope, Pearson r, bootstrap interval over
   conformers).
2. Contact burial of the two APRs: how much rASA is lost when a motif residue
   is engaged in a non-local contact (|i-j| >= 5).  This is the measured
   magnitude of the contact-disruption channel that dense-phase shear can act
   on; it needs the contact maps already stored per conformer.
3. Exact versus quadratic gyration-tensor kinematics for a volume-preserving
   prolate deformation, in 3D and (for the 2D SPH prototype) in 2D.
4. Translation of an exposure shift (in units of the native SD) into the change
   in the fraction of conformers above a high-exposure threshold, under an
   explicit normality assumption.

Run:  python scripts/positive_channel_analysis.py
Out:  outputs/positive_channel/positive_channel.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "positive_channel"
OUT.mkdir(parents=True, exist_ok=True)

ENSEMBLES = {
    "PED00422": ROOT / "outputs" / "PED00422" / "ensemble_data.npz",
    "PED00192": ROOT / "outputs" / "PED00192" / "ensemble_data.npz",
    "PED00443": ROOT / "outputs" / "PED00443" / "ensemble_data.npz",
}
MOTIFS = {"VQIINK": (275, 280), "VQIVYK": (306, 311)}
NONLOCAL_SEP = 5          # |i-j| >= 5 residues is "non-local" for a 5 A contact
N_BOOT = 2000
RNG = np.random.default_rng(20261208)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def bootstrap_ci(values, statistic=np.mean, n_boot=N_BOOT, alpha=0.05):
    values = np.asarray(values, dtype=float)
    idx = RNG.integers(0, len(values), size=(n_boot, len(values)))
    boot = np.array([statistic(values[i]) for i in idx])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ols_with_ci(x, y, n_boot=N_BOOT):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    slopes = []
    for _ in range(n_boot):
        i = RNG.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0:
            continue
        slopes.append(np.polyfit(x[i], y[i], 1)[0])
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return {"slope": float(slope), "intercept": float(intercept),
            "r": r, "r2": r * r, "slope_ci95": [float(lo), float(hi)],
            "n": int(len(x))}


def motif_indices(tau_resseq, lo, hi):
    return np.where((tau_resseq >= lo) & (tau_resseq <= hi))[0]


# --------------------------------------------------------------------------
# 1 + 2: ensemble statistics and contact burial
# --------------------------------------------------------------------------
def ensemble_block(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    rsa = np.asarray(d["res_rsa"], float)          # (n_conf, n_res)
    rg = np.asarray(d["rg_mass_weighted"], float)
    cmap = np.asarray(d["contact_map"], bool)
    tau = np.asarray(d["tau_resseq"], int)
    n_conf, n_res = rsa.shape

    out = {
        "n_conformers": int(n_conf),
        "n_residues": int(n_res),
        "rg_mean": float(rg.mean()),
        "rg_sd": float(rg.std(ddof=1)),
        "aprs": {},
    }

    for name, (lo, hi) in MOTIFS.items():
        idx = motif_indices(tau, lo, hi)
        motif_rsa = rsa[:, idx]
        sep = np.abs(idx[:, None] - np.arange(n_res)[None, :])
        outside = np.ones(n_res, bool)
        outside[idx] = False
        # non-local contact mask per motif residue: (n_res_motif, n_res)
        mask = (sep >= NONLOCAL_SEP) & outside[None, :]

        per_residue = []
        pooled_gap_num, pooled_gap_den = 0.0, 0.0
        for k, r in enumerate(idx):
            contacts = cmap[:, r, :] & mask[k][None, :]
            engaged = contacts.any(axis=1)
            p_eng = float(engaged.mean())
            if engaged.sum() < 5 or (~engaged).sum() < 5:
                per_residue.append({"tau_res": int(tau[r]), "p_engaged": p_eng,
                                    "gap": None})
                continue
            gap = float(rsa[~engaged, r].mean() - rsa[engaged, r].mean())
            per_residue.append({
                "tau_res": int(tau[r]),
                "p_engaged": p_eng,
                "rsa_unengaged": float(rsa[~engaged, r].mean()),
                "rsa_engaged": float(rsa[engaged, r].mean()),
                "gap": gap,
            })
            pooled_gap_num += p_eng * gap
            pooled_gap_den += p_eng

        # conformer-level stratification (a motif is "engaged" if any of its
        # residues has a non-local contact)
        any_eng = np.zeros(n_conf, bool)
        for k, r in enumerate(idx):
            any_eng |= (cmap[:, r, :] & mask[k][None, :]).any(axis=1)
        conf_gap = float(motif_rsa[~any_eng].mean() - motif_rsa[any_eng].mean())

        # bootstrap: paired per-residue stratified estimator
        def stat(sample_idx):
            num = den = 0.0
            for k, r in enumerate(idx):
                c = cmap[:, r, :] & mask[k][None, :]
                e = c.any(axis=1)[sample_idx]
                v = rsa[sample_idx, r]
                if e.sum() < 3 or (~e).sum() < 3:
                    continue
                p = e.mean()
                num += p * (v[~e].mean() - v[e].mean())
                den += p
            return num / den if den else np.nan

        base = np.arange(n_conf)
        boot = []
        for _ in range(N_BOOT):
            s = RNG.integers(0, n_conf, n_conf)
            val = stat(s)
            if np.isfinite(val):
                boot.append(val)
        lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5])

        conf_mean = motif_rsa.mean(axis=1)   # per-conformer motif exposure
        conf_sd = float(conf_mean.std(ddof=1))

        # control for global compaction: rASA ~ engaged + Rg.  The engagement
        # coefficient is the burial effect net of how compact the chain is.
        X = np.column_stack([np.ones(n_conf), any_eng.astype(float), rg])
        beta = np.linalg.lstsq(X, conf_mean, rcond=None)[0]
        boot_beta = []
        for _ in range(N_BOOT):
            s = RNG.integers(0, n_conf, n_conf)
            b = np.linalg.lstsq(X[s], conf_mean[s], rcond=None)[0]
            boot_beta.append(b[1])
        beta_lo, beta_hi = np.percentile(boot_beta, [2.5, 97.5])
        out["aprs"][name] = {
            "motif_rsa_mean": float(conf_mean.mean()),
            "motif_rsa_sd": conf_sd,
            "p_motif_engaged": float(any_eng.mean()),
            "conformer_level_gap": conf_gap,
            "stratified_gap": float(pooled_gap_num / pooled_gap_den),
            "stratified_gap_ci95": [float(lo_ci), float(hi_ci)],
            "per_residue": per_residue,
            "gap_in_native_sd": float(pooled_gap_num / pooled_gap_den / conf_sd),
            "rg_adjusted_engagement_coef": float(beta[1]),
            "rg_adjusted_engagement_ci95": [float(beta_lo), float(beta_hi)],
        }
    return out


# --------------------------------------------------------------------------
# 3: kinematics
# --------------------------------------------------------------------------
def kinematics(D):
    u = np.log((1 + D) / (1 - D))
    rg3 = np.sqrt((np.exp(4 * u / 3) + 2 * np.exp(-2 * u / 3)) / 3) - 1
    rg2 = np.sqrt(np.cosh(u)) - 1
    quad = (8 / 9) * D ** 2
    quad2 = D ** 2
    return {"D": float(D), "exact_3d": float(rg3), "quad_8_9_D2": float(quad),
            "exact_2d": float(rg2), "quad_2d_D2": float(quad2)}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    result = {"analysis": "positive exposure channel", "ensembles": {}}

    # 1 + 2
    for name, path in ENSEMBLES.items():
        if not path.exists():
            print(f"[skip] {name}: {path} not found")
            continue
        block = ensemble_block(path)
        d = np.load(path, allow_pickle=True)
        rsa = np.asarray(d["res_rsa"], float)
        rg = np.asarray(d["rg_mass_weighted"], float)
        tau = np.asarray(d["tau_resseq"], int)
        block["sensitivity"] = {}
        for mname, (lo, hi) in MOTIFS.items():
            idx = motif_indices(tau, lo, hi)
            block["sensitivity"][mname] = ols_with_ci(rg, rsa[:, idx].mean(axis=1))
        result["ensembles"][name] = block
        print(f"\n== {name}: n={block['n_conformers']}, "
              f"Rg={block['rg_mean']:.2f}+/-{block['rg_sd']:.2f} A")
        for mname, mb in block["aprs"].items():
            print(f"  {mname}: rASA={mb['motif_rsa_mean']:.3f}"
                  f"+/-{mb['motif_rsa_sd']:.3f}  P(engaged)={mb['p_motif_engaged']:.3f}"
                  f"  burial gap={mb['stratified_gap']:.3f}"
                  f" [{mb['stratified_gap_ci95'][0]:.3f},"
                  f" {mb['stratified_gap_ci95'][1]:.3f}]"
                  f" = {mb['gap_in_native_sd']:.2f} SD"
                  f"; Rg-adjusted {mb['rg_adjusted_engagement_coef']:.3f}"
                  f" [{mb['rg_adjusted_engagement_ci95'][0]:.3f},"
                  f" {mb['rg_adjusted_engagement_ci95'][1]:.3f}]")
        for mname, s in block["sensitivity"].items():
            print(f"  d rASA/dRg {mname}: {s['slope']:.3e} /A "
                  f"[{s['slope_ci95'][0]:.3e}, {s['slope_ci95'][1]:.3e}] "
                  f"r={s['r']:.3f} R2={s['r2']:.4f}")

    # 3
    result["kinematics"] = {f"{D:.3f}": kinematics(D)
                            for D in (0.1987, 0.30, 0.50, 0.6990, 0.8382)}
    print("\n== gyration-tensor kinematics")
    for k, v in result["kinematics"].items():
        print(f"  D={v['D']:.4f}: exact3D={v['exact_3d']:.3f} "
              f"(8/9)D^2={v['quad_8_9_D2']:.3f}; exact2D={v['exact_2d']:.3f} "
              f"D^2={v['quad_2d_D2']:.3f}")

    # 4: exposure shift and population exceedance
    ped = result["ensembles"].get("PED00422")
    if ped:
        rg_mean = ped["rg_mean"]
        rows = []
        # measured SPH deformation levels (Ca in the stress convention)
        levels = [("D=0.199 (Ca_s=0.0195)", 0.1987),
                  ("D=0.50 (interpolated)", 0.50),
                  ("D=0.838 (Ca_s=0.0521)", 0.8382)]
        for label, D in levels:
            kin = kinematics(D)
            for mname, mb in ped["aprs"].items():
                slope = ped["sensitivity"][mname]["slope"]
                sd = mb["motif_rsa_sd"]
                for kname in ("quad_8_9_D2", "exact_3d", "quad_2d_D2"):
                    drasa = kin[kname] * abs(slope) * rg_mean
                    rows.append({"level": label, "D": D, "apr": mname,
                                 "kinematics": kname, "delta_rasa": drasa,
                                 "fraction_of_sd": drasa / sd})
        result["exposure_shift"] = rows
        print("\n== exposure shift (exact 3D kinematics) ==")
        for r in rows:
            if r["kinematics"] == "exact_3d":
                print(f"  {r['apr']:6s} {r['level']:28s} "
                      f"dRSA={r['delta_rasa']:.4f} "
                      f"({100*r['fraction_of_sd']:.1f}% SD)")

        # exceedance under normality
        from math import erf, sqrt

        def p_above(z):
            return 0.5 * (1 - erf(z / sqrt(2)))

        exc = []
        for mname, mb in ped["aprs"].items():
            sd = mb["motif_rsa_sd"]
            for k_sd in (0.5, 1.0, 1.5):
                base = p_above(k_sd)
                for label, D in levels[1:]:
                    delta_sd = (kinematics(D)["exact_3d"]
                                * abs(ped["sensitivity"][mname]["slope"])
                                * rg_mean / sd)
                    exc.append({"apr": mname, "threshold": f"mean+{k_sd}SD",
                                "p_baseline": base, "D": D,
                                "delta_sd": delta_sd,
                                "p_shifted": p_above(k_sd - delta_sd)})
        result["exceedance"] = exc
        print("\n== fraction above a high-exposure threshold ==")
        for e in exc:
            if e["threshold"] == "mean+1.0SD":
                print(f"  {e['apr']:6s} D={e['D']:.2f}: "
                      f"{100*e['p_baseline']:.1f}% -> "
                      f"{100*e['p_shifted']:.1f}% (+{e['delta_sd']:.2f} SD)")

        # contact-disruption channel: exposure gain if a fraction f of
        # non-local motif contacts is broken.  The compaction-adjusted
        # coefficient is the PRIMARY value (it isolates contact-associated
        # burial from global compaction); the raw stratified gap is retained
        # as the upper bound.
        chan = []
        for mname, mb in ped["aprs"].items():
            sd = mb["motif_rsa_sd"]
            adj = abs(mb["rg_adjusted_engagement_coef"])
            raw = mb["stratified_gap"]
            for f in (0.10, 0.25, 0.50, 1.00):
                chan.append({"apr": mname, "fraction_contacts_broken": f,
                             "delta_rasa_adjusted": f * adj,
                             "fraction_of_sd_adjusted": f * adj / sd,
                             "delta_rasa_unadjusted": f * raw,
                             "fraction_of_sd_unadjusted": f * raw / sd})
            # the small contact-disruption fraction that matches the geometric
            # (regression) channel at D = 0.5, on the adjusted scale
            geo = (kinematics(0.50)["exact_3d"]
                   * abs(ped["sensitivity"][mname]["slope"]) * rg_mean / sd)
            chan.append({"apr": mname,
                         "fraction_needed_to_match_geometric_at_D05":
                         geo / (adj / sd),
                         "geometric_fraction_of_sd_at_D05": geo,
                         "adjusted_gap_in_sd": adj / sd})
        result["contact_channel"] = chan
        print("\n== contact-disruption channel (adjusted = primary) ==")
        for c in chan:
            if "fraction_contacts_broken" in c:
                print(f"  {c['apr']:6s} f={c['fraction_contacts_broken']:.2f}: "
                      f"dRSA={c['delta_rasa_adjusted']:.4f} "
                      f"({100*c['fraction_of_sd_adjusted']:.1f}% SD adjusted; "
                      f"{100*c['fraction_of_sd_unadjusted']:.1f}% raw)")
            else:
                print(f"  {c['apr']:6s} f needed to match geometric channel at "
                      f"D=0.5: {100*c['fraction_needed_to_match_geometric_at_D05']:.1f}% "
                      f"of engaged contacts (geometric={c['geometric_fraction_of_sd_at_D05']:.3f} SD)")

    # 4b: how the accessibility is distributed over conformers, not just its
    # mean.  A motif with mean 0.6 can still have a buried population; these
    # fractions are the interpretable statement about "constitutive" access.
    thr = {}
    for ename, path in ENSEMBLES.items():
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        rsa = np.asarray(d["res_rsa"], float)
        tau_vec = np.asarray(d["tau_resseq"], int)
        for mname, (lo, hi) in MOTIFS.items():
            idx = np.where((tau_vec >= lo) & (tau_vec <= hi))[0]
            vals = rsa[:, idx].mean(axis=1)
            thr.setdefault(ename, {})[mname] = {
                "p_above_0.4": float((vals > 0.4).mean()),
                "p_above_0.5": float((vals > 0.5).mean()),
                "p_above_0.6": float((vals > 0.6).mean()),
                "p_below_0.2": float((vals < 0.2).mean()),
                "p_below_0.3": float((vals < 0.3).mean()),
                "median": float(np.median(vals)),
                "min": float(vals.min()), "max": float(vals.max()),
            }
    result["accessibility_fractions"] = thr
    print("\n== accessibility fractions over conformers")
    for ename, blk in thr.items():
        for mname, v in blk.items():
            print(f"  {ename} {mname:6s} P(>0.5)={100*v['p_above_0.5']:.0f}%  "
                  f"P(>0.6)={100*v['p_above_0.6']:.0f}%  "
                  f"P(<0.2)={100*v['p_below_0.2']:.0f}%  "
                  f"median={v['median']:.3f} range [{v['min']:.2f},{v['max']:.2f}]")

    # 4c: viscosity.  In a Newtonian droplet the deformation is set by the
    # capillary number Ca_s = tau R / sigma, so the STRESS needed to reach a
    # given D is independent of droplet viscosity; viscosity only rescales the
    # shear rate that delivers it, and (in this effective-medium estimate) it
    # cancels from Wi = gamma_dot * tau_chain.
    visc = {"note": ("stress threshold is set by Ca_s and therefore by sigma and "
                     "R, not by mu_d; mu_d sets the shear rate and the Taylor "
                     "viscosity-ratio prefactor"), "rows": []}
    for mu in (3.5, 35.0, 350.0):
        for lam in (10.0, 100.0, 1000.0):
            pref = (19 * lam + 16) / (16 * lam + 16)
            visc["rows"].append({"mu_d_pa_s": mu, "lambda_for_stress": lam,
                                 "taylor_prefactor": pref,
                                 "shear_rate_at_6Pa_s-1": 6.0 / mu,
                                 "shear_rate_at_42Pa_s-1": 42.0 / mu})
    result["viscosity_sensitivity"] = visc
    print("\n== viscosity sensitivity (stress threshold is viscosity-free)")
    for mu in (3.5, 35.0, 350.0):
        print(f"  mu_d={mu:6.1f} Pa s -> gamma_dot for 6 Pa = {6.0/mu:.2f} /s")

    # 5: stress mapping.  Only the two converged plateaus that bracket
    # D = 0.5 are used; the stress for an intermediate deformation is a
    # log-log interpolation between them, so the abstract, the text and the
    # sweep table quote one and the same number.
    sigma, radius = 1.56e-4, 1e-6      # N/m, m
    ratio_2d_3d = 7.4
    band = (0.65, 1.35)
    bracket = [(0.0195, 0.1987), (0.0521, 0.8382)]
    (ca0, d0), (ca1, d1) = bracket
    frac = (np.log(0.5) - np.log(d0)) / (np.log(d1) - np.log(d0))
    ca_half = float(np.exp(np.log(ca0) + frac * (np.log(ca1) - np.log(ca0))))
    tau2d = ca_half * sigma / radius
    result["stress_mapping"] = {
        "sigma_N_per_m": sigma, "radius_m": radius,
        "compliance_ratio_2d_3d": ratio_2d_3d,
        "Ca_s_at_D_0.5": ca_half,
        "tau_2d_pa_at_D_0.5": float(tau2d),
        "tau_2d_pa_at_D_0.5_band": [float(tau2d * band[0]), float(tau2d * band[1])],
        "tau_3d_pa_at_D_0.5_band": [float(ratio_2d_3d * tau2d * band[0]),
                                    float(ratio_2d_3d * tau2d * band[1])],
        "tau_2d_pa_at_D_0.84": float(ca1 * sigma / radius),
        "tau_3d_pa_at_D_0.84": float(ratio_2d_3d * ca1 * sigma / radius),
        "tau_2d_pa_at_D_0.199": float(ca0 * sigma / radius),
        "tau_3d_pa_at_D_0.199": float(ratio_2d_3d * ca0 * sigma / radius),
    }
    print("\n== stress mapping (sigma = 1.56e-4 N/m, R = 1 um)")
    sm = result["stress_mapping"]
    print(f"  D=0.5: Ca_s={sm['Ca_s_at_D_0.5']:.4f} -> tau="
          f"{sm['tau_2d_pa_at_D_0.5']:.1f} Pa "
          f"[{sm['tau_2d_pa_at_D_0.5_band'][0]:.1f},"
          f" {sm['tau_2d_pa_at_D_0.5_band'][1]:.1f}]  "
          f"(2D/3D compliance ratio {ratio_2d_3d:.1f})")
    print(f"  D=0.199: tau={sm['tau_2d_pa_at_D_0.199']:.1f} Pa")
    print(f"  D=0.84:  tau={sm['tau_2d_pa_at_D_0.84']:.1f} Pa")

    # 6: Weissenberg sensitivity
    kT = 4.11e-21
    rg_nm = 6.76
    wi = []
    for mu in (3.5, 35.0, 350.0):
        tau_chain = mu * (rg_nm * 1e-9) ** 3 / kT
        for tau in (2.0, 3.0, 8.0):
            # the internal shear rate is set by the imposed stress and the
            # droplet viscosity, tau_chain is proportional to the same
            # viscosity: Wi is therefore independent of mu_d
            gamma = tau / mu
            wi.append({"mu_pa_s": mu, "tau_chain_s": tau_chain,
                       "stress_pa": tau, "shear_rate_s": gamma,
                       "Wi": gamma * tau_chain})
    result["weissenberg"] = wi
    print("\n== Weissenberg sensitivity (gamma_dot = tau/mu_d; Wi is "
          "viscosity-free) ==")
    for w in wi:
        print(f"  mu={w['mu_pa_s']:6.1f} Pa s  tau_chain={w['tau_chain_s']:.2e} s"
              f"  tau={w['stress_pa']:.0f} Pa  Wi={w['Wi']:.2e}")

    path = OUT / "positive_channel.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()

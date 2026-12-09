"""Conference figures for the positive-channel manuscript.

All panels are drawn from committed records under ``outputs/``:
  * SPH sweep traces/plattes  -> outputs/sph/
  * ensemble + contact analysis -> outputs/positive_channel/positive_channel.json
  * mutation analysis (n=75)   -> outputs/mutation/mutation_sasa_n75.json

Run:  python scripts/make_conference_figures.py
Out:  figures/fig1_shear_response.png
      figures/fig2_exposure_channels.png
      figures/fig3_mutation.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

LAMBDA = 10.0
SIGMA_PA_M = 1.56e-4      # Sharma et al., JACS 2026 (micropipette aspiration)
SIGMA_SD = 0.55e-4
R_M = 1e-6

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
})


def stress_from_ca(ca_s, sigma=SIGMA_PA_M, R=R_M):
    return ca_s * sigma / R


# --------------------------------------------------------------------------
# figure 1: measured shear response and 2D/3D compliance
# --------------------------------------------------------------------------
def fig1():
    traces = np.load(ROOT / "outputs/sph/sph_traces.npz",
                     allow_pickle=True)["traces"].item()
    rows = json.load(open(ROOT / "outputs/sph/sph_shear_sweep_summary.json"))["rows"]

    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.15))
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(rows)))

    # (a) deformation traces
    for (key, tr), c, row in zip(traces.items(), colors, rows):
        t = np.asarray(tr["t"], float)
        D = np.asarray(tr["taylor"], float)
        lab = "no shear" if row["shear_rate_nominal"] == 0 else \
              f"{row['shear_rate_nominal']:g}"
        ax[0].plot(t, D, color=c if row["shear_rate_nominal"] else "k", lw=1.0,
                   label=lab)
    ax[0].set_xlabel("time (reduced)")
    ax[0].set_ylabel(r"deformation $D$")
    ax[0].set_title("(a) shear response")
    ax[0].legend(ncol=2, frameon=True, framealpha=0.9, edgecolor="none",
                 loc="lower right", handlelength=1.0)

    # (b) plateau vs capillary number
    ca_s = np.array([r["capillary_number_Ca"] for r in rows]) / LAMBDA
    d_inf = np.array([r["taylor_plateau_fit"] for r in rows])
    ok = np.array([r["shear_rate_nominal"] in (0.003, 0.01, 0.03, 0.1) for r in rows])
    lim = np.array([r["shear_rate_nominal"] == 0.001 for r in rows])
    turn = np.array([r["shear_rate_nominal"] == 0.1 for r in rows])

    ax[1].axvspan(0.02, 0.05, color="0.85", zorder=0)
    cagrid = np.logspace(-3.5, 0, 200)
    ax[1].plot(cagrid, (19 * LAMBDA + 16) / (16 * LAMBDA + 16) * cagrid,
               "k--", lw=0.8, label="3D Taylor ($\\lambda=10$)")
    ax[1].plot(ca_s[ok & ~turn], d_inf[ok & ~turn], "o", ms=4.5, color="C0",
               label="plateau (2D SPH)")
    ax[1].plot(ca_s[turn], d_inf[turn], "o", mfc="none", ms=5, color="C0",
               label="turnover")
    ax[1].plot(ca_s[lim], d_inf[lim], "d", mfc="none", ms=5, color="0.4",
               label="window-limited")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"$Ca_s=\tau R/\sigma$")
    ax[1].set_ylabel(r"$D_\infty$")
    ax[1].set_title("(b) deformation onset")
    ax[1].legend(frameon=False, loc="upper left", handlelength=1.2)
    ax[1].text(0.0215, 0.002, "testable\nwindow", fontsize=6, ha="center")

    # (c) compliance relative to 3D Taylor
    sel = ca_s > 0
    ratio = d_inf[sel] / ca_s[sel]
    ax[2].semilogx(ca_s[sel], ratio, "o-", ms=4, color="C3",
                   label="2D SPH / $Ca_s$")
    ax[2].axhline((19 * LAMBDA + 16) / (16 * LAMBDA + 16), color="k", ls="--",
                  lw=0.8, label="3D Taylor slope")
    ax[2].set_xlabel(r"$Ca_s$")
    ax[2].set_ylabel(r"$D_\infty/Ca_s$")
    ax[2].set_title("(c) 2D vs 3D compliance")
    ax[2].legend(frameon=False, loc="upper left")
    ax[2].text(0.0023, 6.2, r"$\times 7.4$", fontsize=7)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUTDIR / "fig1_shear_response.png", dpi=600)
    plt.close(fig)


# --------------------------------------------------------------------------
# figure 2: exposure channels
# --------------------------------------------------------------------------
def fig2():
    ana = json.load(open(ROOT / "outputs/positive_channel/positive_channel.json"))
    ped = ana["ensembles"]["PED00422"]
    d = np.load(ROOT / "outputs/PED00422/ensemble_data.npz", allow_pickle=True)
    rsa = d["res_rsa"].astype(float)
    rg = d["rg_mass_weighted"].astype(float)
    tau = d["tau_resseq"]

    fig, ax = plt.subplots(2, 2, figsize=(6.7, 3.35))
    ax = ax.ravel()

    # (a) exposure vs Rg
    for (mname, (lo, hi)), c in zip([("VQIINK", (275, 280)),
                                     ("VQIVYK", (306, 311))], ("C0", "C1")):
        idx = np.where((tau >= lo) & (tau <= hi))[0]
        y = rsa[:, idx].mean(axis=1)
        s = ped["sensitivity"][mname]
        ax[0].plot(rg, y, ".", ms=1.2, alpha=0.25, color=c, rasterized=True)
        xx = np.linspace(rg.min(), rg.max(), 50)
        ax[0].plot(xx, s["intercept"] + s["slope"] * xx, color=c, lw=1.1,
                   label=f"{mname} ($R^2$={s['r2']:.2f})")
    ax[0].set_xlabel(r"$R_g$ ($\mathrm{\AA}$)")
    ax[0].set_ylabel("APR rASA")
    ax[0].set_title("(a) global size explains little")
    ax[0].legend(frameon=False, loc="lower right")

    # (b) exposure gain vs deformation: the R_g-regression prediction and the
    # directly measured affine-coordinate response (Experiment A)
    Dg = np.linspace(0, 0.9, 200)
    u = np.log((1 + Dg) / (1 - Dg))
    s = ped["sensitivity"]["VQIINK"]
    sd = ped["aprs"]["VQIINK"]["motif_rsa_sd"]
    quad = (8 / 9) * Dg ** 2
    exact = np.sqrt((np.exp(4 * u / 3) + 2 * np.exp(-2 * u / 3)) / 3) - 1
    ax[1].plot(Dg, 100 * exact * abs(s["slope"]) * ped["rg_mean"] / sd,
               color="C2", label="regression prediction")

    aff = json.load(open(ROOT / "outputs/affine/affine_exposure.json"))
    print(f"  affine panel: n={aff['n_conformers']} conformers")
    DD, YY, YE = [], [], []
    for key in ("0.20", "0.30", "0.50"):
        d_i = np.array([r["affine"][key]["VQIINK"] - r["base"]["VQIINK"]
                        for r in aff["per_conformer"]])
        lo, med, hi = np.percentile(d_i, [25, 50, 75])
        DD.append(float(key))
        YY.append(100 * med / sd)
        YE.append([100 * (med - lo) / sd, 100 * (hi - med) / sd])
    ax[1].errorbar(DD, YY, yerr=np.array(YE).T, fmt="o", ms=4.5, color="C3",
                   capsize=2, lw=0.8,
                   label="affine coords, median $\\pm$ IQR")
    ax[1].set_xlabel("deformation $D$")
    ax[1].set_ylabel("VQIINK gain (% of ensemble SD)")
    ax[1].set_title("(b) chain extension: measured vs inferred")
    ax[1].legend(frameon=False, loc="upper left", handlelength=1.4,
                 fontsize=5.8)
    ax[1].set_xlim(0, 0.62)
    ax[1].set_ylim(-10, 130)

    # (c) channel budget at D = 0.5, read from the analysis records so the
    # panel cannot drift from the text
    ap = ["VQIINK", "VQIVYK"]
    by_key = {}
    for row in ana["exposure_shift"]:
        if row["kinematics"] == "exact_3d":
            by_key[(row["apr"], round(row["D"], 3))] = 100 * row["fraction_of_sd"]
    geo = [by_key[(a, 0.500)] for a in ap]
    aff05 = [100 * aff["experiment_A_affine"]["0.50"]["motifs"][a]["measured_mean"]
             / ped["aprs"][a]["motif_rsa_sd"] for a in ap]
    con25 = [100 * 0.25 * abs(ped["aprs"][a]["rg_adjusted_engagement_coef"])
             / ped["aprs"][a]["motif_rsa_sd"] for a in ap]
    con25_raw = [100 * 0.25 * ped["aprs"][a]["stratified_gap"]
                 / ped["aprs"][a]["motif_rsa_sd"] for a in ap]
    x = np.arange(2)
    w = 0.26
    ax[2].bar(x - w, geo, w, color="C0", label="extension, regression")
    ax[2].bar(x, aff05, w, color="C0", alpha=0.45,
              label="extension, affine coords")
    ax[2].bar(x + w, con25, w, color="C3", label="contacts, adjusted")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(ap)
    ax[2].set_ylabel("gain (% of ensemble SD)")
    ax[2].set_title("(c) budget at $D$=0.5")
    ax[2].legend(frameon=False, loc="upper left", handlelength=1.0,
                 fontsize=5.8)
    ax[2].set_ylim(0, 130)

    # (d) contact dose-response at 5 A
    blk = aff["experiment_B_contacts"]["5"]
    for mname, c in zip(ap, ("C0", "C1")):
        bins = blk[mname]["bins"]
        labels = [k for k in ("0", "1", "2", "3+") if k in bins]
        xv = [("0", "1", "2", "3+").index(k) for k in labels]
        yv = [bins[k]["mean_rsa"] for k in labels]
        ax[3].plot(xv, yv, "o-", ms=3.6, color=c, lw=0.9,
                   label=f"{mname} ({blk[mname]['slope_per_contact']:+.3f}/contact)")
    ax[3].set_xticks(range(4))
    ax[3].set_xticklabels(["0", "1", "2", "3+"])
    ax[3].set_xlabel("non-local contact partners")
    ax[3].set_ylabel("APR rASA")
    ax[3].set_title("(d) contact dose--response")
    ax[3].legend(frameon=False, loc="upper right", handlelength=1.2,
                 fontsize=5.8)
    ax[3].set_ylim(0.50, 0.72)

    fig.tight_layout(pad=0.5, w_pad=0.8, h_pad=0.7)
    fig.savefig(OUTDIR / "fig2_exposure_channels.png", dpi=600,
                bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# figure 3: mutation analysis
# --------------------------------------------------------------------------
def fig3():
    mut = json.load(open(ROOT / "outputs/mutation/mutation_sasa_n75.json"))
    pc = mut["per_conformer"]
    ap = ["VQIINK", "VQIVYK"]
    states = ["wt", "P301L", "dK280"]

    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.35))

    wt = np.array([p["audit"]["VQIINK_matched_275_279_rsa_wt"] for p in pc])
    dk = np.array([p["audit"]["VQIINK_matched_275_279_rsa_dK280"] for p in pc])
    lim = [min(wt.min(), dk.min()) - 0.02, max(wt.max(), dk.max()) + 0.02]
    ax[0].plot(lim, lim, "k--", lw=0.7)
    ax[0].plot(wt, dk, "o", ms=2.6, color="C2", alpha=0.85, mew=0)
    ax[0].set_xlim(lim)
    ax[0].set_ylim(lim)
    ax[0].set_xlabel("WT rASA (275--279)", fontsize=7)
    ax[0].set_ylabel(r"$\Delta$K280 rASA", fontsize=7)
    ax[0].set_title("(a) paired conformers", fontsize=7)
    ax[0].text(0.05, 0.92, "75/75 above identity", transform=ax[0].transAxes,
               fontsize=6.2)

    delta = np.array([p["audit"]["VQIINK_matched_delta"] for p in pc])
    ax[1].hist(delta, bins=16, range=(0, 0.07), color="C2", alpha=0.85,
               edgecolor="k", lw=0.3)
    ax[1].axvline(delta.mean(), color="k", lw=0.9)
    ax[1].set_xlabel(r"$\Delta$rASA per conformer", fontsize=7)
    ax[1].set_ylabel("conformers")
    ax[1].set_title("mean +0.033", fontsize=7)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUTDIR / "fig3_mutation.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()

    # LaTeX resolves \graphicspath{figures/} relative to the manuscript
    # directory, so keep that copy identical to the generated one; otherwise
    # the PDF silently embeds stale panels.
    import shutil
    mirror = ROOT / "manuscript" / "figures"
    if mirror.is_dir():
        for png in sorted(OUTDIR.glob("*.png")):
            shutil.copy2(png, mirror / png.name)

    print("wrote", *sorted(p.name for p in OUTDIR.glob("*.png")), sep="\n  ")

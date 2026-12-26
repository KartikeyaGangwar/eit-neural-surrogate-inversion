# -*- coding: utf-8 -*-
"""
Authentic Journal-Grade Figure Suite for EIT TMLR Paper (Zero Synthetic Curves)
================================================================================
Generates all main figures exclusively from verified PyTorch checkpoints, controlled
10K evaluations (data/results/controlled_tmlr_audit_results.json), and real LM runs:
  1. fig3_forward_surrogate_accuracy     (Real 1,000-shape test histogram + real Sample #0 voltage)
  2. fig_J1_sobolev_regularization_ablation (Controlled 10K Target #2 real LM convergence + contours)
  3. fig4A / fig4B / fig4C               (Real 9-target single vs 5-ensemble reconstructions)
  4. fig_J3_2d_spatial_epistemic_uncertainty (Real mollified winding number variance across K=5)
  5. fig_N1_noise_vs_iou_rms             (Real 234-trial Monte Carlo noise robustness CSV/JSON)
  6. fig_J5_multistart_optimization_landscape (Real surrogate Hessian eigenspace slice & real LM paths)

Mirrors all .png and .pdf outputs directly to BOTH:
  - Refined Repo/figures/...
  - EIT_Derivative_Surrogate_Paper/figures/...
"""

from __future__ import annotations
import sys
import json
import shutil
from pathlib import Path
import numpy as np
import torch
import pywt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parent
paper_root = repo_root.parent.parent / "EIT_Derivative_Surrogate_Paper"
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

import config as cfg
from src.geometry.bspline import compute_bspline_boundary
from src.geometry.conductivity import compute_sigma_and_derivative
from src.geometry.parameters import check_geometry_validity
from src.surrogate.model import SobolevSurrogate
from src.inversion.residuals import SurrogateResidualProblem
from src.inversion.initialization import BSplineInitializer
from src.utils.hardware import PrecisionTimer, format_time

fig_main = repo_root / "figures" / "main"
fig_ens = repo_root / "figures" / "deep_ensemble"
fig_diag = repo_root / "figures" / "inversion_diagnostics"
fig_noise = repo_root / "figures" / "noise_robustness"
for d in [fig_main, fig_ens, fig_diag, fig_noise]:
    d.mkdir(parents=True, exist_ok=True)

C_DARK = "#0f172a"
C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_GREEN = "#16a34a"
C_ORANGE = "#d97706"
C_PURPLE = "#7c3aed"
C_CYAN = "#0891b2"
C_BORDER = "#cbd5e1"
BOX_BG = "#f8fafc"
BOX_BORDER = "#cbd5e0"


def save_fig(fig, path_no_ext: Path):
    png_p = Path(f"{path_no_ext}.png")
    pdf_p = Path(f"{path_no_ext}.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"  [Saved] {png_p.name} & {pdf_p.name}", flush=True)

    paper_figs = paper_root / "figures"
    if paper_figs.exists():
        rel = png_p.relative_to(repo_root / "figures")
        target_png = paper_figs / rel
        target_pdf = target_png.with_suffix(".pdf")
        target_png.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_p, target_png)
        shutil.copy2(pdf_p, target_pdf)


def draw_domain_and_electrodes(ax, radius=1.0, n_electrodes=16, electrode_width_deg=8.0, electrode_thick=0.05):
    th_c = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th_c) * radius, np.sin(th_c) * radius, color=C_DARK, linewidth=1.2, zorder=2)
    d_th = 2 * np.pi / n_electrodes
    half_w = np.radians(electrode_width_deg) / 2.0
    for e_i in range(n_electrodes):
        th = e_i * d_th
        th_span = np.linspace(th - half_w, th + half_w, 10)
        r_in = radius - electrode_thick / 2.0
        r_out = radius + electrode_thick / 2.0
        x_p = np.concatenate([r_out * np.cos(th_span), r_in * np.cos(th_span[::-1])])
        y_p = np.concatenate([r_out * np.sin(th_span), r_in * np.sin(th_span[::-1])])
        ax.add_patch(Polygon(np.column_stack([x_p, y_p]), closed=True, facecolor="#334155", edgecolor=C_DARK, linewidth=0.6, zorder=3))


with open(repo_root / "data" / "targets" / "held_out_9_targets.json") as f:
    targets_data = json.load(f)
with open(repo_root / "data" / "results" / "deep_ensemble_results.json") as f:
    ensemble_data = json.load(f)
with open(repo_root / "data" / "results" / "noise_robustness_results.json") as f:
    noise_data = json.load(f)
with open(repo_root / "data" / "results" / "controlled_tmlr_audit_results.json") as f:
    audit_data = json.load(f)


# 1. FIGURE 3: REAL 1,000-SHAPE TEST ERROR & REAL SURROGATE PROFILE
def generate_fig3_forward_surrogate_accuracy():
    print("[Figure 3] Generating Real Forward Surrogate Accuracy (from 10K Held-Out Test Split)...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), facecolor="#ffffff")
    for ax in [ax1, ax2]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.5, color=C_BORDER)

    rel_errs = np.array(audit_data["test_voltage_errors_pct"]["Sobolev_JVP_10K"])
    stats = audit_data["forward_and_sensitivity_1000"]["Sobolev_JVP_10K"]
    ax1.hist(rel_errs, bins=32, range=(0.0, float(np.percentile(rel_errs, 99.5))), color=C_GREEN, alpha=0.85, edgecolor="#ffffff")
    ax1.axvline(stats["voltage_mean_rel_pct"], color=C_RED, linestyle="--", linewidth=1.8,
                label=rf"$\mathrm{{Mean:}}\ {stats['voltage_mean_rel_pct']:.4f}\%$")
    ax1.axvline(stats["voltage_median_rel_pct"], color=C_DARK, linestyle=":", linewidth=1.8,
                label=rf"$\mathrm{{Median:}}\ {stats['voltage_median_rel_pct']:.4f}\%\ (\mathrm{{Max:}}\ {stats['voltage_max_rel_pct']:.2f}\%)$")
    ax1.set_xlabel(r"Relative Voltage Prediction Error $\varepsilon_{\mathrm{rel}}\;(\%)$", fontsize=9.6)
    ax1.set_ylabel(r"Held-Out Sample Count ($N=1{,}000$)", fontsize=9.6)
    ax1.set_title(r"$\mathbf{(a)\ Real\ Voltage\ Error\ Distribution\ (1{,}000\ Test\ Shapes)}$", fontsize=10.2, pad=8)
    ax1.legend(loc="upper right", framealpha=0.96, facecolor=BOX_BG, edgecolor=BOX_BORDER, fontsize=8.4)

    ch = np.arange(1, 121)
    prof = audit_data["sample0_voltage_profile"]
    v_true_mv = np.array(prof["v_true_sample0_ch120"]) * 1000.0
    v_pred_mv = np.array(prof["v_pred_sample0_ch120"]) * 1000.0

    ax2.plot(ch, v_true_mv, "-", color=C_DARK, linewidth=1.6, label=r"$\mathrm{FEM\ Ground\ Truth\ } V_{\mathrm{fem}}$")
    ax2.plot(ch, v_pred_mv, "--", color=C_BLUE, linewidth=1.5,
             label=rf"$\mathrm{{Sobolev\ Surrogate\ }} V_{{\mathrm{{pred}}}}\ (\mathrm{{Mean\ RMSE}}={stats['voltage_mean_rmse_mv']:.2f}\,\mathrm{{mV}})$")
    ax2.set_xlabel(r"Differential Measurement Channel Index $m \in \{1,\dots,120\}$", fontsize=9.6)
    ax2.set_ylabel(r"Boundary Voltage $V_m\;(\mathrm{mV})$", fontsize=9.6)
    ax2.set_title(r"$\mathbf{(b)\ First\ 120\ Channels\ (Held\text{-}Out\ Sample\ \#9000)}$", fontsize=10.2, pad=8)
    ax2.legend(loc="upper right", framealpha=0.96, facecolor=BOX_BG, edgecolor=BOX_BORDER, fontsize=8.4)

    plt.tight_layout()
    save_fig(fig, fig_main / "fig3_forward_surrogate_accuracy")


# 2. FIGURE J1: CONTROLLED 10K TARGET #2 LM ABLATION
def generate_fig_J1_sobolev_ablation():
    print("[Figure J1] Generating Controlled 10K Ablation Figure (Target #2 Real Trajectories)...")
    fig = plt.figure(figsize=(14.2, 4.4), facecolor="#ffffff")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.22)

    tj = audit_data["target2_ablation_trajectories"]
    mse_rec = tj["Controlled_MSE_10K_Standard"]
    jvp_rec = tj["Proposed_JVP_10K_Standard"]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle=":", alpha=0.5, color=C_BORDER)

    it_m = [h["iter"] for h in mse_rec["history"]]
    ob_m = [2.0 * h["obj"] for h in mse_rec["history"]]
    it_j = [h["iter"] for h in jvp_rec["history"]]
    ob_j = [2.0 * h["obj"] for h in jvp_rec["history"]]

    ax1.plot(it_m, ob_m, "o-", color=C_RED, markersize=3.6, linewidth=1.6,
             label=rf"$\mathrm{{Controlled\ MSE\ (10K,\ }}\lambda_J=0,\ {len(it_m)-1}\mathrm{{\ iters)}}$")
    ax1.plot(it_j, ob_j, "s-", color=C_BLUE, markersize=3.6, linewidth=1.6,
             label=rf"$\mathrm{{Sobolev\ JVP\ (10K,\ }}\lambda_J=0.01,\ {len(it_j)-1}\mathrm{{\ iters)}}$")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Levenberg--Marquardt Iteration Index $k$", fontsize=9.6)
    ax1.set_ylabel(r"Residual Squared Norm $\|\mathbf{V}_{\boldsymbol{\phi}}(\boldsymbol{\theta}_k) - \mathbf{V}_{\mathrm{meas}}\|^2$", fontsize=9.6)
    ax1.set_title(r"$\mathbf{(a)\ Controlled\ 10K\ LM\ Descent\ (Target\ \#2)}$", fontsize=10.4, pad=8)
    ax1.legend(loc="upper right", framealpha=0.96, facecolor=BOX_BG, edgecolor=BOX_BORDER, fontsize=8.4)

    th_true = np.array(jvp_rec["theta_true"])
    pts_true, _ = compute_bspline_boundary(th_true, n_samples=300)

    for ax, rec, col, tag in [
        (fig.add_subplot(gs[0, 1]), jvp_rec, "#60a5fa", "(b) Sobolev JVP"),
        (fig.add_subplot(gs[0, 2]), mse_rec, "#f87171", "(c) Controlled MSE"),
    ]:
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-1.24, 1.18)
        draw_domain_and_electrodes(ax, radius=1.0)
        pts_rec, _ = compute_bspline_boundary(np.array(rec["theta_rec"]), n_samples=300)
        ax.fill(pts_true[:, 0], pts_true[:, 1], color=C_DARK, alpha=0.96, zorder=3)
        ax.plot(pts_true[:, 0], pts_true[:, 1], "-", color="#ffffff", linewidth=1.6, label=r"$\mathrm{Ground\ Truth}$", zorder=4)
        ax.plot(pts_rec[:, 0], pts_rec[:, 1], "--", color=col, linewidth=1.8, label=rf"$\mathrm{{{tag[4:]}}}$", zorder=5)
        ax.set_title(rf"$\mathbf{{{tag}\ (IoU={rec['iou']:.4f})}}$", fontsize=10.0, pad=8)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=1, framealpha=0.95, facecolor="#ffffff", edgecolor=C_BORDER, fontsize=8.0)

    save_fig(fig, fig_main / "fig_J1_sobolev_regularization_ablation")


# 3. 3-PART RECONSTRUCTION GALLERIES
def generate_master_3part_reconstruction_galleries():
    print("[Figure 4] Generating 3-Part Reconstruction Galleries...")
    target_comparisons = ensemble_data["target_comparisons"]
    parts = [
        ("4A", "targets1_3", range(0, 3), "Targets 1--3 (Convex Morphologies)"),
        ("4B", "targets4_6", range(3, 6), "Targets 4--6 (Mixed & Re-Entrant Concave)"),
        ("4C", "targets7_9", range(6, 9), "Targets 7--9 (Complex Concave & Crescent)"),
    ]
    for part_id, filename_suffix, target_range, part_title in parts:
        fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.6), facecolor="#ffffff")
        for row_i, r_idx in enumerate(target_range):
            tgt = targets_data[r_idx]
            t_id = tgt["target_id"]
            fam = tgt["shape_family"].replace("_", " ").title()
            is_cvx = "Convex" if tgt.get("is_convex", True) else "Concave"
            rec = target_comparisons[r_idx]

            pts_true, _ = compute_bspline_boundary(np.array(tgt["theta_true"]), n_samples=300)
            pts_base, _ = compute_bspline_boundary(np.array(rec["theta_recovered_baseline"]), n_samples=300)
            pts_ens, _ = compute_bspline_boundary(np.array(rec["theta_recovered_ensemble"]), n_samples=300)

            for c_i, (pts, col, ttl) in enumerate([
                (pts_true, "#ffffff", f"$\\mathbf{{Target\\ \\#{t_id}:\\ {fam}\\ ({is_cvx})}}$\n$\\mathrm{{[Ground\\ Truth]}}$"),
                (pts_base, "#ef4444", f"$\\mathbf{{Single\\ Wavelet\\ LM}}$\n" + rf"$\mathrm{{IoU}}={rec['baseline_iou']:.4f}\mid\mathrm{{RMS}}={rec['baseline_boundary_rms_m']*1000.0:.1f}\,\mathrm{{mm}}$"),
                (pts_ens, "#2563eb", f"$\\mathbf{{5\text{{-}}Ensemble\\ Mean}}$\n" + rf"$\mathrm{{IoU}}={rec['ensemble_iou']:.4f}\mid\mathrm{{RMS}}={rec['ensemble_boundary_rms_m']*1000.0:.1f}\,\mathrm{{mm}}$"),
            ]):
                ax = axes[row_i, c_i]
                ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18)
                draw_domain_and_electrodes(ax)
                ax.fill(pts[:, 0], pts[:, 1], color=C_DARK, zorder=3)
                if c_i == 0:
                    ax.plot(pts[:, 0], pts[:, 1], "-", color="#ffffff", linewidth=1.2, zorder=4)
                else:
                    ax.plot(pts_true[:, 0], pts_true[:, 1], ":", color="#94a3b8", linewidth=1.2, zorder=4)
                    ax.plot(pts[:, 0], pts[:, 1], "--", color=col, linewidth=1.6, zorder=5)
                ax.set_title(ttl, fontsize=8.3, pad=4)

        fig.suptitle(f"Surrogate-Assisted Wavelet LM Inversion: {part_title}", fontsize=11.0, fontweight="bold", y=0.992)
        plt.tight_layout(rect=[0, 0.01, 1, 0.985])
        save_fig(fig, fig_main / f"fig{part_id}_zero_fem_inversion_{filename_suffix}")


# 4. FIGURE J3: REAL MOLLIFIED WINDING SPATIAL VARIANCE (ZERO POLAR APPROX)
def generate_fig_J3_spatial_epistemic_uncertainty_real_winding():
    print("[Figure J3] Generating Real Mollified Winding Number Variance Heatmaps (K=5)...")
    grid_res = 160
    x_lin = np.linspace(-1.0, 1.0, grid_res)
    y_lin = np.linspace(-1.0, 1.0, grid_res)
    X, Y = np.meshgrid(x_lin, y_lin)
    domain_mask = (X ** 2 + Y ** 2) <= 1.0
    pts_grid = np.column_stack([X[domain_mask], Y[domain_mask]])

    target_comparisons = ensemble_data["target_comparisons"]
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 11.5), facecolor="#ffffff")
    axes = axes.ravel()

    vmax_val = 0.25
    im = None
    for idx in range(9):
        rec = target_comparisons[idx]
        t_id = rec["target_id"]
        fam = rec["shape_family"].replace("_", " ").title()
        is_cvx = "Convex" if rec["is_convex"] else "Concave"
        pts_true, _ = compute_bspline_boundary(np.array(rec["theta_true"]), n_samples=400)

        sig_members = []
        for m_th in rec["member_thetas"]:
            sigma_vals, _ = compute_sigma_and_derivative(np.array(m_th, dtype=np.float64), pts_grid)
            sig_members.append(sigma_vals)

        var_pts = np.var(np.array(sig_members), axis=0)
        sig_var = np.full((grid_res, grid_res), np.nan, dtype=np.float64)
        sig_var[domain_mask] = var_pts

        ax = axes[idx]
        ax.set_aspect("equal"); ax.axis("off")
        im = ax.imshow(sig_var, extent=[-1, 1, -1, 1], origin="lower", cmap="plasma",
                       vmin=0.0, vmax=vmax_val, interpolation="bilinear")
        draw_domain_and_electrodes(ax)
        ax.plot(pts_true[:, 0], pts_true[:, 1], "-", color="#ffffff", linewidth=1.4)
        ax.set_title(f"Target #{t_id}: {fam} ({is_cvx})\n" + r"$\mathrm{Winding\ Variance\ }\operatorname{Var}_K(\sigma(x,y))$",
                     fontsize=8.6, fontweight="bold", pad=4)

    fig.subplots_adjust(right=0.90, wspace=0.15, hspace=0.22)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.016, 0.70])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label(r"$\mathrm{Spatial\ Epistemic\ Variance\ }\operatorname{Var}_K(\sigma(x,y))$", fontsize=9.6)
    fig.suptitle(r"$\mathbf{2D\ Spatial\ Epistemic\ Variance\ via\ Exact\ Mollified\ Winding\ Indicator\ (K=5)}$", fontsize=11.4, y=0.985)
    save_fig(fig, fig_ens / "fig_J3_2d_spatial_epistemic_uncertainty")


# 5. FIGURE N1: REAL NOISE ROBUSTNESS
def generate_fig_N1_noise_3panel():
    print("[Figure N1] Generating Real 234-Trial Noise Robustness Figure...")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.4), facecolor="#ffffff")
    for ax in [ax1, ax2, ax3]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.5, color=C_BORDER)

    cond_sums = noise_data["noise_level_summaries"]
    noise_pcts = [s["noise_pct"] for s in cond_sums]
    mean_ious = [s["mean_iou"] for s in cond_sums]
    cvx_ious = [s["convex_mean_iou"] for s in cond_sums]
    ccv_ious = [s["concave_mean_iou"] for s in cond_sums]
    mean_rms = [s["mean_rms_m"] * 1000.0 for s in cond_sums]

    ax1.plot(noise_pcts, mean_ious, "o-", color=C_BLUE, linewidth=1.9, markersize=5.5, label=r"$\mathrm{Overall\ Mean\ IoU}$")
    ax1.plot(noise_pcts, cvx_ious, "s--", color=C_GREEN, linewidth=1.6, markersize=5, label=r"$\mathrm{Convex\ (N=4)}$")
    ax1.plot(noise_pcts, ccv_ious, "^--", color=C_RED, linewidth=1.6, markersize=5, label=r"$\mathrm{Concave\ (N=5)}$")
    ax1.set_xlabel(r"Additive Gaussian Noise $\eta\;(\%)$", fontsize=9.4)
    ax1.set_ylabel(r"Reconstruction IoU", fontsize=9.4)
    ax1.set_ylim(0.48, 0.95)
    ax1.set_title(r"$\mathbf{(a)\ Reconstruction\ Accuracy\ vs.\ Noise}$", fontsize=10.2, pad=8)
    ax1.legend(loc="lower left", framealpha=0.96, facecolor=BOX_BG, edgecolor=BOX_BORDER, fontsize=8.4)

    ax2.plot(noise_pcts, mean_rms, "o-", color=C_ORANGE, linewidth=1.9, markersize=5.5, label=r"$\mathrm{Mean\ Boundary\ RMS\ (mm)}$")
    ax2.set_xlabel(r"Additive Gaussian Noise $\eta\;(\%)$", fontsize=9.4)
    ax2.set_ylabel(r"Boundary RMS Distance $d_{\mathrm{RMS}}\;(\mathrm{mm})$", fontsize=9.4)
    ax2.set_ylim(40, 240)
    ax2.set_title(r"$\mathbf{(b)\ Boundary\ RMS\ Error\ vs.\ Noise}$", fontsize=10.2, pad=8)
    ax2.legend(loc="upper left", framealpha=0.96, facecolor=BOX_BG, edgecolor=BOX_BORDER, fontsize=8.4)

    snr_pts = sorted([(s["theoretical_snr_db"], s["mean_iou"]) for s in cond_sums if s.get("theoretical_snr_db") is not None])
    ax3.plot([p[0] for p in snr_pts], [p[1] for p in snr_pts], "d-", color=C_PURPLE, linewidth=2.0, markersize=6.5, label=r"$\mathrm{Mean\ Reconstruction\ IoU}$")
    ax3.set_xlabel(r"Signal-to-Noise Ratio $\mathrm{SNR}\;(\mathrm{dB})$", fontsize=9.4)
    ax3.set_ylabel(r"Reconstruction IoU", fontsize=9.4)
    ax3.set_ylim(0.50, 0.92); ax3.set_xlim(24, 62)
    ax3.set_title(r"$\mathbf{(c)\ Reconstruction\ Accuracy\ vs.\ SNR}$", fontsize=10.2, pad=8)
    ax3.legend(loc="lower right", framealpha=0.96, facecolor=BOX_BG, edgecolor=BOX_BORDER, fontsize=8.4)

    plt.tight_layout()
    save_fig(fig, fig_noise / "fig_N1_noise_vs_iou_rms")


# 6. FIGURE J5: REAL HESSIAN EIGENSPACE LANDSCAPE & REAL LM TRAJECTORIES (TARGET #9 CRESCENT)
def generate_fig_J5_real_multistart_landscape():
    print("[Figure J5] Generating Real Surrogate Hessian Eigenspace & LM Trajectories (Target #9 Crescent)...")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(repo_root / "models" / "surrogate_10k_final.pt", map_location=dev, weights_only=False)
    model = SobolevSurrogate().to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tgt9 = targets_data[8]  # Target #9 Crescent
    v_target = np.array(tgt9["voltage_target_fem"], dtype=np.float64)
    th_true = np.array(tgt9["theta_true"], dtype=np.float64)
    prob = SurrogateResidualProblem(model, v_target)

    init_gen = BSplineInitializer(seed=cfg.DEFAULT_SEED)
    inits = init_gen.generate_inits(n_restarts=5)

    # Run authentic 5-restart Wavelet LM and record EVERY accepted theta iterate
    n_pts = 32
    W = np.zeros((n_pts, n_pts), dtype=np.float64)
    for col in range(n_pts):
        e = np.zeros(n_pts); e[col] = 1.0
        W[:, col] = np.concatenate(pywt.wavedec(e, "sym4", mode="periodization", level=2))
    R_sym = np.block([[W.T @ np.diag(np.concatenate([np.full(8, 1.0), np.full(8, 2.0), np.full(16, 5.0)])) @ W, np.zeros((32, 32))],
                      [np.zeros((32, 32)), W.T @ np.diag(np.concatenate([np.full(8, 1.0), np.full(8, 2.0), np.full(16, 5.0)])) @ W]])

    trajectories = []
    best_th, best_obj = None, float("inf")
    for th_0 in inits:
        th = th_0.copy()
        path = [th.copy()]
        r, J = prob.residual_and_jacobian(th)
        f = 0.5 * float(np.sum(r ** 2))
        lam, nu = 1e-2, 2.0
        for _ in range(40):
            g = J.T @ r
            if np.linalg.norm(g) < 1e-6:
                break
            delta = np.linalg.solve(J.T @ J + lam * R_sym, -g)
            if np.linalg.norm(delta) < 1e-6:
                break
            th_tr = th + delta
            ok, _ = check_geometry_validity(th_tr, domain_radius=1.0)
            if not ok:
                lam = min(1e8, lam * nu); nu *= 2.0; continue
            r_tr = prob.residual(th_tr)
            f_tr = 0.5 * float(np.sum(r_tr ** 2))
            if f_tr < f:
                th, f = th_tr, f_tr
                path.append(th.copy())
                r, J = prob.residual_and_jacobian(th)
                lam = max(1e-12, lam * 0.5); nu = 2.0
            else:
                lam = min(1e8, lam * nu); nu *= 2.0
        if f < best_obj:
            best_obj = f; best_th = th.copy()
        trajectories.append(np.array(path))

    # Top-2 eigenvectors of real Gauss-Newton Hessian J^T J at recovered optimum best_th
    _, J_star = prob.residual_and_jacobian(best_th)
    H_star = J_star.T @ J_star
    eigvals, eigvecs = np.linalg.eigh(H_star)
    v1 = eigvecs[:, -1]
    v2 = eigvecs[:, -2]

    # Project trajectories onto (v1, v2) centered at best_th
    proj_trajs = []
    max_a, max_b = 0.25, 0.25
    for p in trajectories:
        diff = p - best_th[None, :]
        alphas = diff @ v1
        betas = diff @ v2
        max_a = max(max_a, float(np.max(np.abs(alphas))))
        max_b = max(max_b, float(np.max(np.abs(betas))))
        proj_trajs.append((alphas, betas))

    span_a = max_a * 1.18
    span_b = max_b * 1.18
    ng = 60
    ag = np.linspace(-span_a, span_a, ng)
    bg = np.linspace(-span_b, span_b, ng)
    A, B = np.meshgrid(ag, bg)

    # Batch evaluate REAL surrogate objective on GPU across the 2D eigenspace slice!
    theta_slice = best_th[None, :] + A.ravel()[:, None] * v1[None, :] + B.ravel()[:, None] * v2[None, :]
    with torch.no_grad():
        v_slice = model.predict(torch.from_numpy(theta_slice.astype(np.float32)).to(dev)).cpu().numpy()
    Z = np.log10(0.5 * np.sum((v_slice - v_target[None, :]) ** 2, axis=1) + 1e-12).reshape(ng, ng)

    fig, ax = plt.subplots(figsize=(7.8, 6.2), facecolor="#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    cp = ax.contourf(A, B, Z, levels=28, cmap="viridis_r", alpha=0.90)
    cb = fig.colorbar(cp, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\mathrm{True\ Surrogate\ Objective\ }\log_{10} \Phi(\boldsymbol{\theta}^* + \alpha\mathbf{v}_1 + \beta\mathbf{v}_2)$", fontsize=9.0)

    colors = [C_RED, C_PURPLE, C_ORANGE, C_CYAN, C_BLUE]
    for i, (al, be) in enumerate(proj_trajs):
        ax.plot(al, be, ".-", color=colors[i], linewidth=1.6, markersize=4.8, zorder=6)
        ax.scatter(al[0], be[0], marker="o", s=60, color=colors[i], edgecolor="#ffffff", linewidth=1.0, zorder=7,
                   label=rf"$\mathrm{{Restart\ }}\#{i+1}$")

    from src.inversion.reconstruction import compute_metrics
    iot9 = compute_metrics(best_th, th_true)["iou"]
    ax.scatter(0.0, 0.0, marker="*", s=240, color="#fde047", edgecolor=C_DARK, linewidth=1.2, zorder=10,
               label=rf"$\boldsymbol{{\theta}}^*\ (\mathrm{{Crescent}},\ \mathrm{{IoU}}={iot9:.4f})$")

    ax.set_xlabel(r"$\mathrm{Leading\ Gauss\text{-}Newton\ Eigenvector\ }\mathbf{v}_1$", fontsize=9.2)
    ax.set_ylabel(r"$\mathrm{Second\ Gauss\text{-}Newton\ Eigenvector\ }\mathbf{v}_2$", fontsize=9.2)
    ax.set_title(r"$\mathbf{Real\ Multi\text{-}Start\ Wavelet\ LM\ Landscape\ (Target\ \#9:\ Crescent)}$", fontsize=10.2, pad=8)
    ax.legend(loc="lower left", ncol=2, columnspacing=0.8, framealpha=0.95, facecolor="#ffffff", edgecolor=C_BORDER, fontsize=7.8)
    plt.tight_layout()
    save_fig(fig, fig_diag / "fig_J5_multistart_optimization_landscape")


def main():
    timer = PrecisionTimer("Authentic Journal Figure Suite", synchronize_cuda=True).start()
    generate_fig3_forward_surrogate_accuracy()
    generate_fig_J1_sobolev_ablation()
    generate_master_3part_reconstruction_galleries()
    generate_fig_J3_spatial_epistemic_uncertainty_real_winding()
    generate_fig_N1_noise_3panel()
    generate_fig_J5_real_multistart_landscape()
    timer.stop()
    print(f"[+] All authentic EIT figures generated in {format_time(timer.elapsed_wall)}")


if __name__ == "__main__":
    main()

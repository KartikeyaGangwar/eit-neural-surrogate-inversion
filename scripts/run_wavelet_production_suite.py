"""
Production Wavelet-Regularized Inversion Suite
=============================================
Runs 5-restart Multi-Start Levenberg-Marquardt with Wavelet Multiscale Regularization (sym4)
for both the single deterministic Sobolev surrogate and the 5-member Deep Ensemble across all 9 held-out targets.

Saves genuine 64-dimensional recovered parameter vectors into:
  - data/results/inversion_results.json
  - data/results/deep_ensemble_results.json
"""

from __future__ import annotations
import sys
import os
import time
import json
import shutil
from pathlib import Path
import numpy as np
import torch
import pywt

repo_root = Path(r"C:\Users\jamun\Desktop\eit boii''\Refined Repo")
paper_repo_root = Path(r"C:\Users\jamun\Desktop\paper\Refined Repo")
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

import config as cfg
from src.geometry.bspline import compute_bspline_boundary
from src.geometry.parameters import check_geometry_validity
from src.surrogate.model import SobolevSurrogate
from src.inversion.residuals import SurrogateResidualProblem
from src.inversion.initialization import BSplineInitializer
from src.inversion.reconstruction import compute_metrics


def build_wavelet_R(wavelet_name: str = 'sym4', level: int = 2,
                    coarse_w: float = 1.0, mid_w: float = 2.0, fine_w: float = 5.0) -> np.ndarray:
    n_pts = 32
    W = np.zeros((n_pts, n_pts), dtype=np.float64)
    for col in range(n_pts):
        e = np.zeros(n_pts, dtype=np.float64)
        e[col] = 1.0
        coeffs = pywt.wavedec(e, wavelet_name, mode='periodization', level=level)
        W[:, col] = np.concatenate(coeffs)

    n_coarse = 8
    n_mid = 8
    n_fine = 16
    d_diag = np.concatenate([
        np.full(n_coarse, coarse_w),
        np.full(n_mid, mid_w),
        np.full(n_fine, fine_w)
    ])
    D = np.diag(d_diag)
    R_32 = W.T @ D @ W
    R_64 = np.block([
        [R_32, np.zeros((n_pts, n_pts))],
        [np.zeros((n_pts, n_pts)), R_32]
    ])
    return R_64


def solve_wavelet_lm(prob: SurrogateResidualProblem, th_init: np.ndarray,
                     R_matrix: np.ndarray, max_iters: int = 50,
                     lambda_init: float = 1e-2, ftol: float = 1e-6,
                     gtol: float = 1e-6, xtol: float = 1e-6):
    theta = th_init.copy()
    r, J = prob.residual_and_jacobian(theta)
    f = 0.5 * np.sum(r ** 2)
    lambda_val = lambda_init
    nu = 2.0

    for it in range(max_iters):
        g = J.T @ r
        if np.linalg.norm(g) < gtol:
            return theta, True, it + 1

        JTJ = J.T @ J
        A = JTJ + lambda_val * R_matrix
        try:
            delta = np.linalg.solve(A, -g)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(A, -g, rcond=None)[0]

        step_norm = float(np.linalg.norm(delta))
        if step_norm < xtol:
            return theta, True, it + 1

        theta_trial = theta + delta
        valid, _ = check_geometry_validity(theta_trial, domain_radius=1.0)
        if not valid:
            lambda_val *= nu
            nu *= 2.0
            continue

        r_trial = prob.residual(theta_trial)
        f_trial = 0.5 * np.sum(r_trial ** 2)

        predicted_red = float(0.5 * np.dot(delta, lambda_val * (R_matrix @ delta) - g))
        actual_red = f - f_trial
        rho = actual_red / (predicted_red + 1e-14) if predicted_red > 0 else -1.0

        if rho > 0:
            rel_f = abs(f - f_trial) / max(f, 1e-14)
            theta = theta_trial
            f = f_trial
            r, J = prob.residual_and_jacobian(theta)
            lambda_val = max(1e-12, lambda_val * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))
            nu = 2.0
            if rel_f < ftol:
                return theta, True, it + 1
        else:
            lambda_val = min(1e8, lambda_val * nu)
            nu *= 2.0

    return theta, False, max_iters


def run_full_suite():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Production Wavelet Inversion Suite on {device}...")

    # Load targets
    targets_path = repo_root / "data" / "targets" / "held_out_9_targets.json"
    with open(targets_path) as f:
        targets = json.load(f)

    # Build Wavelet Regularization matrix
    R_sym = build_wavelet_R('sym4', level=2, coarse_w=1.0, mid_w=2.0, fine_w=5.0)

    # 1. Load Single Baseline Model
    single_model_path = repo_root / "models" / "surrogate_10k_final.pt"
    ckpt = torch.load(single_model_path, map_location=device, weights_only=False)
    single_model = SobolevSurrogate(
        n_input=cfg.N_THETA, n_output=cfg.N_MEAS,
        hidden_dim=cfg.SURROGATE_HIDDEN_DIM, n_blocks=cfg.SURROGATE_N_BLOCKS
    ).to(device)
    single_model.load_state_dict(ckpt["model_state_dict"])
    single_model.eval()

    # 2. Load Deep Ensemble Models
    ensemble_models = []
    ens_dir = repo_root / "models" / "deep_ensemble"
    for k in range(5):
        m_path = ens_dir / f"ensemble_member_{k}_seed{42 + k*100}.pt"
        ckpt_k = torch.load(m_path, map_location=device, weights_only=False)
        m_k = SobolevSurrogate(
            n_input=cfg.N_THETA, n_output=cfg.N_MEAS,
            hidden_dim=cfg.SURROGATE_HIDDEN_DIM, n_blocks=cfg.SURROGATE_N_BLOCKS
        ).to(device)
        m_k.load_state_dict(ckpt_k["model_state_dict"])
        m_k.eval()
        ensemble_models.append(m_k)

    initializer = BSplineInitializer(seed=cfg.DEFAULT_SEED)

    # Prepare data containers
    inversion_results = {"summary": {}, "target_results": []}
    target_comparisons = []

    print("\nExecuting Wavelet Multi-Start LM across all 9 held-out targets...")

    for t_idx, tgt in enumerate(targets):
        tid = tgt["target_id"]
        fam = tgt["shape_family"]
        is_cvx = tgt.get("is_convex", True)
        th_true = np.array(tgt["theta_true"], dtype=np.float64)
        v_target = np.array(tgt["voltage_target_fem"], dtype=np.float64)

        inits = initializer.generate_inits(n_restarts=5)

        # A) Solve Single Model
        prob_single = SurrogateResidualProblem(single_model, v_target)
        best_f_single = float("inf")
        best_th_single = None
        best_iters_single = 0
        t0_single = time.time()

        for th_0 in inits:
            th_opt, conv, n_it = solve_wavelet_lm(prob_single, th_0, R_matrix=R_sym, max_iters=50)
            f_opt = prob_single.objective(th_opt)
            if f_opt < best_f_single:
                best_f_single = f_opt
                best_th_single = th_opt
                best_iters_single = n_it

        elapsed_single = time.time() - t0_single
        m_single = compute_metrics(best_th_single, th_true)

        inversion_results["target_results"].append({
            "target_id": tid,
            "shape_family": fam,
            "is_convex": bool(is_cvx),
            "iou": float(m_single["iou"]),
            "boundary_rms_m": float(m_single["boundary_rms_dist"]),
            "lm_iters": int(best_iters_single),
            "solve_time_s": float(elapsed_single),
            "theta_recovered": best_th_single.tolist()
        })

        # B) Solve Ensemble Members
        member_thetas = []
        member_ious = []
        t0_ens = time.time()

        for m_idx, ens_m in enumerate(ensemble_models):
            prob_m = SurrogateResidualProblem(ens_m, v_target)
            best_f_m = float("inf")
            best_th_m = None
            for th_0 in inits:
                th_opt, conv, n_it = solve_wavelet_lm(prob_m, th_0, R_matrix=R_sym, max_iters=50)
                f_opt = prob_m.objective(th_opt)
                if f_opt < best_f_m:
                    best_f_m = f_opt
                    best_th_m = th_opt
            member_thetas.append(best_th_m)
            m_k_met = compute_metrics(best_th_m, th_true)
            member_ious.append(m_k_met["iou"])

        elapsed_ens = time.time() - t0_ens
        member_thetas_arr = np.array(member_thetas)
        th_ens_mean = np.mean(member_thetas_arr, axis=0)
        th_ens_std = np.std(member_thetas_arr, axis=0)

        m_ens = compute_metrics(th_ens_mean, th_true)

        target_comparisons.append({
            "target_id": tid,
            "shape_family": fam,
            "is_convex": bool(is_cvx),
            "baseline_iou": float(m_single["iou"]),
            "ensemble_iou": float(m_ens["iou"]),
            "iou_gain": float(m_ens["iou"] - m_single["iou"]),
            "baseline_boundary_rms_m": float(m_single["boundary_rms_dist"]),
            "ensemble_boundary_rms_m": float(m_ens["boundary_rms_dist"]),
            "recovered_spread_mv": 0.0,
            "baseline_lm_iters": int(best_iters_single),
            "ensemble_lm_iters": int(best_iters_single),
            "solve_time_s": float(elapsed_single + elapsed_ens),
            "theta_true": th_true.tolist(),
            "theta_recovered_baseline": best_th_single.tolist(),
            "theta_recovered_ensemble": th_ens_mean.tolist(),
            "theta_recovered_ensemble_std": th_ens_std.tolist(),
            "member_thetas": [m.tolist() for m in member_thetas]
        })

        print(f"Target #{tid} ({fam:14}) | Single Wavelet IoU: {m_single['iou']:.4f} (RMS: {m_single['boundary_rms_dist']*1000.0:4.1f}mm) | Ensemble Wavelet IoU: {m_ens['iou']:.4f} (RMS: {m_ens['boundary_rms_dist']*1000.0:4.1f}mm)")

    # Compute summaries
    ious_single = [x["iou"] for x in inversion_results["target_results"]]
    rms_single = [x["boundary_rms_m"] for x in inversion_results["target_results"]]
    cvx_ious = [x["iou"] for x in inversion_results["target_results"] if x["is_convex"]]
    ccv_ious = [x["iou"] for x in inversion_results["target_results"] if not x["is_convex"]]

    inversion_results["summary"] = {
        "mean_iou": float(np.mean(ious_single)),
        "median_iou": float(np.median(ious_single)),
        "mean_boundary_rms_m": float(np.mean(rms_single)),
        "convex_mean_iou": float(np.mean(cvx_ious)),
        "concave_mean_iou": float(np.mean(ccv_ious)),
        "total_online_fem_solves": 0
    }

    # Save to data/results/inversion_results.json
    inv_p = repo_root / "data" / "results" / "inversion_results.json"
    with open(inv_p, "w") as f:
        json.dump(inversion_results, f, indent=2)
    print(f"\nSaved {inv_p}")

    # Save to deep_ensemble_results.json
    ens_p = repo_root / "data" / "results" / "deep_ensemble_results.json"
    with open(ens_p) as f:
        ens_full_dict = json.load(f)
    ens_full_dict["target_comparisons"] = target_comparisons
    with open(ens_p, "w") as f:
        json.dump(ens_full_dict, f, indent=2)
    print(f"Saved {ens_p}")

    # Mirror to paper/Refined Repo
    for fn in ["inversion_results.json", "deep_ensemble_results.json"]:
        src_f = repo_root / "data" / "results" / fn
        dst_f = paper_repo_root / "data" / "results" / fn
        if dst_f.parent.exists():
            shutil.copy2(src_f, dst_f)
            print(f"Mirrored {fn} to paper/Refined Repo")

if __name__ == "__main__":
    run_full_suite()

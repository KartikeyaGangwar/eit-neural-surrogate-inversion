"""
Wavelet-Regularized Zero-Online-FEM Levenberg-Marquardt Shape Inversion for KIT4 Real Hardware
=============================================================================================
Uses MATLAB Fortran column-major vectorization (.flatten('F')) matching the trained surrogate.
Applies discrete wavelet multiscale regularization (sym4, level 2) across representative targets.
"""

import sys
import os
import math
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
import pywt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from PIL import Image

script_dir = Path(__file__).resolve().parent
ref_repo_root = script_dir.parent
repo_root = ref_repo_root.parent / "eit_bspline_fem"
transfer_code_dir = repo_root / "real_data_corrected/kit4_transfer/code"
sys.path.insert(0, str(transfer_code_dir))

import kit4_config as kcfg
from kit4_real_inversion import KIT4Surrogate, KIT4_GROUND_TRUTH, make_initial_theta, extract_polygon


def build_wavelet_R(wavelet_name: str = 'sym4', level: int = 2,
                    coarse_w: float = 1.0, mid_w: float = 2.5, fine_w: float = 6.0) -> np.ndarray:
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


class WaveletKIT4Inverter:
    def __init__(self, checkpoint_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"=== Initializing Wavelet KIT4 Inverter on {self.device} ===")

        self.model = KIT4Surrogate(in_dim=65, out_dim=1264, hidden_dim=512, num_blocks=3).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.mat_dir = ref_repo_root / "data/kit4_mat_files"
        self.alpha_cal = 68.46596183549174
        self.v_empty_mat = self._load_empty_baseline()
        self.R_matrix = build_wavelet_R('sym4', level=2, coarse_w=1.0, mid_w=2.5, fine_w=6.0)

    def _load_empty_baseline(self) -> np.ndarray:
        mat_path = self.mat_dir / "datamat_1_0.mat"
        data = sio.loadmat(mat_path)
        uel_raw = data["Uel"].flatten('F')
        return uel_raw

    def preprocess_target(self, case_id: str) -> np.ndarray:
        mat_fname = f"datamat_{case_id.replace('.', '_')}.mat"
        mat_path = self.mat_dir / mat_fname
        data = sio.loadmat(mat_path)
        u_meas = data["Uel"].flatten('F')
        diff_raw = u_meas - self.v_empty_mat
        y_real_diff = diff_raw / self.alpha_cal
        return y_real_diff

    def solve_inversion_single_start(
        self,
        y_real_diff: np.ndarray,
        fixed_gamma: float,
        init_theta: np.ndarray,
        max_iter: int = 30,
        mu_init: float = 1e-2
    ):
        theta_k = init_theta.copy()
        mu = mu_init
        y_real_t = torch.from_numpy(y_real_diff).float().to(self.device)

        history = []
        for it in range(max_iter):
            x_k = np.append(theta_k, fixed_gamma)
            x_k_t = torch.from_numpy(x_k).float().to(self.device).requires_grad_(True)

            y_pred_t = self.model(x_k_t)
            r_k_t = y_pred_t - y_real_t
            res_norm = torch.linalg.norm(r_k_t).item()
            history.append(res_norm)

            if res_norm < 1e-5 or (it > 3 and abs(history[-1] - history[-2]) < 1e-6):
                break

            # Forward-mode autodiff Jacobian w.r.t. theta (matches J_rows exactly, ~100x faster)
            def _fwd_theta(th_t):
                x_full = torch.cat([th_t, torch.tensor([fixed_gamma], dtype=th_t.dtype, device=th_t.device)])
                return self.model(x_full)

            theta_t = torch.from_numpy(theta_k).float().to(self.device)
            J_theta = torch.func.jacfwd(_fwd_theta)(theta_t).detach().cpu().numpy()
            r_k = r_k_t.detach().cpu().numpy()

            # WAVELET REGULARIZATION STEP
            JtJ = J_theta.T @ J_theta
            grad = J_theta.T @ r_k
            reg_matrix = JtJ + mu * self.R_matrix
            delta_theta = - np.linalg.solve(reg_matrix, grad)

            # Step trial
            theta_trial = theta_k + delta_theta
            poly_trial = extract_polygon(theta_trial)
            if not poly_trial.is_valid or poly_trial.area < 1e-5:
                mu *= 5.0
                continue

            x_trial = np.append(theta_trial, fixed_gamma)
            x_trial_t = torch.from_numpy(x_trial).float().to(self.device)
            with torch.no_grad():
                y_trial_t = self.model(x_trial_t)
                res_trial = torch.linalg.norm(y_trial_t - y_real_t).item()

            if res_trial < res_norm:
                theta_k = theta_trial
                mu = max(1e-5, mu / 3.0)
            else:
                mu *= 3.0

        final_x = np.append(theta_k, fixed_gamma)
        with torch.no_grad():
            y_final_t = self.model(torch.from_numpy(final_x).float().to(self.device))
        y_final = y_final_t.cpu().numpy()

        r_final = y_final - y_real_diff
        final_res = float(np.linalg.norm(r_final))
        init_res = history[0]
        res_change_pct = float((init_res - final_res) / init_res * 100.0)

        corr = float(np.corrcoef(y_real_diff, y_final)[0, 1])
        ss_res = np.sum((y_real_diff - y_final)**2)
        ss_tot = np.sum((y_real_diff - np.mean(y_real_diff))**2)
        r2 = float(1.0 - ss_res / ss_tot)

        poly_final = extract_polygon(theta_k)
        cx, cy = poly_final.centroid.x, poly_final.centroid.y
        req = math.sqrt(poly_final.area / math.pi)

        return {
            "theta_fitted": theta_k.tolist(),
            "y_pred_fitted": y_final.tolist(),
            "initial_residual_norm": float(init_res),
            "final_residual_norm": float(final_res),
            "residual_change_pct": res_change_pct,
            "pearson_correlation": corr,
            "r2_score": r2,
            "fitted_centroid_x": float(cx),
            "fitted_centroid_y": float(cy),
            "fitted_radius_eq": float(req),
            "n_iterations": len(history)
        }

    def solve_multi_start(self, case_id: str, n_starts: int = 5):
        gt_info = KIT4_GROUND_TRUTH[case_id]
        is_resistive = (gt_info["type"] == "resistive")
        fixed_gamma = -2.0 if is_resistive else 1.5

        y_real_diff = self.preprocess_target(case_id)
        starts = [
            (0.00, 0.00),
            (+0.03, +0.03),
            (-0.03, +0.03),
            (-0.03, -0.03),
            (+0.03, -0.03)
        ]

        restart_results = []
        for s_idx, (cx, cy) in enumerate(starts[:n_starts]):
            init_theta = make_initial_theta(cx, cy, radius=0.03)
            res = self.solve_inversion_single_start(y_real_diff, fixed_gamma, init_theta)
            res["start_idx"] = s_idx
            res["start_centroid"] = (cx, cy)
            restart_results.append(res)

        restart_results.sort(key=lambda r: r["final_residual_norm"])
        best_res = restart_results[0]
        worst_res = restart_results[-1]
        median_res = restart_results[len(restart_results) // 2]

        all_thetas = np.array([r["theta_fitted"] for r in restart_results])
        theta_spread_std = float(np.mean(np.std(all_thetas, axis=0)))

        gt_xc = gt_info["x_c"]
        gt_yc = gt_info["y_c"]
        gt_req = gt_info["radius"]
        fit_xc = best_res["fitted_centroid_x"]
        fit_yc = best_res["fitted_centroid_y"]
        fit_req = best_res["fitted_radius_eq"]

        centroid_err_m = float(math.sqrt((fit_xc - gt_xc)**2 + (fit_yc - gt_yc)**2))
        radius_err_m = float(abs(fit_req - gt_req))

        return {
            "case_id": case_id,
            "case_name": gt_info["name"],
            "target_type": gt_info["type"],
            "best_restart": best_res,
            "median_residual": median_res["final_residual_norm"],
            "worst_residual": worst_res["final_residual_norm"],
            "theta_spread_std_cm": theta_spread_std * 100.0,
            "centroid_err_cm": centroid_err_m * 100.0,
            "radius_err_cm": radius_err_m * 100.0,
            "ground_truth": gt_info
        }


def main():
    ckpt_path = ref_repo_root / "models" / "surrogate_kit4_best.pt"
    inverter = WaveletKIT4Inverter(ckpt_path)

    all_cases = sorted(KIT4_GROUND_TRUTH.keys())
    all_summaries = {}
    print("\n--- Running Wavelet LM across ALL 14 KIT4 Single-Inclusion Targets (Fortran Column-Major) ---")
    for cid in all_cases:
        res = inverter.solve_multi_start(cid)
        b = res["best_restart"]
        print(f"Case {cid:4s} | Res Red: {b['residual_change_pct']:6.2f}% | r: {b['pearson_correlation']:.4f} | R2: {b['r2_score']:.4f} | Centroid Err: {res['centroid_err_cm']:5.2f} cm | Radius Err: {res['radius_err_cm']:5.2f} cm")
        all_summaries[cid] = {
            "case_name": res["case_name"],
            "target_type": res["target_type"],
            "residual_change_pct": b["residual_change_pct"],
            "pearson_r": b["pearson_correlation"],
            "r2_score": b["r2_score"],
            "centroid_err_cm": res["centroid_err_cm"],
            "radius_err_cm": res["radius_err_cm"],
            "theta_spread_std_cm": res["theta_spread_std_cm"]
        }

    vals = [v for k, v in all_summaries.items() if k in all_cases]
    cond_vals = [v for v in vals if v["target_type"] == "conductive"]
    res_vals = [v for v in vals if v["target_type"] == "resistive"]

    def _agg(lst):
        return {
            "count": len(lst),
            "residual_change_pct": float(np.mean([v["residual_change_pct"] for v in lst])),
            "pearson_r": float(np.mean([v["pearson_r"] for v in lst])),
            "centroid_err_cm": float(np.mean([v["centroid_err_cm"] for v in lst])),
            "radius_err_cm": float(np.mean([v["radius_err_cm"] for v in lst])),
            "theta_spread_std_cm": float(np.mean([v["theta_spread_std_cm"] for v in lst])),
        }

    all_summaries["mean_conductive"] = _agg(cond_vals)
    all_summaries["mean_resistive"] = _agg(res_vals)
    all_summaries["mean"] = _agg(vals)
    print(f"\nCONDUCTIVE (5): {all_summaries['mean_conductive']}")
    print(f"RESISTIVE  (9): {all_summaries['mean_resistive']}")
    print(f"ALL 14    (14): {all_summaries['mean']}")

    out_json = ref_repo_root / "data/results/kit4_wavelet_inversion_results.json"
    with open(out_json, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"Saved results to {out_json}")

    # Generate Figure 14 with Real Photo + Wavelet Reconstructed Contour for Case 1.3
    summary_1_3 = inverter.solve_multi_start("1.3")
    best = summary_1_3["best_restart"]

    photo_path = ref_repo_root / "data/kit4_mat_files/fantom_1_3.jpg"
    photo = Image.open(photo_path)

    fig = plt.figure(figsize=(14, 4.8), dpi=300)

    # Panel 1: Real Physical Photo
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(photo)
    ax1.set_title("Target Case 1.3: Metal Cylinder\n(Kuopio Physical Saline Tank Setup)", fontsize=11, fontweight="bold", pad=8)
    ax1.axis("off")

    # Panel 2: Wavelet Reconstructed Contour
    ax2 = fig.add_subplot(1, 3, 2)
    tank_circle = plt.Circle((0, 0), kcfg.DOMAIN_RADIUS, color="#1e293b", fill=False, linewidth=2.0, linestyle="--", label=f"Tank Boundary ($R={kcfg.DOMAIN_RADIUS*100:.0f}$cm)")
    ax2.add_patch(tank_circle)

    # Electrodes
    elec_angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    el_x = kcfg.DOMAIN_RADIUS * np.cos(elec_angles)
    el_y = kcfg.DOMAIN_RADIUS * np.sin(elec_angles)
    ax2.scatter(el_x, el_y, c="#2563eb", s=50, zorder=5, label="16 Surface Electrodes")
    for k in range(16):
        ax2.text(el_x[k]*1.12, el_y[k]*1.12, f"{k+1}", fontsize=7.5, ha="center", va="center", color="#334155")

    # Ground Truth
    gt_info = KIT4_GROUND_TRUTH["1.3"]
    gt_circle = plt.Circle((gt_info["x_c"], gt_info["y_c"]), gt_info["radius"], color="#16a34a", fill=False, linewidth=2.2, linestyle="-.", label="Documented Ground Truth")
    ax2.add_patch(gt_circle)

    # Wavelet Reconstructed Contour
    theta_fit = np.array(best["theta_fitted"])
    poly_fit = extract_polygon(theta_fit)
    px, py = poly_fit.exterior.xy
    ax2.plot(px, py, color="#dc2626", linewidth=2.5, label=f"Wavelet Reconstructed (sym4)\n(Centroid Err: {summary_1_3['centroid_err_cm']:.2f} cm)")
    ax2.scatter([best["fitted_centroid_x"]], [best["fitted_centroid_y"]], color="#dc2626", marker="x", s=80, zorder=6)

    ax2.set_xlim(-0.165, 0.165)
    ax2.set_ylim(-0.165, 0.165)
    ax2.set_aspect("equal")
    ax2.set_xlabel("X (m)", fontsize=10)
    ax2.set_ylabel("Y (m)", fontsize=10)
    ax2.set_title(f"Zero-Online-FEM Inversion (Wavelet sym4)\n($r = {best['pearson_correlation']:.4f}$, $\\Delta\\Phi = -{best['residual_change_pct']:.1f}\\%$)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=7.5, framealpha=0.92)
    ax2.grid(True, linestyle=":", alpha=0.4)

    # Panel 3: Differential Voltage Matching
    ax3 = fig.add_subplot(1, 3, 3)
    y_real = np.array(inverter.preprocess_target("1.3"))
    y_pred = np.array(best["y_pred_fitted"])
    ax3.plot(y_real, label="Calibrated Physical Measurement ($\\mathbf{y}_{\\mathrm{real}}$)", color="#0f172a", alpha=0.75, linewidth=1.1)
    ax3.plot(y_pred, label="Wavelet Surrogate Profile ($\\mathbf{y}_{\\mathrm{surr}}$)", color="#dc2626", linestyle="--", linewidth=1.3)
    ax3.set_title(f"Measurement Fit ($R^2 = {best['r2_score']:.4f}$)", fontsize=10.5, fontweight="bold", pad=10)
    ax3.set_xlabel("Measurement Index (1 to 1264)", fontsize=10)
    ax3.set_ylabel("Calibrated Differential Voltage (V)", fontsize=10)
    ax3.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax3.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()

    paper_root = ref_repo_root.parent.parent / "EIT_Derivative_Surrogate_Paper"
    out_p1 = paper_root / "figures/real_tank/fig_kit4_real_reconstruction.png"
    out_p2 = ref_repo_root / "figures/real_tank/fig_kit4_real_reconstruction.png"
    out_p1.parent.mkdir(parents=True, exist_ok=True)
    out_p2.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p1, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.savefig(out_p2, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("Saved publication figure with Wavelet contour to:")
    print(" ", out_p1)
    print(" ", out_p2)


if __name__ == "__main__":
    main()

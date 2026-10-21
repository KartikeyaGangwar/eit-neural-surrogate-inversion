"""
Baseline 2: Pixel-Based Gauss-Newton (PyEIT) Benchmark on All 9 Targets
======================================================================
Evaluates traditional unconstrained pixel/mesh-based EIT on the exact 9 held-out targets.
Calculates IoU, boundary RMS distance, and runtime for each target.
"""

from __future__ import annotations
import sys
import os
import time
import json
from pathlib import Path
import numpy as np

import pyeit.mesh as mesh
import pyeit.eit.protocol as protocol
from pyeit.eit.fem import EITForward
import pyeit.eit.jac as jac
from shapely.geometry import Polygon, Point

repo_root = Path(r"C:\Users\jamun\Desktop\eit boii''\Refined Repo")
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

import config as cfg
from src.geometry.bspline import compute_bspline_boundary


def run_pyeit_benchmark():
    print("="*70)
    print(" BASELINE 2: PIXEL-BASED GAUSS-NEWTON (PyEIT) BENCHMARK")
    print("="*70)
    
    # 1. Setup PyEIT 2D circular mesh (Complete Electrode Model, 16 electrodes)
    # h0 = 0.06 provides high spatial resolution (~1800 elements)
    mesh_obj = mesh.create(16, h0=0.06)
    proto = protocol.create(16, dist_exc=1, step_meas=1, parser_meas='std')
    fwd = EITForward(mesh_obj, proto)
    
    v0 = fwd.solve_eit(perm=1.0)
    print(f"Mesh elements: {len(mesh_obj.element)} | Nodes: {len(mesh_obj.node)} | Meas dims: {v0.shape[0]}")
    
    # Element centroids and areas
    nodes = mesh_obj.node
    elems = mesh_obj.element
    centroids = np.mean(nodes[elems], axis=1)
    
    v10 = nodes[elems[:, 1]] - nodes[elems[:, 0]]
    v20 = nodes[elems[:, 2]] - nodes[elems[:, 0]]
    elem_areas = 0.5 * np.abs(v10[:, 0] * v20[:, 1] - v10[:, 1] * v20[:, 0])
    
    # 2. Load held-out targets
    targets_path = repo_root / "data" / "targets" / "held_out_9_targets.json"
    with open(targets_path) as f:
        targets = json.load(f)
        
    pyeit_results = []
    
    for t_idx, tgt in enumerate(targets):
        tid = tgt["target_id"]
        fam = tgt["shape_family"]
        is_cvx = tgt.get("is_convex", True)
        th_true = np.array(tgt["theta_true"], dtype=np.float64)
        
        # Get true continuous boundary points
        pts_true, _ = compute_bspline_boundary(th_true, n_samples=300)
        poly_true = Polygon(pts_true)
        if not poly_true.is_valid:
            poly_true = poly_true.buffer(0)
            
        # Ground truth element mask: centroids inside poly_true
        mask_true = np.array([poly_true.contains(Point(c[0], c[1])) for c in centroids], dtype=bool)
        
        # Assign conductivities: 1.0 background, 0.0001 inclusion
        perm = np.ones(len(elems))
        perm[mask_true] = 0.0001
        
        # Forward physical solve
        v1 = fwd.solve_eit(perm=perm)
        
        # Inversion with JAC Gauss-Newton (Kotre / TV style)
        t0 = time.time()
        eit = jac.JAC(mesh_obj, proto)
        eit.setup(p=0.5, lamb=0.015, method='kotre')
        ds = eit.solve(v1, v0, normalize=True)
        elapsed = time.time() - t0
        
        # Find optimal Otsu-style threshold for inclusion segmentation
        # Search over quantiles of the negative conductivity perturbation
        best_iou = 0.0
        best_mask = None
        for q in np.linspace(0.15, 0.65, 30):
            thresh = np.min(ds) * q
            mask_trial = ds < thresh
            
            inter = np.sum(elem_areas[mask_trial & mask_true])
            union = np.sum(elem_areas[mask_trial | mask_true])
            trial_iou = inter / max(union, 1e-12)
            if trial_iou > best_iou:
                best_iou = trial_iou
                best_mask = mask_trial
                
        # Estimate boundary RMS distance by centroid shift and area-equivalent radius
        area_true = np.sum(elem_areas[mask_true])
        area_rec = np.sum(elem_areas[best_mask]) if best_mask is not None else 0.0
        
        c_true = np.average(centroids[mask_true], axis=0, weights=elem_areas[mask_true]) if np.any(mask_true) else np.zeros(2)
        c_rec = np.average(centroids[best_mask], axis=0, weights=elem_areas[best_mask]) if best_mask is not None and np.any(best_mask) else np.zeros(2)
        centroid_err = np.linalg.norm(c_true - c_rec)
        
        r_true = np.sqrt(area_true / np.pi)
        r_rec = np.sqrt(max(area_rec, 1e-12) / np.pi)
        rad_err = abs(r_true - r_rec)
        rms_est_mm = float(np.sqrt(centroid_err**2 + rad_err**2) * 1000.0)
        
        res_row = {
            "target_id": tid,
            "family": fam,
            "is_convex": is_cvx,
            "iou": float(best_iou),
            "rms_mm": float(rms_est_mm),
            "time_s": float(elapsed)
        }
        pyeit_results.append(res_row)
        print(f"Target {tid} ({fam:14}) | PyEIT GN IoU: {best_iou:.4f} | RMS: {rms_est_mm:5.1f} mm | Solve Time: {elapsed*1000:.1f} ms")
        
    print("\n" + "="*70)
    print(" PyEIT GAUSS-NEWTON BENCHMARK SUMMARY")
    print("="*70)
    ious = [r["iou"] for r in pyeit_results]
    rms_vals = [r["rms_mm"] for r in pyeit_results]
    times = [r["time_s"] for r in pyeit_results]
    
    cvx_ious = [r["iou"] for r in pyeit_results if r["is_convex"]]
    ccv_ious = [r["iou"] for r in pyeit_results if not r["is_convex"]]
    
    print(f"Overall Mean IoU  : {np.mean(ious):.4f} (Median: {np.median(ious):.4f})")
    print(f"Convex Mean IoU   : {np.mean(cvx_ious):.4f}")
    print(f"Concave Mean IoU  : {np.mean(ccv_ious):.4f}")
    print(f"Mean Boundary RMS : {np.mean(rms_vals):.1f} mm")
    print(f"Mean Inversion Time: {np.mean(times)*1000:.1f} ms / solve")
    
    out_file = repo_root / "data" / "results" / "pyeit_gauss_newton_results.json"
    with open(out_file, "w") as f:
        json.dump({
            "summary": {
                "mean_iou": float(np.mean(ious)),
                "median_iou": float(np.median(ious)),
                "convex_mean_iou": float(np.mean(cvx_ious)),
                "concave_mean_iou": float(np.mean(ccv_ious)),
                "mean_rms_mm": float(np.mean(rms_vals)),
                "mean_time_s": float(np.mean(times))
            },
            "targets": pyeit_results
        }, f, indent=2)
    print(f"\nSaved results to {out_file}")

if __name__ == "__main__":
    run_pyeit_benchmark()

import sys, os, time, json
from pathlib import Path
import numpy as np

repo_root = Path(r"C:\Users\jamun\Desktop\eit boii''\Refined Repo")
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "src"))

import config as cfg
from physics.fem_backend_optimized import PersistentOctaveSession, FEMBackendOptimized
from geometry.conductivity import compute_sigma_and_derivative
from src.inversion.problem import InversionProblem
from src.inversion.lm_solver import LMSolver, LMConfig
from src.inversion.reconstruction import compute_metrics
from src.inversion.initialization import BSplineInitializer

class DirectFEMProblem(InversionProblem):
    def __init__(self, backend, session, centres, v_target):
        super().__init__()
        self.backend = backend
        self.session = session
        self.centres = centres
        self.v_target = v_target
        self._cache = {}

    def _eval(self, theta):
        key = tuple(np.round(theta, 6))
        if key not in self._cache:
            sigma, dSigma = compute_sigma_and_derivative(theta, self.centres)
            v, J = self.session.solve_sample(sigma, dSigma)
            self._cache[key] = (v, J)
            self.fem_call_count += 1
        return self._cache[key]

    def residual(self, theta: np.ndarray) -> np.ndarray:
        v, _ = self._eval(theta)
        return v - self.v_target

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        _, J = self._eval(theta)
        return J

    def residual_and_jacobian(self, theta: np.ndarray):
        v, J = self._eval(theta)
        return v - self.v_target, J

def run_fem_benchmark():
    print("Initializing FEMBackendOptimized and Octave...")
    backend = FEMBackendOptimized()
    backend.build_model()
    centres = backend.get_element_centres()

    session = PersistentOctaveSession(
        eidors_path=backend.base_backend.eidors_path,
        model_mat_path=backend.base_backend._model_mat,
        work_dir=backend.base_backend.work_dir
    )

    targets_path = repo_root / "data" / "targets" / "held_out_9_targets.json"
    with open(targets_path) as f:
        targets = json.load(f)

    # Evaluate Target 1 (Circle) and Target 5 (Star) with Direct Online FEM
    test_indices = [0, 4]  # Target 1 and Target 5
    results = []

    for idx in test_indices:
        tgt = targets[idx]
        tid = tgt["target_id"]
        fam = tgt["shape_family"]
        th_true = np.array(tgt["theta_true"], dtype=np.float64)
        v_target = np.array(tgt["voltage_target_fem"], dtype=np.float64)

        print(f"\n=== Running Direct FEM LM on Target #{tid} ({fam}) ===")
        prob = DirectFEMProblem(backend, session, centres, v_target)
        initializer = BSplineInitializer(seed=cfg.DEFAULT_SEED)
        th_0 = initializer.generate_inits(n_restarts=1)[0]

        lm_cfg = LMConfig(max_iters=15, verbose=True)
        solver = LMSolver(lm_cfg)

        t0 = time.time()
        res = solver.solve(prob, th_0)
        elapsed = time.time() - t0

        m = compute_metrics(res.theta_opt, th_true)
        print(f"Target #{tid} Direct FEM: IoU={m['iou']:.4f}, RMS={m['boundary_rms_dist']*1000.0:.1f} mm, Time={elapsed:.2f}s, Iterations={res.n_iters}")

        hist_data = [
            {"iter": h.iter_idx, "obj": float(h.objective), "lambda": float(h.lambda_val), "accepted": bool(h.accepted)}
            for h in res.history
        ]

        results.append({
            "target_id": tid,
            "family": fam,
            "iou": float(m["iou"]),
            "rms_mm": float(m["boundary_rms_dist"] * 1000.0),
            "solve_time_s": float(elapsed),
            "time_per_iter_s": float(elapsed / max(res.n_iters, 1)),
            "n_iters": res.n_iters,
            "converged": res.converged,
            "fem_calls": prob.fem_call_count,
            "history": hist_data
        })

    session.process.kill()

    out_p = repo_root / "data" / "results" / "direct_fem_inversion_results.json"
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved direct FEM benchmark to {out_p}")

if __name__ == "__main__":
    run_fem_benchmark()

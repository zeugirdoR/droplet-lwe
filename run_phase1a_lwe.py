#!/usr/bin/env python3
"""
Phase 1A: Scaled Droplet-LWE vs. NoMod Benchmark (CPU Progressive BKZ/flatter + RTX 4070 Batched GPU Solvers)
Strictly implements PREREGISTRATION_PHASE1A.md across N in {128, 256, 350}:
  - Binary secrets + Gaussian errors (NoMod baseline regime)
  - Sparse Ternary secrets + Gaussian errors
  - Exact Ternary secrets {-1,0,1} + Exact Ternary errors {-1,0,1} (with exact Holder ||u_i||_1 compact wall!)
  - Rank-2 Module-LWE (128 x 2)
with matched B=64 GPU Multi-Start Hostile Red-Team Ablations.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_FLATTER = os.path.join(BASE_DIR, "bin", "flatter")
LOCAL_STRAT = os.path.join(BASE_DIR, ".local_flatter", "share", "default.json")
LOCAL_LLL = os.path.join(BASE_DIR, "smoke_a_lll")


def detect_reducers():
    flatter_bin = LOCAL_FLATTER if os.path.isfile(LOCAL_FLATTER) and os.access(LOCAL_FLATTER, os.X_OK) else shutil.which("flatter")
    fplll_bin = shutil.which("fplll")
    lll_bin = LOCAL_LLL if os.path.isfile(LOCAL_LLL) and os.access(LOCAL_LLL, os.X_OK) else None
    return {"flatter": flatter_bin, "fplll": fplll_bin, "smoke_lll": lll_bin}


def format_fplll_matrix(B):
    lines = ["[" + " ".join(str(int(v)) for v in row) + "]" for row in B]
    return "[\n" + "\n".join(lines) + "\n]\n"


def parse_fplll_matrix(text, d_cols):
    rows = []
    for line in text.splitlines():
        s = line.strip().lstrip("[").rstrip("]").strip()
        if not s:
            continue
        vals = [int(tok) for tok in s.split()]
        if len(vals) == d_cols:
            rows.append(vals)
    if not rows:
        raise RuntimeError("Failed to parse lattice reducer output")
    return np.array(rows, dtype=np.int64)


def run_progressive_reduction(B_init, reducers, bkz_beta=20, bkz_max_loops=None, timeout_s=60):
    """
    NoMod-style progressive lattice reduction with intermediate basis saving:
    Stage 1: flatter (fast approximate LLL/BKZ) OR native C++/Rust LLL.
    Stage 2: fplll progressive BKZ-beta with 80-bit longdouble GSO (avoids double Babai underflow at d>=256!).
    Note: fplll returns code 8 (RED_BKZ_LOOPS_LIMIT) or 9 (RED_BKZ_TIME_LIMIT) with valid reduced basis on stdout!
    """
    d = B_init.shape[1]
    if bkz_max_loops is None:
        bkz_max_loops = 3 if d <= 400 else 2
    saved_bases = []

    curr_B = B_init
    if reducers["flatter"] is not None:
        proc = subprocess.run(
            [reducers["flatter"]],
            input=format_fplll_matrix(curr_B),
            text=True,
            capture_output=True,
            check=True,
            timeout=timeout_s,
        )
        curr_B = parse_fplll_matrix(proc.stdout, d)
        saved_bases.append(curr_B)
    elif reducers["smoke_lll"] is not None:
        header = np.array([curr_B.shape[0]], dtype="<u8").tobytes()
        payload = np.ascontiguousarray(curr_B, dtype="<i8").tobytes()
        proc = subprocess.run([reducers["smoke_lll"]], input=header + payload, capture_output=True, check=True)
        curr_B = np.frombuffer(proc.stdout, dtype="<i8").reshape(curr_B.shape)
        saved_bases.append(curr_B)

    if reducers["fplll"] is not None and bkz_beta > 0:
        cmd = [
            reducers["fplll"],
            "-a", "bkz",
            "-b", str(bkz_beta),
            "-f", "longdouble",
            "-bkzautoabort",
            "-bkzmaxloops", str(bkz_max_loops),
        ]
        if os.path.isfile(LOCAL_STRAT):
            cmd.extend(["-s", LOCAL_STRAT])
        try:
            proc = subprocess.run(
                cmd,
                input=format_fplll_matrix(curr_B),
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
            if proc.returncode in (0, 8, 9) and "[" in proc.stdout:
                bkz_B = parse_fplll_matrix(proc.stdout, d)
                saved_bases.append(bkz_B)
        except subprocess.TimeoutExpired:
            pass

    if not saved_bases:
        raise RuntimeError("No lattice reducer available! Run ./setup_sys76_env.sh first.")
    return saved_bases


def center_mod_np(x, q):
    r = np.mod(x, q)
    return np.where(r > q // 2, r - q, r)


def center_mod_torch(x, q):
    r = torch.remainder(x, q)
    return torch.where(r > (q // 2), r - q, r)


def negacyclic_matrix(a_poly, q):
    n = len(a_poly)
    M = np.empty((n, n), dtype=np.int64)
    for j in range(n):
        col = np.roll(a_poly, j)
        col[:j] = -col[:j]
        M[:, j] = center_mod_np(col, q)
    return M


def negacyclic_rotations_blockwise(u_vec, n_ring, k_mod, stride=4):
    """
    Generate blockwise negacyclic rotations for Module-LWE over (Z_q[X]/(X^{n_ring}+1))^{k_mod}.
    Preserves both ||u||_2 and ||u||_1 identically across every rotation!
    """
    m = len(u_vec)
    assert m == n_ring * k_mod
    blocks = [u_vec[b * n_ring : (b + 1) * n_ring] for b in range(k_mod)]
    out_rows = []
    curr_blocks = [blk.copy() for blk in blocks]
    for rot in range(n_ring):
        if rot % stride == 0:
            out_rows.append(np.concatenate(curr_blocks))
        nxt_blocks = []
        for blk in curr_blocks:
            nxt = np.empty_like(blk)
            nxt[0] = -blk[-1]
            nxt[1:] = blk[:-1]
            nxt_blocks.append(nxt)
        curr_blocks = nxt_blocks
    return np.vstack(out_rows)


def generate_and_preprocess_instance(args):
    """
    CPU worker: generates LWE instance & runs progressive flatter/BKZ reduction across omega scales.
    k_mod == 0 denotes unstructured General Random-A LWE with N = n_ring and m = 2 * N (no negacyclic shifts!).
    etype=0: rounded Gaussian N(0, 2.0^2)
    etype=1: exact uniform Ternary {-1, 0, +1} (sigma_e = sqrt(2/3), ||e||_inf <= 1)
    """
    tier_name, n_ring, k_mod, q, stype, etype, h, trial, omegas, bkz_beta, rot_stride, reducers = args
    is_general = (k_mod == 0)
    N = n_ring if is_general else (n_ring * k_mod)
    m = (2 * N) if is_general else N
    seed = 2000000 + 10000 * N + 2000 * k_mod + 1000 * stype + 500 * etype + 25 * h + trial
    rng = np.random.default_rng(seed)

    # Generate sparse secret s_true of weight h
    s_true = np.zeros(N, dtype=np.int64)
    supp = rng.choice(N, size=h, replace=False)
    if stype == 0:
        s_true[supp] = 1
    else:
        n_pos = h // 2
        perm = rng.permutation(supp)
        s_true[perm[:n_pos]] = 1
        s_true[perm[n_pos:]] = -1

    if is_general:
        A_orig = rng.integers(-q // 2, q // 2 + 1, size=(m, N), dtype=np.int64)
    else:
        blocks_rows = []
        for _ in range(k_mod):
            row_blocks = []
            for _ in range(k_mod):
                a_ij = rng.integers(-q // 2, q // 2 + 1, size=n_ring, dtype=np.int64)
                row_blocks.append(negacyclic_matrix(a_ij, q))
            blocks_rows.append(np.hstack(row_blocks))
        A_orig = np.vstack(blocks_rows)  # (N, N)

    if etype == 0:
        sigma_e = 2.0
        e_orig = np.round(rng.normal(0.0, sigma_e, size=m)).astype(np.int64)
    else:
        sigma_e = math.sqrt(2.0 / 3.0)
        e_orig = rng.integers(-1, 2, size=m, dtype=np.int64)

    b_orig = center_mod_np(A_orig @ s_true + e_orig, q)

    d = m + N
    seen_u = set()
    tA_list, tb_list, unorm2_list, unorm1_list = [], [], [], []

    for omega in omegas:
        B = np.zeros((d, d), dtype=np.int64)
        B[:m, :m] = omega * np.eye(m, dtype=np.int64)
        B[:m, m:] = center_mod_np(A_orig, q)
        B[m:, m:] = q * np.eye(N, dtype=np.int64)

        bases = run_progressive_reduction(B, reducers, bkz_beta=bkz_beta)
        for red_B in bases:
            for row in red_B:
                w_u = row[:m]
                if np.all(w_u == 0) or np.any(w_u % omega != 0):
                    continue
                u = w_u // omega
                u_norm2 = float(np.linalg.norm(u))
                if u_norm2 < 0.5:
                    continue
                u_norm1 = float(np.sum(np.abs(u)))
                tilde_a = row[m:]
                if np.all(tilde_a == 0):
                    continue
                nz = np.flatnonzero(u)
                sign_canon = 1 if u[nz[0]] > 0 else -1
                key = (u * sign_canon).tobytes()
                if key in seen_u:
                    continue
                seen_u.add(key)

                if is_general:
                    tA = center_mod_np((u @ A_orig)[None, :], q)
                    tb = center_mod_np(np.array([int(u @ b_orig)], dtype=np.int64), q)
                    tA_list.append(tA.astype(np.float32))
                    tb_list.append(tb.astype(np.float32))
                    unorm2_list.append(np.array([u_norm2], dtype=np.float32))
                    unorm1_list.append(np.array([u_norm1], dtype=np.float32))
                else:
                    U_rot = negacyclic_rotations_blockwise(u, n_ring, k_mod, stride=rot_stride)
                    tA = center_mod_np(U_rot @ A_orig, q)
                    tb = center_mod_np(U_rot @ b_orig, q)
                    tA_list.append(tA.astype(np.float32))
                    tb_list.append(tb.astype(np.float32))
                    unorm2_list.append(np.full(len(U_rot), u_norm2, dtype=np.float32))
                    unorm1_list.append(np.full(len(U_rot), u_norm1, dtype=np.float32))

    X = np.vstack(tA_list)
    y = np.concatenate(tb_list)
    u_norms2 = np.concatenate(unorm2_list)
    u_norms1 = np.concatenate(unorm1_list)

    if len(y) > 6144:
        keep = np.argsort(u_norms2)[:6144]
        X, y, u_norms2, u_norms1 = X[keep], y[keep], u_norms2[keep], u_norms1[keep]

    return {
        "meta": (tier_name, n_ring, k_mod, q, sigma_e, stype, etype, h, trial, seed),
        "s_true": s_true,
        "A_orig": A_orig,
        "b_orig": b_orig,
        "X": X,
        "y": y,
        "u_norms2": u_norms2,
        "u_norms1": u_norms1,
    }


# ---------------------------------------------------------------------------
# Batched Second-Order GPU Solvers (RTX 4070 PyTorch CUDA)
# ---------------------------------------------------------------------------

def batched_wls_box(X, Y_target, W, prior_mean, clip_lo, clip_hi, ridge=1.5):
    """
    Exact batched Weighted Ridge Regression on GPU:
      X: (M, N), Y_target: (B, M), W: (B, M) -> returns S: (B, N).
    """
    B, _ = W.shape
    N = X.shape[1]
    eye = torch.eye(N, device=X.device, dtype=X.dtype).unsqueeze(0)
    out_chunks = []
    for start in range(0, B, 32):
        Wc = W[start : start + 32]
        Yc = Y_target[start : start + 32]
        Xw = X.unsqueeze(0) * Wc.unsqueeze(2)
        H = torch.matmul(Xw.transpose(1, 2), X.unsqueeze(0)) + ridge * eye
        rhs = torch.matmul(Xw.transpose(1, 2), Yc.unsqueeze(2)).squeeze(2) + (ridge * prior_mean)
        Sc = torch.linalg.solve(H, rhs)
        out_chunks.append(torch.clamp(Sc, clip_lo, clip_hi))
    return torch.cat(out_chunks, dim=0)


def quantize_and_verify_candidates(S_batch, A_orig_t, b_orig_t, q, stype, etype, h):
    """
    Public O(N^2) cryptographic residual verifier across all B candidate vectors on GPU.
    For ternary error (etype=1), true secret satisfies ||(b - As) mod+- q||_inf <= 1!
    """
    cands = []
    if stype == 0:
        cands.append((S_batch >= 0.5).to(torch.float32))
        top_idx = torch.topk(S_batch, k=h, dim=1).indices
        c_top = torch.zeros_like(S_batch)
        c_top.scatter_(1, top_idx, 1.0)
        cands.append(c_top)
    else:
        for thr in (0.35, 0.50):
            cands.append(torch.where(S_batch >= thr, 1.0, torch.where(S_batch <= -thr, -1.0, 0.0)))
        top_idx = torch.topk(torch.abs(S_batch), k=h, dim=1).indices
        c_top = torch.zeros_like(S_batch)
        signs = torch.where(torch.gather(S_batch, 1, top_idx) >= 0.0, 1.0, -1.0)
        c_top.scatter_(1, top_idx, signs)
        cands.append(c_top)

    C_all = torch.cat(cands, dim=0)
    pred_orig = torch.matmul(C_all, A_orig_t.T)
    res_orig = center_mod_torch(b_orig_t.unsqueeze(0) - pred_orig, q)
    stds = torch.std(res_orig, dim=1)
    if etype == 1:
        # Exact public ternary consistency bonus: any candidate with ||res||_inf <= 1 is certified exact!
        linf = torch.amax(torch.abs(res_orig), dim=1)
        score_metric = stds + torch.where(linf <= 1.0, torch.zeros_like(stds), 100.0 + linf)
        best_idx = int(torch.argmin(score_metric).item())
    else:
        best_idx = int(torch.argmin(stds).item())
    return C_all[best_idx].detach().cpu().numpy().round().astype(np.int64), float(stds[best_idx].item())


def build_multistart_seeds(X, y, s_anchor, B, prior_mean, clip_lo, clip_hi, seed, weights_for_ransac=None):
    device = X.device
    M, N = X.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    S_list = [
        s_anchor.unsqueeze(0),
        torch.full((1, N), prior_mean, device=device, dtype=X.dtype),
    ]

    n_sub = B // 2 - 2
    if n_sub > 0:
        W_sub = torch.zeros((n_sub, M), device=device, dtype=X.dtype)
        probs = (weights_for_ransac / weights_for_ransac.sum()).cpu() if weights_for_ransac is not None else torch.ones(M) / M
        for b in range(n_sub):
            idx = torch.multinomial(probs, num_samples=min(M, N), replacement=False, generator=gen).to(device)
            W_sub[b, idx] = weights_for_ransac[idx] if weights_for_ransac is not None else 1.0
        Y_rep = y.unsqueeze(0).expand(n_sub, M)
        S_sub = batched_wls_box(X, Y_rep, W_sub, prior_mean, clip_lo, clip_hi, ridge=2.5)
        S_list.append(S_sub)

    n_hop = B - sum(x.shape[0] for x in S_list)
    if n_hop > 0:
        noise = torch.randn((n_hop, N), generator=gen, dtype=torch.float32).to(device)
        scales = torch.linspace(0.18, 0.55, steps=n_hop, device=device).unsqueeze(1)
        S_hop = torch.clamp(s_anchor.unsqueeze(0) + scales * noise, clip_lo, clip_hi)
        S_list.append(S_hop)

    return torch.cat(S_list, dim=0)


@torch.no_grad()
def evaluate_instance_gpu(inst, device, B_multistart=64):
    tier_name, n_ring, k_mod, q, sigma_e, stype, etype, h, trial, seed = inst["meta"]
    s_true = inst["s_true"]
    N = len(s_true)
    prior_mean = 0.5 if stype == 0 else 0.0
    clip_lo = -0.2 if stype == 0 else -1.2
    clip_hi = 1.2 if stype == 0 else 1.2

    X = torch.tensor(inst["X"], device=device, dtype=torch.float32)
    y = torch.tensor(inst["y"], device=device, dtype=torch.float32)
    u_norms2 = torch.tensor(inst["u_norms2"], device=device, dtype=torch.float32)
    u_norms1 = torch.tensor(inst["u_norms1"], device=device, dtype=torch.float32)
    A_orig_t = torch.tensor(inst["A_orig"], device=device, dtype=torch.float32)
    b_orig_t = torch.tensor(inst["b_orig"], device=device, dtype=torch.float32)
    s_true_t = torch.tensor(s_true, device=device, dtype=torch.float32)

    M = X.shape[0]
    true_nonmod_r = y - (X @ s_true_t)
    wrap_frac = float((torch.abs(true_nonmod_r) > (q / 2.0)).float().mean().item())

    def score_batch(S_b):
        best_p, best_std = quantize_and_verify_candidates(S_b, A_orig_t, b_orig_t, q, stype, etype, h)
        exact = int(np.array_equal(best_p, s_true))
        nz_pred = best_p != 0
        nz_true = s_true != 0
        tp = int(np.sum((best_p == s_true) & nz_true))
        fp = int(np.sum(nz_pred & (best_p != s_true)))
        fn = int(np.sum(nz_true & (best_p != s_true)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {"exact": exact, "f1": round(f1, 4), "res_std": round(best_std, 3)}

    Y_1 = y.unsqueeze(0)

    # 1. OLS
    S_ols = batched_wls_box(X, Y_1, torch.ones((1, M), device=device), prior_mean, clip_lo, clip_hi, ridge=5.0)

    # 2. Unbounded Fisher WLS
    sigma_i = u_norms2 * sigma_e
    fisher_g = 1.0 / (sigma_i * sigma_i + 0.5)
    fisher_g_norm = fisher_g / torch.median(fisher_g)
    S_fwls = batched_wls_box(X, Y_1, fisher_g_norm.unsqueeze(0), prior_mean, clip_lo, clip_hi, ridge=2.0)

    # 3. NoMod Tukey (Annealed + Oracle c-grid {3.0, 4.685, 6.0}, 1-start per c)
    def run_tukey_batched(S_init, c_val=4.685, iters=28):
        S = S_init.clone()
        B_cur = S.shape[0]
        Y_b = y.unsqueeze(0).expand(B_cur, M)
        for step in range(iters):
            R = Y_b - torch.matmul(S, X.T)
            med = torch.median(R, dim=1, keepdim=True).values
            mad = torch.median(torch.abs(R - med), dim=1, keepdim=True).values / 0.6745
            scale = torch.clamp(mad, min=0.5)
            anneal = max(1.0, 2.2 * (0.85 ** step))
            Z = R / (c_val * scale * anneal)
            W = torch.where(torch.abs(Z) < 1.0, (1.0 - Z * Z) ** 2, torch.zeros_like(Z))
            valid_rows = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, torch.ones_like(W) * 1e-3)
            S_new = batched_wls_box(X, Y_b, W_safe, prior_mean, clip_lo, clip_hi, ridge=1.5)
            S = torch.where(valid_rows.unsqueeze(1), S_new, S)
        return S

    S_tukey_grid = torch.cat([run_tukey_batched(S_ols, c_val=c) for c in (3.0, 4.685, 6.0)], dim=0)

    # 4. NoMod Tukey GPU-64 Multi-Start (Hostile Matched-Budget Baseline across c in {3.0, 4.685, 6.0}!)
    S_init_tukey64 = build_multistart_seeds(
        X, y, S_tukey_grid[1], B_multistart, prior_mean, clip_lo, clip_hi, seed + 11, weights_for_ransac=None
    )
    # Partition the 64 trajectories across c in {3.0, 4.685, 6.0} AND retain S_tukey_grid so GPU64 >= Oracle1 strictly!
    b_third = B_multistart // 3
    S_t64_a = run_tukey_batched(S_init_tukey64[:b_third], c_val=3.0, iters=28)
    S_t64_b = run_tukey_batched(S_init_tukey64[b_third : 2 * b_third], c_val=4.685, iters=28)
    S_t64_c = run_tukey_batched(S_init_tukey64[2 * b_third :], c_val=6.0, iters=28)
    S_tukey_gpu64 = torch.cat([S_tukey_grid, S_t64_a, S_t64_b, S_t64_c], dim=0)

    # 5. Hetero-Droplet (with exact Holder ||u_i||_1 compact wall when etype==1!)
    def run_hetero_droplet_batched(S_init, iters=30):
        S = S_init.clone()
        B_cur = S.shape[0]
        Y_b = y.unsqueeze(0).expand(B_cur, M)
        sig_row = sigma_i.unsqueeze(0)
        l1_row = u_norms1.unsqueeze(0)
        fg_row = fisher_g_norm.unsqueeze(0)
        for step in range(iters):
            R = Y_b - torch.matmul(S, X.T)
            abs_R = torch.abs(R)
            whitened = abs_R / sig_row
            mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
            anneal = torch.clamp(mad_w * (0.85 ** step), min=1.0)
            sig_eff = sig_row * anneal
            exponent = -(R * R) / (8.0 * sig_eff * sig_eff)
            I_half = 4.0 * (1.0 - torch.exp(exponent))
            droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
            if etype == 1:
                # Exact deterministic Holder wall |u_i^T e| <= ||u_i||_1 (annealed smoothly down to 1.05 * ||u_i||_1)
                l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
                box_env = torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
                droplet_env = droplet_env * box_env
            W = fg_row * torch.exp(exponent) * droplet_env
            valid_rows = (droplet_env > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, fg_row * 1e-3)
            S_new = batched_wls_box(X, Y_b, W_safe, prior_mean, clip_lo, clip_hi, ridge=1.5)
            S = torch.where(valid_rows.unsqueeze(1), S_new, S)
        return S

    S_hd1 = run_hetero_droplet_batched(S_fwls, iters=30)

    # 6 & 7. Mod-Droplet on S^1_q (1-start AND Matched GPU-64 Multi-Start!)
    horizon_mask = (sigma_i < 0.18 * q).to(torch.float32)
    fg_mod = horizon_mask / (sigma_i * sigma_i + 0.5)
    pos_fg = fg_mod[fg_mod > 0]
    fg_mod_norm = fg_mod / (torch.median(pos_fg) if len(pos_fg) > 0 else 1.0)

    def run_mod_droplet_batched(S_init, iters=28, use_l1_wall=True):
        if len(pos_fg) == 0:
            return S_init
        S = S_init.clone()
        sig_row = sigma_i.unsqueeze(0)
        l1_row = u_norms1.unsqueeze(0)
        fg_row = fg_mod_norm.unsqueeze(0)
        h_bool = horizon_mask > 0
        for step in range(iters):
            Pred = torch.matmul(S, X.T)
            R_mod = center_mod_torch(y.unsqueeze(0) - Pred, q)
            abs_R = torch.abs(R_mod)
            Y_sheet = Pred + R_mod
            whitened = abs_R[:, h_bool] / sigma_i[h_bool].unsqueeze(0)
            mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
            anneal = torch.clamp(mad_w * (0.85 ** step), min=1.0)
            sig_eff = sig_row * anneal
            exponent = -(R_mod * R_mod) / (8.0 * sig_eff * sig_eff)
            I_half = 4.0 * (1.0 - torch.exp(exponent))
            droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
            if etype == 1 and use_l1_wall:
                l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
                box_env = torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
                droplet_env = droplet_env * box_env
            W = fg_row * torch.exp(exponent) * droplet_env
            valid_rows = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, fg_row * 1e-3)
            S_new = batched_wls_box(X, Y_sheet, W_safe, prior_mean, clip_lo, clip_hi, ridge=1.0)
            S_damped = 0.72 * S_new + 0.28 * S
            S = torch.where(valid_rows.unsqueeze(1), S_damped, S)
        return S

    S_md1 = run_mod_droplet_batched(S_hd1, iters=28, use_l1_wall=True)

    S_init_drop64 = build_multistart_seeds(
        X, y, S_hd1[0], B_multistart, prior_mean, clip_lo, clip_hi, seed + 29, weights_for_ransac=fisher_g_norm
    )
    S_polished64 = run_hetero_droplet_batched(S_init_drop64, iters=8)
    S_polished_plus = torch.cat([S_hd1, S_polished64[:-1]], dim=0)
    S_md_gpu64_l2 = run_mod_droplet_batched(S_polished_plus, iters=28, use_l1_wall=False)
    S_md_gpu64 = run_mod_droplet_batched(S_polished_plus, iters=28, use_l1_wall=True) if etype == 1 else S_md_gpu64_l2

    return {
        "tier": tier_name,
        "N": N,
        "k_mod": k_mod,
        "stype": "binary" if stype == 0 else "ternary",
        "etype": "gauss" if etype == 0 else "ternary_err",
        "h": h,
        "trial": trial,
        "pool_size": int(M),
        "wrap_frac": wrap_frac,
        "scores": {
            "OLS": score_batch(S_ols),
            "Fisher_WLS": score_batch(S_fwls),
            "NoMod_Tukey_Oracle1": score_batch(S_tukey_grid),
            "NoMod_Tukey_GPU64": score_batch(S_tukey_gpu64),
            "Hetero_Droplet_1": score_batch(S_hd1),
            "Mod_Droplet_1": score_batch(S_md1),
            "Mod_Droplet_GPU64_L2": score_batch(S_md_gpu64_l2),
            "Mod_Droplet_GPU64": score_batch(S_md_gpu64),
        },
    }


def build_tier_tasks(tier_choice, reducers):
    tasks = []
    q = 3329
    if tier_choice in ("1", "all"):
        for h in (12, 16, 20, 24, 28):
            for tr in range(16):
                tasks.append(("T1A_Ring128_Bin_Gauss", 128, 1, q, 0, 0, h, tr, (6, 12, 24), 20, 4, reducers))
                tasks.append(("T1B_Ring128_Tern_Gauss", 128, 1, q, 1, 0, h, tr, (6, 12, 24), 20, 4, reducers))
        for h in (16, 24, 32, 40, 48):
            for tr in range(16):
                tasks.append(("T1C_Ring128_Tern_TernErr", 128, 1, q, 1, 1, h, tr, (3, 6, 12), 20, 4, reducers))
        for h in (16, 24, 32, 48, 85):
            for tr in range(12):
                tasks.append(("T1D_GenLWE128_Tern_TernErr", 128, 0, q, 1, 1, h, tr, (2, 4, 8, 16), 20, 1, reducers))
    if tier_choice in ("2", "all"):
        for h in (10, 14, 18, 22):
            for tr in range(12):
                tasks.append(("T2A_Ring256_Bin_Gauss", 256, 1, q, 0, 0, h, tr, (6, 12, 24), 20, 4, reducers))
                tasks.append(("T2C_ModLWE_128x2_Bin_Gauss", 128, 2, q, 0, 0, h, tr, (6, 12, 24), 20, 4, reducers))
        for h in (12, 18, 24, 32):
            for tr in range(12):
                tasks.append(("T2B_Ring256_Tern_TernErr", 256, 1, q, 1, 1, h, tr, (3, 6, 12), 20, 4, reducers))
    if tier_choice in ("3", "all"):
        for h in (8, 12, 16, 20):
            for tr in range(10):
                tasks.append(("T3A_Ring350_Bin_Gauss", 350, 1, q, 0, 0, h, tr, (8, 16), 18, 5, reducers))
        for h in (10, 16, 22, 28):
            for tr in range(10):
                tasks.append(("T3B_Ring350_Tern_TernErr", 350, 1, q, 1, 1, h, tr, (4, 8), 18, 5, reducers))
    return tasks


def worker_preprocess_and_solve_cpu(args_plus_b):
    task_args, B_multistart = args_plus_b
    torch.set_num_threads(1)
    inst = generate_and_preprocess_instance(task_args)
    return evaluate_instance_gpu(inst, torch.device("cpu"), B_multistart=B_multistart)


def main():
    parser = argparse.ArgumentParser(description="Phase-1A Scaled Droplet-LWE Campaign")
    parser.add_argument("--tier", choices=["1", "2", "3", "all"], default="1")
    parser.add_argument("--workers", type=int, default=min(22, os.cpu_count() or 8))
    parser.add_argument("--multistart", type=int, default=64)
    parser.add_argument("--check-env", action="store_true")
    args = parser.parse_args()

    reducers = detect_reducers()
    cuda_ok = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else "24-Core i9-14900HX Batched AVX2 (pending reboot for nvidia_uvm 595.104)"
    print(f"[Phase-1A Env] Solver Device: {dev_name} | Reducers: {reducers}")
    if args.check_env:
        return

    if reducers["fplll"] is None and reducers["flatter"] is None:
        raise RuntimeError(
            "Neither fplll nor flatter is installed yet. Run ./setup_sys76_env.sh first!"
        )

    tasks = build_tier_tasks(args.tier, reducers)
    print(f"Launching {len(tasks)} pre-registered instances (workers={args.workers}, B={args.multistart})...", flush=True)

    t0 = time.time()
    all_records = []
    if cuda_ok:
        device = torch.device("cuda:0")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(generate_and_preprocess_instance, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), 1):
                inst = fut.result()
                rec = evaluate_instance_gpu(inst, device, B_multistart=args.multistart)
                all_records.append(rec)
                if idx % 20 == 0 or idx == len(tasks):
                    print(f"  Completed {idx}/{len(tasks)} instances ({time.time() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker_preprocess_and_solve_cpu, (t, args.multistart)) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                all_records.append(rec)
                if idx % 20 == 0 or idx == len(tasks):
                    print(f"  Completed {idx}/{len(tasks)} instances ({time.time() - t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    methods = [
        "OLS",
        "Fisher_WLS",
        "NoMod_Tukey_Oracle1",
        "NoMod_Tukey_GPU64",
        "Hetero_Droplet_1",
        "Mod_Droplet_1",
        "Mod_Droplet_GPU64_L2",
        "Mod_Droplet_GPU64",
    ]

    grouped = {}
    for r in all_records:
        grouped.setdefault((r["tier"], r["h"]), []).append(r)

    summary_out = {"elapsed_sec": round(elapsed, 2), "device": dev_name, "reducers": reducers, "tiers": {}}
    cur_tier = None
    for (tier_name, h) in sorted(grouped.keys()):
        if tier_name != cur_tier:
            cur_tier = tier_name
            summary_out["tiers"][tier_name] = {}
            print(f"\n=== {tier_name} ===")
            print(
                f"{'h':>4} | {'Wrap%':>6} | {'OLS':>6} | {'FishWLS':>7} | {'Tukey1*':>8} | "
                f"{'TukeyG64':>8} | {'HetDrop1':>8} | {'ModDrop1':>8} | {'ModG64_L2':>9} | {'ModDropG64':>10}"
            )
            print("-" * 100)
        rows = grouped[(tier_name, h)]
        wf = float(np.mean([x["wrap_frac"] for x in rows]) * 100.0)
        cell = {"wrap_pct": round(wf, 1), "n_trials": len(rows)}
        vals = []
        for m in methods:
            ex_pct = float(np.mean([x["scores"][m]["exact"] for x in rows]) * 100.0)
            f1_avg = float(np.mean([x["scores"][m]["f1"] for x in rows]))
            cell[m] = {"exact_pct": round(ex_pct, 1), "mean_f1": round(f1_avg, 3)}
            vals.append(ex_pct)
        summary_out["tiers"][tier_name][str(h)] = cell
        print(
            f"{h:>4} | {wf:>5.1f}% | {vals[0]:>5.1f}% | {vals[1]:>6.1f}% | {vals[2]:>7.1f}% | "
            f"{vals[3]:>7.1f}% | {vals[4]:>7.1f}% | {vals[5]:>7.1f}% | {vals[6]:>8.1f}% | {vals[7]:>9.1f}%"
        )

    out_file = os.path.join(BASE_DIR, f"results_phase1a_tier_{args.tier}.json")
    with open(out_file, "w") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\nSaved Phase-1A results to {out_file} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()

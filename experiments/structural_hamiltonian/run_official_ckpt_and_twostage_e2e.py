"""1. Plug-and-play Transverse Stabilization on official 100-epoch LeHami checkpoints
      (T1/a0k/best.ckpt and T1/a0v/best.ckpt), zero labels, zero LeHami retraining.
2. Two-Stage End-to-End Pixel Training (E2E_TwoStage_RiemTransverseH) resolving the
   moving-encoder DAE lag observed in single-stage online E2E training.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "output" / "research" / "本质原因_复核脚本_2026-11-27"))

from local_models import LeHami as OfficialLeHami
from models import DenoisingManifoldProjector, RiemTransverseHPredictor
from run_latent_benchmark import (
    ENV_SPECS,
    load_episodes,
    fit_physical_probe,
    decode_pos,
    pos_error,
    compute_off_manifold_dist,
    train_denoising_projector,
    build_clips,
    train_predictor,
)
from run_e2e_pixel_experiment import (
    PixelConvEncoder,
    SIGReg,
    generate_split,
    evaluate_e2e,
    ANCHOR_OFFSET,
    CENTERED_HALFWIDTH,
    p_causal_last,
    p_interp_series,
)


class OfficialTransverseWrapper:
    """Wraps an official 100-epoch LeHami checkpoint with self-supervised
    tangent-consistent transverse potential + spectral-capped Rayleigh half-steps.
    """

    def __init__(self, ckpt_path: Path, projector: DenoisingManifoldProjector,
                 kappa: float = 0.0, beta_v: float = 0.0):
        self.base = OfficialLeHami(str(ckpt_path))
        self.proj = projector.double()
        self.kappa = kappa
        self.beta_v = beta_v

    def _damp_v(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.beta_v <= 0:
            return v
        vp, gv = self.proj.jr_jvp_and_vjp(q, v)
        vp2 = vp.pow(2).sum(dim=-1, keepdim=True)
        gv2 = gv.pow(2).sum(dim=-1, keepdim=True)
        scale = torch.clamp(vp2 / (gv2 + 1e-12), max=1.0)
        return v - (self.beta_v * scale) * gv

    def _grad_v_tot(self, q_np: np.ndarray) -> torch.Tensor:
        qt = torch.as_tensor(q_np, dtype=torch.float64)
        gv_base = self.base.gradV(qt)
        if self.kappa <= 0:
            return gv_base
        with torch.no_grad():
            _, gr = self.proj.residual_val_and_grad_norm2(qt)
        return gv_base + self.kappa * gr

    def step(self, z_np: np.ndarray) -> np.ndarray:
        zt = torch.as_tensor(z_np, dtype=torch.float64)
        q0, p0 = zt[:, :32], zt[:, 32:]
        with torch.no_grad():
            p0_d = self._damp_v(q0, p0)
        f0 = -self._grad_v_tot(q0.numpy())
        ph = p0_d + 0.5 * f0
        q1 = q0 + self.base.gradK(ph)
        f1 = -self._grad_v_tot(q1.numpy())
        p1_raw = ph + 0.5 * f1
        with torch.no_grad():
            p1 = self._damp_v(q1, p1_raw)
        return torch.cat([q1, p1], dim=-1).detach().numpy().astype(np.float32)


def eval_official_wrapper(wrapper: OfficialTransverseWrapper, episodes: list[dict],
                          target_split: int, horizon: int, probe, cloud: np.ndarray,
                          tree: cKDTree, spec: dict, max_eps: int = 64) -> dict:
    cand = [ep for ep in episodes if ep["split"] == target_split and len(ep["frames"]) >= 3 + horizon + 1]
    if len(cand) > max_eps:
        sel = np.linspace(0, len(cand) - 1, max_eps).astype(int)
        cand = [cand[i] for i in sel]
    z0 = np.stack([np.concatenate([ep["q"][3], ep["p_caus"][3]]) for ep in cand])
    z_true = np.stack([np.concatenate([ep["q"][3 : 3 + horizon + 1],
                                       ep["p_cen"][3 : 3 + horizon + 1]], axis=-1) for ep in cand])
    x_true = np.stack([ep["x"][3 : 3 + horizon + 1] for ep in cand])

    zc = z0.copy()
    traj = [zc]
    for _ in range(horizon):
        zc = wrapper.step(zc)
        traj.append(zc)
    traj = np.stack(traj, axis=1)

    is_angle = spec["is_angle"]
    step_maes, pred_xs = [], []
    for h in range(1, horizon + 1):
        px = decode_pos(probe, traj[:, h], is_angle)
        pred_xs.append(px)
        step_maes.append(pos_error(px, x_true[:, h], is_angle))
    step_maes = np.stack(step_maes, axis=1)
    pred_xs = np.stack(pred_xs, axis=1)

    tdim = 2 * spec["r_dim"]
    d_pred = compute_off_manifold_dist(traj[:, -1], cloud, tree, tdim)
    d_fl = compute_off_manifold_dist(z_true[:, -1], cloud, tree, tdim)
    drift_r = float(np.median(d_pred / np.maximum(d_fl, 1e-12)))

    q_s = (3 * horizon) // 4
    rms_p = np.sqrt(np.mean(np.sum((pred_xs[:, q_s:] - pred_xs[:, q_s:].mean(1, keepdims=True))**2, axis=-1), axis=1))
    rms_t = np.sqrt(np.mean(np.sum((x_true[:, q_s + 1 :] - x_true[:, q_s + 1 :].mean(1, keepdims=True))**2, axis=-1), axis=1))
    active = rms_t > np.quantile(rms_t, 0.15)
    amp_r = float(np.median(rms_p[active] / np.maximum(rms_t[active], 1e-8)))

    return {
        "pos_mae_mean": float(np.mean(step_maes)),
        "pos_mae_end": float(np.mean(step_maes[:, -1])),
        "drift_ratio_end": drift_r,
        "late_amplitude_ratio": amp_r,
    }


def run_official_plug_and_play() -> dict:
    five_dir = ROOT / "experiments" / "lehami_v2_five_env_20261126" / "T1"
    out = {}
    for arm in ["a0k", "a0v"]:
        spec = ENV_SPECS[arm]
        episodes, _ = load_episodes(arm)
        probe, cloud = fit_physical_probe(episodes, spec["is_angle"])
        tree = cKDTree(cloud)

        torch.manual_seed(42)
        proj = DenoisingManifoldProjector(32, hidden_dim=192, bottleneck_dim=spec["bottleneck"])
        train_denoising_projector(proj, cloud[:, :32], cloud[:, 32:], epochs=60)

        ckpt = five_dir / arm / "best.ckpt"
        res_arm = {}
        for label, kp, bv in [
            ("Official_LeHami_Frozen", 0.0, 0.0),
            ("Official_LeHami_PlugPlay_Transverse", 0.15, 0.15),
        ]:
            w = OfficialTransverseWrapper(ckpt, copy.deepcopy(proj), kappa=kp, beta_v=bv)
            res_arm[label] = {
                "test_K": eval_official_wrapper(w, episodes, 2, spec["K"], probe, cloud, tree, spec),
                "x1_K": eval_official_wrapper(w, episodes, 3, spec["K"], probe, cloud, tree, spec),
                "x1_4K": eval_official_wrapper(w, episodes, 3, spec["K4"], probe, cloud, tree, spec),
            }
            print(
                f"[{arm}] {label:36s} | Test-{spec['K']} MAE={res_arm[label]['test_K']['pos_mae_mean']:.4f} "
                f"(end {res_arm[label]['test_K']['pos_mae_end']:.4f}) Drift={res_arm[label]['test_K']['drift_ratio_end']:.1f}x | "
                f"X1-{spec['K4']} MAE={res_arm[label]['x1_4K']['pos_mae_mean']:.4f} "
                f"Drift={res_arm[label]['x1_4K']['drift_ratio_end']:.1f}x Amp={res_arm[label]['x1_4K']['late_amplitude_ratio']:.2f}",
                flush=True,
            )
        out[arm] = res_arm
    return out


def run_twostage_e2e() -> dict:
    """Stage 1: Train PixelConvEncoder + pure conservative RiemannianH (kappa=0, beta_v=0)
       from raw pixels (identical dataset & seed=2026/42 as run_e2e_pixel_experiment.py).
       Stage 2: Freeze encoder, fit tangent-consistent DAE on stabilized manifold (2s),
       and fine-tune RiemTransverseH (kappa=0.20, beta_v=0.18) for 15 vector epochs (6s).
    """
    rng = np.random.default_rng(2026)
    tr_ds = generate_split(rng, n_eps=80, n_frames=80)
    va_ds = generate_split(rng, n_eps=20, n_frames=80)
    te_ds = generate_split(rng, n_eps=36, n_frames=80)
    x1_ds = generate_split(rng, n_eps=36, n_frames=290)

    torch.manual_seed(42)
    np.random.seed(42)
    encoder = PixelConvEncoder(enc_dim=128, latent_dim=32)
    predictor = RiemTransverseHPredictor(
        32, 1, v_hidden=192, m_hidden=128, rank=4, dt=1.0, p_scale=1.0,
        n_fp_iters=3, kappa=0.0, beta_v=0.0, bottleneck_dim=8
    )
    sigreg = SIGReg(knots=17, num_proj=256)
    clip_len, A, HW = 14, ANCHOR_OFFSET, CENTERED_HALFWIDTH
    unroll = clip_len - 1 - HW - A

    tr_px = tr_ds["pixels"]
    clip_pairs = [(e, s) for e in range(tr_px.shape[0]) for s in range(0, tr_px.shape[1] - clip_len + 1, 5)]
    va_px = va_ds["pixels"]
    va_pairs = [(e, s) for e in range(va_px.shape[0]) for s in range(0, va_px.shape[1] - clip_len + 1, 6)]

    proj_ids = {id(p) for p in predictor.projector.parameters()}
    stage1_params = list(encoder.parameters()) + [p for p in predictor.parameters() if id(p) not in proj_ids]
    opt = torch.optim.AdamW(stage1_params, lr=1e-3, weight_decay=1e-4)
    epochs_s1 = 18
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_s1, eta_min=5e-5)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_enc, best_pred = copy.deepcopy(encoder.state_dict()), copy.deepcopy(predictor.state_dict())

    for ep in range(epochs_s1):
        encoder.train()
        predictor.train()
        perm = np.random.permutation(len(clip_pairs))
        for b_start in range(0, len(clip_pairs), 48):
            b_idx = perm[b_start : b_start + 48]
            B = len(b_idx)
            clips = np.stack([tr_px[clip_pairs[i][0], clip_pairs[i][1] : clip_pairs[i][1] + clip_len] for i in b_idx])
            img_sz = clips.shape[-1]
            z = encoder(torch.tensor(clips, dtype=torch.float32).view(B * clip_len, 3, img_sz, img_sz)).view(B, clip_len, 32)
            p_ref = p_interp_series(z, 1.0)
            p_anc = p_causal_last(z[:, :A + 1], 1.0)

            vq = z[:, A : A + unroll + 1].detach().var(dim=1, unbiased=False).mean(-1).clamp_min(1e-5)
            vp = p_ref[:, A : A + unroll + 1].detach().var(dim=1, unbiased=False).mean(-1).clamp_min(1e-5)
            wq, wp = vq.mean() / vq, vq.mean() / vp

            zp = torch.cat([z[:, A], p_anc], dim=-1)
            u0 = torch.zeros(B, 1)
            pos_l, mom_l = 0.0, 0.0
            for k in range(unroll):
                zp = predictor(zp, u0)
                f_idx = A + 1 + k
                pos_l = pos_l + (wq * ((zp[:, :32] - z[:, f_idx]) ** 2).mean(-1)).mean()
                mom_l = mom_l + (wp * ((zp[:, 32:] - p_ref[:, f_idx]) ** 2).mean(-1)).mean()
            qp_gt = torch.cat([z[:, HW : clip_len - HW], p_ref[:, HW : clip_len - HW]], dim=-1)
            loss = (pos_l + mom_l) / unroll + 0.25 * sigreg(qp_gt.transpose(0, 1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stage1_params, 5.0)
            opt.step()
        sched.step()

        encoder.eval()
        predictor.eval()
        with torch.no_grad():
            clips_v = np.stack([va_px[e, s : s + clip_len] for e, s in va_pairs])
            Bv, img_sz = len(clips_v), clips_v.shape[-1]
            zv = encoder(torch.tensor(clips_v, dtype=torch.float32).view(Bv * clip_len, 3, img_sz, img_sz)).view(Bv, clip_len, 32)
            pv_ref = p_interp_series(zv, 1.0)
            zpv = torch.cat([zv[:, A], p_causal_last(zv[:, :A + 1], 1.0)], dim=-1)
            uv0 = torch.zeros(Bv, 1)
            vl = 0.0
            for k in range(unroll):
                zpv = predictor(zpv, uv0)
                vl += float((F.mse_loss(zpv[:, :32], zv[:, A + 1 + k]) + F.mse_loss(zpv[:, 32:], pv_ref[:, A + 1 + k])).item())
            vl /= unroll
        if ep >= 6 and vl < best_val:
            best_val = vl
            best_enc = copy.deepcopy(encoder.state_dict())
            best_pred = copy.deepcopy(predictor.state_dict())

    encoder.load_state_dict(best_enc)
    predictor.load_state_dict(best_pred)
    s1_metrics = evaluate_e2e(encoder, predictor, tr_ds, te_ds, x1_ds)

    # Stage 2: Freeze encoder, fit DAE on stabilized embeddings, fine-tune predictor in latent space!
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    from run_e2e_pixel_experiment import encode_dataset
    enc_tr = encode_dataset(encoder, tr_ds)
    enc_va = encode_dataset(encoder, va_ds)
    q_cloud = enc_tr["q"][:, 2:-2].reshape(-1, 32)
    v_cloud = enc_tr["p_cen"][:, 2:-2].reshape(-1, 32)
    train_denoising_projector(predictor.projector, q_cloud, v_cloud, epochs=60)

    predictor.kappa = 0.20
    predictor.beta_v = 0.16

    # Build latent clips for fast vector fine-tuning (takes ~15s!)
    def make_lat_clips(enc_d):
        z0s, us, zts = [], [], []
        E_d, T_d = enc_d["q"].shape[:2]
        for e in range(E_d):
            for i in range(3, T_d - 8 - 2, 2):
                z0s.append(np.concatenate([enc_d["q"][e, i], enc_d["p_caus"][e, i]]))
                us.append(np.zeros((8, 1), dtype=np.float32))
                zts.append(np.concatenate([enc_d["q"][e, i + 1 : i + 9], enc_d["p_cen"][e, i + 1 : i + 9]], axis=-1))
        return (torch.tensor(np.stack(z0s)), torch.tensor(np.stack(us)), torch.tensor(np.stack(zts)))

    lat_tr = make_lat_clips(enc_tr)
    lat_va = make_lat_clips(enc_va)
    w_p = float(lat_tr[2][:, :, :32].var().item() / max(lat_tr[2][:, :, 32:].var().item(), 1e-8))
    predictor, _, _ = train_predictor(predictor, lat_tr, lat_va, w_p=w_p, epochs=20, batch_size=256, lr=8e-4)

    tot_sec = time.perf_counter() - t0
    s2_metrics = evaluate_e2e(encoder, predictor, tr_ds, te_ds, x1_ds)
    s2_metrics["train_seconds"] = round(tot_sec, 2)
    print(
        f"E2E_Stage1_RiemannianH  | rank_q={s1_metrics['eff_rank_q']:.2f} turn={s1_metrics['turn_deg']:.1f}deg "
        f"mae0={s1_metrics['readout_mae_step0']:.4f} | p_err={s1_metrics['one_step_p_rel_rms']:.3f} "
        f"v2_rms={s1_metrics['v2_p_err_rel_rms']:.3f} | 70-MAE={s1_metrics['x1_70']['pos_mae_mean']:.4f} "
        f"Drift70={s1_metrics['x1_70']['drift_ratio_end']:.1f}x | 280-MAE={s1_metrics['x1_280']['pos_mae_mean']:.4f} "
        f"Drift280={s1_metrics['x1_280']['drift_ratio_end']:.1f}x Amp={s1_metrics['x1_280']['late_amp_ratio']:.2f}",
        flush=True,
    )
    print(
        f"E2E_TwoStage_RiemTransH | rank_q={s2_metrics['eff_rank_q']:.2f} turn={s2_metrics['turn_deg']:.1f}deg "
        f"mae0={s2_metrics['readout_mae_step0']:.4f} | p_err={s2_metrics['one_step_p_rel_rms']:.3f} "
        f"v2_rms={s2_metrics['v2_p_err_rel_rms']:.3f} | 70-MAE={s2_metrics['x1_70']['pos_mae_mean']:.4f} "
        f"Drift70={s2_metrics['x1_70']['drift_ratio_end']:.1f}x | 280-MAE={s2_metrics['x1_280']['pos_mae_mean']:.4f} "
        f"Drift280={s2_metrics['x1_280']['drift_ratio_end']:.1f}x Amp={s2_metrics['x1_280']['late_amp_ratio']:.2f} ({tot_sec:.1f}s)",
        flush=True,
    )
    return {"Stage1_RiemannianH": s1_metrics, "TwoStage_RiemTransverseH": s2_metrics}


def main():
    res = {
        "official_plug_and_play": run_official_plug_and_play(),
        "twostage_e2e": run_twostage_e2e(),
    }
    (HERE / "plugplay_and_twostage_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

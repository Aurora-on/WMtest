"""How much of the b=0 32 s angle error can the start-state energy error alone produce?

For every b=0 trajectory (Test-A 128 = dpbench test groups, Val-Long b=0 64 = val groups) the result JSON stores
  e_i = (H_latent at rollout start - mean latent H over the 17 interior history points) / mean latent K   (signed)
  L_i = cycle-tracked phase lag in frames at frame 280 (pred[t+L] ~ truth[t])
Assumption (stated, not verified): latent H is an affine function of the physical energy, so the physical energy
offset is dE_i = e_i * mean_t K_phys over history frames 2..18.
Reference predictor: TRUE pendulum dynamics started at the true origin state (frame 20) with |omega| rescaled so
that the energy is E + dE_i.  Scored with the same wrapped angle MAE and the same tracked-lag routine.

Usage: python -I start_energy_floor.py <damped_pendulum_dir> <exp_c1_c2_seed0 dir> <out.json>
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr

root, res_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
from dpbench.passive_family import sample_groups  # noqa: E402

cfg = json.load(open(f"{root}/configs/passive_family_smooth_v1.json"))
G = cfg["gravity"] / cfg["length"]
DT, SUB, T, HIST = cfg["dt"], cfg["substeps"], cfg["test_frames"], cfg["history"]


def simulate(x0, frames):
    x = np.array(x0, dtype=np.float64).copy()
    out = np.empty((len(x), frames, 2)); out[:, 0] = x; h = DT / SUB
    f = lambda s: np.stack([s[:, 1], -G * np.sin(s[:, 0])], axis=1)
    for t in range(1, frames):
        for _ in range(SUB):
            k1 = f(x); k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
            x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, t] = x
    return out


def wrap(d):
    return np.arctan2(np.sin(d), np.cos(d))


def mae_h(pred, truth, H):
    return float(np.mean(np.abs(wrap(pred[:, :H] - truth[:, :H]))))


def tracked_lag(pr, tr, max_lag=40, H_max=320):
    """Same algorithm as server_exp_m34_seed0._compute_z3_phase_lag_tracked (pr, tr: frames 1..320)."""
    lags = []
    for i in range(len(tr)):
        cur = 0
        for w0 in (0, 40, 80, 120, 160, 200, 240):
            lo, hi = max(-max_lag, cur - 9), min(max_lag, cur + 9)
            idx = np.arange(w0, w0 + 80); best, bm = cur, np.inf
            for lag in range(lo, hi + 1):
                m = np.mean(np.abs(wrap(pr[i, np.clip(idx + lag, 0, H_max - 1)] - tr[i, idx])))
                if m < bm: bm, best = m, lag
            cur = best
        lags.append(cur)
    return np.asarray(lags, float)


groups = sample_groups(cfg)
cohorts = {}
for name, split in (("test_a_128", "test"), ("val_long_384", "val")):
    init, band = groups[split]["initial"], groups[split]["energy_band"]
    full = simulate(init, T)
    origin = full[:, HIST - 1]
    truth = full[:, HIST:, 0]                               # frames 1..320 after the origin
    Kbar = np.mean(0.5 * full[:, 2:HIST - 2, 1] ** 2, axis=1)
    E = 0.5 * origin[:, 1] ** 2 + G * (1 - np.cos(origin[:, 0]))
    cohorts[name] = dict(band=band, origin=origin, truth=truth, Kbar=Kbar, E=E)


def perturbed_start(origin, dE):
    th, om = origin[:, 0].copy(), origin[:, 1].copy()
    k2 = om ** 2 + 2 * dE
    ok = k2 > 0
    om_new = np.where(ok, np.sign(om) * np.sqrt(np.clip(k2, 0, None)), 0.0)
    # turning-point fallback: put the missing energy into the angle
    Vt = np.clip((0.5 * om ** 2 + G * (1 - np.cos(th)) + dE) / G, 0, 2)
    th_new = np.where(ok, th, np.sign(th) * np.arccos(1 - Vt))
    return np.stack([th_new, om_new], 1), int((~ok).sum())


res = {"assumption": "latent H affine in physical energy; dE = e_i * mean K_phys over history frames 2..18", "runs": {}, "sensitivity": {}}

# (a) generic sensitivity: uniform relative start-energy error (fraction of mean kinetic energy)
for name, c in cohorts.items():
    sens = {}
    for frac in (0.005, 0.01, 0.02, 0.04):
        vals = []
        for sgn in (+1, -1):
            st, _ = perturbed_start(c["origin"], sgn * frac * c["Kbar"])
            pr = simulate(st, 321)[:, 1:, 0]
            vals.append({str(H): mae_h(pr, c["truth"], H) for H in (32, 80, 160, 320)}
                        | {"by_band_320": [float(np.mean(np.abs(wrap(pr[c["band"] == b] - c["truth"][c["band"] == b])))) for b in range(4)]})
        sens[f"{frac:g}"] = {"plus": vals[0], "minus": vals[1]}
    res["sensitivity"][name] = sens

# (b) measured per-trajectory start-energy errors
tags = {"jacproj_wjac0": "summary_c2_jacproj_wjac0_h24_44_76_seed{}_with_test.json",
        "conservee": "summary_c2_conservee_h24_44_76_seed{}_with_test.json"}
for tag, pat in tags.items():
    for seed in (0, 1, 2):
        d = json.load(open(f"{res_dir}/{pat.format(seed)}"))
        for arm in ("CentKFit_SE20", "CentF18_SE20"):
            for name, c in cohorts.items():
                a = d["arms"][arm][name]
                ps = a["phase_amp_split_b0"]
                z = ps.get("z3_phase_lag_analysis")
                zt = ps.get("z3_phase_lag_tracked_pm40")
                if z is None or zt is None or "per_traj_init_energy_rel_err_signed" not in z:
                    continue
                e = np.asarray(z["per_traj_init_energy_rel_err_signed"], float)
                bands_json = np.asarray(z["per_traj_energy_band"], int)
                L = np.asarray(zt["per_traj_lag_frames"], float)
                if len(e) != len(c["band"]) or not np.array_equal(bands_json, c["band"]):
                    res["runs"][f"{tag}|s{seed}|{arm}|{name}"] = {"error": "trajectory order / band mismatch"}
                    continue
                st, n_fallback = perturbed_start(c["origin"], e * c["Kbar"])
                pr = simulate(st, 321)[:, 1:, 0]
                Lp = tracked_lag(pr, c["truth"])
                # phase-only reference: truth replayed with the measured lag (uniform time stretch)
                t_true = np.arange(1, 321)
                dense = simulate(c["origin"], 400)[:, :, 0]
                ph = np.stack([np.interp(t_true * 280.0 / (280.0 + L[i]), np.arange(400), dense[i]) for i in range(len(L))])
                model_b0 = a["horizons"]["320"]["by_damping"]["0"]["angle_mae_rad"] if "by_damping" in a["horizons"]["320"] else a["horizons"]["320"]["all"]["angle_mae_rad"]
                rho, p = spearmanr(Lp, L)
                big = np.abs(L) >= 4
                entry = {
                    "n": int(len(e)),
                    "model_b0_320_mae": float(model_b0),
                    "model_late80_raw": ps["late_80step_raw_angle_mae"], "model_late80_aligned": ps["late_80step_phase_aligned_angle_mae"],
                    "init_E_rel_err_abs_median": float(np.median(np.abs(e))), "init_E_rel_err_abs_p90": float(np.quantile(np.abs(e), 0.9)),
                    "init_E_rel_err_signed_median_by_band": [float(np.median(e[c["band"] == b])) for b in range(4)],
                    "init_E_rel_err_abs_median_by_band": [float(np.median(np.abs(e[c["band"] == b]))) for b in range(4)],
                    "floor_start_energy_only_mae": {str(H): mae_h(pr, c["truth"], H) for H in (32, 80, 160, 320)},
                    "floor_start_energy_only_320_by_band": [float(np.mean(np.abs(wrap(pr[c["band"] == b] - c["truth"][c["band"] == b])))) for b in range(4)],
                    "phase_only_from_measured_lag_mae_320": mae_h(ph, c["truth"], 320),
                    "phase_only_from_measured_lag_320_by_band": [float(np.mean(np.abs(wrap(ph[c["band"] == b] - c["truth"][c["band"] == b])))) for b in range(4)],
                    "measured_abs_lag_mean_by_band": [float(np.mean(np.abs(L[c["band"] == b]))) for b in range(4)],
                    "predicted_abs_lag_mean_by_band": [float(np.mean(np.abs(Lp[c["band"] == b]))) for b in range(4)],
                    "measured_lag_median_by_band": [float(np.median(L[c["band"] == b])) for b in range(4)],
                    "predicted_lag_median_by_band": [float(np.median(Lp[c["band"] == b])) for b in range(4)],
                    "measured_abs_lag_ge4": int(big.sum()), "predicted_abs_lag_ge4": int((np.abs(Lp) >= 4).sum()),
                    "both_ge4_same_sign": int((big & (np.abs(Lp) >= 4) & (np.sign(L) == np.sign(Lp))).sum()),
                    "spearman_predicted_vs_measured_lag": [float(rho), float(p)],
                    "sign_agreement_where_both_nonzero": float(np.mean(np.sign(L[(L != 0) & (Lp != 0)]) == np.sign(Lp[(L != 0) & (Lp != 0)]))) if ((L != 0) & (Lp != 0)).any() else None,
                    "lstsq_slope_measured_on_predicted": float(np.dot(Lp, L) / max(np.dot(Lp, Lp), 1e-12)),
                    "turning_point_fallbacks": n_fallback,
                    "per_traj": {"band": c["band"].tolist(), "E_over_mgl": (c["E"] / G).round(4).tolist(), "e": e.round(5).tolist(), "lag_measured": L.tolist(), "lag_predicted": Lp.tolist()},
                }
                res["runs"][f"{tag}|s{seed}|{arm}|{name}"] = entry
                print(f"{tag:14s} s{seed} {arm:14s} {name:13s} model={entry['model_b0_320_mae']:.4f} floor(startE)={entry['floor_start_energy_only_mae']['320']:.4f} "
                      f"phase-only(meas.lag)={entry['phase_only_from_measured_lag_mae_320']:.4f} | |e| med={entry['init_E_rel_err_abs_median']:.4f} p90={entry['init_E_rel_err_abs_p90']:.4f} "
                      f"| rho(Lpred,L)={rho:+.2f} slope={entry['lstsq_slope_measured_on_predicted']:+.2f} | |L|>=4 meas {entry['measured_abs_lag_ge4']} pred {entry['predicted_abs_lag_ge4']} both {entry['both_ge4_same_sign']}", flush=True)
json.dump(res, open(out_path, "w"), indent=1)
for name in cohorts:
    for frac, v in res["sensitivity"][name].items():
        print(name, "uniform start-energy error", frac, "of mean K  -> 320 MAE +:", round(v["plus"]["320"], 4), "-:", round(v["minus"]["320"], 4), "by band(+)", np.round(v["plus"]["by_band_320"], 3).tolist())

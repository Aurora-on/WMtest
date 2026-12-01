"""Export selected LeHami results from the original WM experiment archives."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


FIVE = Path("experiments/lehami_v2_five_env_20261126")
MECH = Path("experiments/lehami_mechanism_check_20261126/results")
CURVE = Path("experiments/lehami_curvature_term_20261127")
OUTPUT = Path(__file__).resolve().parents[1] / "experiments/lehami_mechanisms/evidence.json"
# Author environment, slot-0 arm IDs (LeHami, matched MLP, Transformer), short horizon.
ENVIRONMENTS = [
    ("pendulum_multi_v2", ("a0m", "m1c", "b0c"), 30),
    ("pendulum_swingup", ("a0q", "m1q", "b0q"), 30),
    ("mass_spring", ("a0k", "m1k", "b0k"), 70),
    ("two_body_dm_dt02", ("a0v", "m1v", "b0v"), 70),
    ("cart_pole", ("a0r", "m1r", "b0r"), 70),
]


class Archive:
    def __init__(self, root):
        self.root = root
        self.hashes = {}

    def read(self, relative_path):
        raw = (self.root / relative_path).read_bytes()
        self.hashes[relative_path.as_posix()] = hashlib.sha256(raw).hexdigest()
        return raw

    def json(self, relative_path):
        return json.loads(self.read(relative_path))


def select(record, *keys):
    return {k: record[k] for k in keys}


def replication(rows):
    return {
        "passed": sum(row["passed"] for row in rows),
        "tested": len(rows),
        "failures": [select(row, "arm", "metric", "k") for row in rows if not row["passed"]],
    }


def five_environment_results(archive):
    gate = archive.json(FIVE / "G1/summary.json")
    results = {}
    for env, arms, horizon in ENVIRONMENTS:
        arm = arms[0]
        record = {"arm_ids": arms, "author_metrics": replication(gate[env]["rows"])}
        projection = {}
        for split, steps in [("official", horizon), ("extension", 4 * horizon)]:
            if arm == "a0r" and split == "extension":
                projection[str(steps)] = None
                continue
            values = archive.json(FIVE / "I1" / arm / f"{split}.json")
            projection[str(steps)] = {
                period: select(values[period], "position_relative", "ci") for period in ("1", "5")
            }
        record["projection_position_mae_fractional_change_ci95_by_horizon_and_interval"] = projection
        if arm != "a0r":
            strata = archive.json(FIVE / "N2" / arm / "strata.json")
            record["escapes_by_horizon_and_energy_tertile"] = {
                step: [select(s, "group", "n", "escape") for s in bins if s["group"] in ("low", "mid", "high")]
                for step, bins in strata.items()
            }
        results[env] = record
    return results


def diagnostics(archive):
    out = {}
    dimensions = archive.json(MECH / "dimension.json")
    dimension_labels = {"mass_spring": "质量-弹簧", "two_body_dm_dt02": "双体"}
    for env, arms, _ in ENVIRONMENTS:
        arm = arms[0]
        split = "official" if arm == "a0r" else "extension"
        local = archive.json(MECH / arm / f"{split}_one_step_force.json")
        physical = archive.json(MECH / arm / "physical_bend.json")
        record = {
            "split": split,
            "one_step_median_ci95_at_32_neighbors": select(
                local["32"], "distance_over_floor_episode", "normal_error_per_motion",
                "field_normal_fraction", "true_velocity_normal_fraction",
            ),
            "normal_acceleration_residual_model_over_truth": {
                "training_cloud_neighbors": {
                    k: row["corrected_over_true_noise"] for k, row in local.items()
                },
                "generator_pixels": {
                    pixels: select(row, "residual_ratio", "valid", "total")
                    for pixels, row in physical.items()
                },
            },
        }
        if env in dimension_labels:
            label = dimension_labels[env]
            record["local_pca_other_episode_k20_top2_variance_fraction"] = {
                model: dimensions[f"{label}/{model}"]["local20_other_episodes_cumshare_top1..5_median"][1]
                for model in arms
            }
        if split == "extension":
            audit = archive.json(MECH / arm / "audit.json")
            record.update(select(audit, "drift_medians_ratio", "orient0", "orientH",
                                 "orient_null", "normal_energy_fraction"))
        if arm in ("a0m", "a0q"):
            pixels = archive.json(MECH / arm / "pixel_tangent.json")
            record["old_curvature_n"] = audit["valid_curvature"]
            record["old_curvature_rho"] = audit["old_rho"]
            checks = {}
            for scale, values in pixels.items():
                corr = values["association"]
                ci = values["bootstrap"]
                if arm == "a0q":
                    actual = audit["driven_actual_torque"][scale]
                    corr, ci = actual["rho"], actual["ci"]
                checks[scale] = {
                    "q_rank_valid_n": values["q_rank"], "angle_deg_median": values["angleB"][0],
                    "rho_raw_partial": corr, "rho_ci95_lower_upper": ci,
                    "escape_counts_low_mid_high": audit["escape_by_bin"][scale],
                }
            record["pixel_scale_checks"] = checks
        out[env] = record

    period = archive.json(MECH / "a0k/period.json")
    shooting = archive.json(MECH / "a0k/shooting.json")
    radii = period["conditional_normal_rho"]
    out["mass_spring"]["period_check"] = {
        "n_orbits": len(radii), "steps": period["N"], "period_seconds": period["period_seconds"],
        "conditional_normal_spectral_radius_min_median_max": [min(radii), median(radii), max(radii)],
        "free_63_step_closure_over_radius_median": median(period["closure"]),
        "shooting_closure_over_radius": shooting["closure"], "shooting_passed": shooting["passed"],
    }
    return out


def coefficient_results(rows):
    # Whitelist aggregate metrics. In particular, omit archived machine paths in training metadata.
    return {
        arm: select(row, "n", "eligible", "aug_acc", "pos_vel", "p_gain", "cos",
                    "ratio", "p_cos", "p_pred", "q_cos", "q_pred", "q_obs", "offset", "criteria")
        for arm, row in rows.items()
    }


def curvature_results(archive):
    reference = archive.json(CURVE / "C0/summary.json")
    seeds = archive.json(CURVE / "C2/summary.json")
    trial = archive.json(CURVE / "C3/summary.json")
    baseline = archive.json(CURVE / "C1/summary.json")
    doses = {**baseline, **seeds["runs"], **trial["runs"]}
    source = archive.json(FIVE / "T1/summary.json")
    verified = archive.json(CURVE / "verification.json")
    checkpoints = {}
    for name, run in verified.items():
        batch, arm = name.split("/")
        if batch == "C1":
            if run["ckpt_sha256"] != source[arm]["sha256"]:
                raise ValueError(f"Slot-0 checkpoint hash mismatch for {arm}")
            seed = source[arm]["seed"]
        elif batch == "C2":
            seed = int(arm.rsplit("_s", 1)[1])
        else:
            seed = 0
        checkpoints[name] = {"seed": seed, **run}
    interventions = {}
    for arm, row in trial["runs"].items():
        interventions[arm] = {
            **select(row, "turn_x1", "turn_drop", "readout_multiple", "flat", "suspected_collapse",
                     "tangent", "dn_changes", "mae70_change"),
            "position_mae70": trial["mae70"][arm], "drift": trial["drift"][arm],
        }
    return {
        "reference_checks_passed_tested": [sum(r["passed"] for r in reference["rows"]), len(reference["rows"])],
        "slot_0": coefficient_results(baseline),
        "additional_seeds": coefficient_results(seeds["runs"]),
        "cross_seed_gates": seeds["cross"],
        "additional_seeds_author_metrics": {
            arm: [sum(r["passed"] for r in metrics.values()), len(metrics)] for arm, metrics in seeds["gates"].items()
        },
        "intervention_weights": select(trial["calibration"], "L0", "last_train_pred", "low", "high", "zero_diff"),
        "baseline": {"x1_turn_deg": baseline["a0k"]["turn_x1"], "mae70": trial["baseline_mae70"],
                     "drift": trial["baseline_drift"]},
        "interventions": interventions,
        "drift_scale_sensitivity_horizons_70_280": trial["drift_scale_sensitivity"],
        "dose_X_Y": {arm: select(doses[arm], "X", "Y") for arm in trial["dose_models"]},
        "dose_spearman": trial["dose_spearman"],
        "strict_readout_dose_sensitivity": trial["strict_readout_dose_sensitivity"],
        "checkpoints": checkpoints,
    }


def export(root):
    archive = Archive(root)
    commit = archive.read(CURVE / "source-commit.txt").decode().strip()
    archive.read(CURVE / "preregistration.md")
    return {
        "upstream_commit": commit,
        "field_guide": {
            "arm_ids": "LeHami, parameter-matched MLP, Transformer (slot 0)",
            "ci": "95% interval; one-step arrays are [episode median, lower, upper]",
            "local_pca_other_episode_k20_top2_variance_fraction": "Median fraction of local phase-code variance in the first two PCs, using 20 neighbors from other episodes. Archived values rounded to three decimals.",
            "normal_acceleration_residual_model_over_truth": "Position-code normal acceleration after subtracting the curvature term for each tangent velocity. Compare the full Hamiltonian field to centered differences on true encodings. Each array gives the median and 95% bootstrap interval across ratios of within-episode median residual norms.",
            "training_cloud_neighbors_generator_pixels": "Training-cloud quadratic chart at 16, 32 or 96 neighbors; generator finite differences at 1, 2 or 4 pixels. valid and total count evaluated points passing the generator tangent rank check and all sampled points, respectively.",
            "orient0_orientH_orient_null": "[participation rank of 8 random directions, mean pairwise absolute cosine]",
            "missing": "Cart-pole extension had no usable 280-step data under the registered protocol.",
            "eligible": "Fraction of evaluated reference points with identifiable squared-velocity terms",
            "aug_acc": "Additional held-out variance explained for true latent acceleration",
            "p_gain": "Additional held-out momentum-error variance explained by squared-velocity terms",
            "cos_ratio": "cos and ratio compare the fitted momentum-error coefficient with minus the squared-velocity coefficient of true momentum change",
            "p_cos_p_pred": "leapfrog predicted vs observed momentum coefficient cosine, predicted norm relative to B",
            "q_cos_q_pred_q_obs": "position coefficient cosine; predicted and observed norms relative to B",
            "offset": "Regression on rollout steps 2 through 14, using causal starts",
            "dose_X_Y": "RMS squared-velocity contribution to true momentum change; RMS one-step momentum error. Both divided by RMS true one-step position-code displacement.",
            "dn_changes_mae70_change": "Fractional changes vs the slot-0 mass-spring LeHami baseline",
            "drift": "Median distance to the training surface in units of held-out true-encoding floor",
        },
        "registered_thresholds": {
            "velocity_design_condition_number_max": 1000, "acceleration_variance_gain_min": 0.20,
            "momentum_error_variance_gain_min": 0.50, "coefficient_cosine_min": 0.90,
            "momentum_coefficient_norm_ratio_range": [0.2, 1.0],
            "leapfrog_cosine_min": 0.9, "leapfrog_norm_ratio_difference_max": 0.20,
            "rollout_spearman_max": -0.4, "rollout_slope_range": [-1, -0.1],
            "registered_turn_reference_deg": 13.97, "turn_decrease_fraction_min": 0.30,
            "zero_step_position_mae_multiple_max": 2, "dose_model_count_min": 5, "dose_spearman_min": 0.80,
        },
        "five_environment_study": five_environment_results(archive),
        "frozen_checkpoint_diagnostics": diagnostics(archive),
        "curvature_term_study": curvature_results(archive),
        "source_sha256_relative_to_archive_root": dict(sorted(archive.hashes.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path, help="WM directory containing the three original experiments")
    parser.add_argument("--check", action="store_true", help="verify the published result without writing it")
    args = parser.parse_args()
    result = json.dumps(export(args.archive_root), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.check:
        if OUTPUT.read_bytes() != result.encode("utf-8"):
            raise SystemExit("Published evidence differs from the archive export.")
        print("Archive export matches the published evidence.")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()

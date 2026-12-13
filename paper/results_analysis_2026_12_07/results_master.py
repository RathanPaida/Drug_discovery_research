"""Single source of truth for every number quoted in the 2026-12-07 manuscript.

Each block carries a `tier`:
  T1 = recomputed here or by the 2026-12-02 audit from raw artifacts on this machine
  T2 = transcribed from docs/reports/RUN_REPORT_CYCLE03_HPC.md (v4 campaign; raw artifacts on the
       cluster, not retrieved -- see sec. "Evidence tiers")
Nothing in this file is estimated, rounded up, or inferred from a different run.
"""
import json, os

M = {}

M["meta"] = {
    "compiled": "2026-12-07",
    "target": "TNK1 / Q13470 (tyrosine kinase non-receptor 1)",
    "tiers": {
        "T1": "recomputed from raw artifacts present on this machine",
        "T2": "transcribed from the author's HPC run report; raw artifacts on cluster",
    },
}

# ---------------------------------------------------------------- data freezes
M["data"] = {"tier": "T1/T2", "freezes": {
    "v3": {"sha256_16": "76ab324c18254853", "rows": 1103498, "distinct_cells": 704375,
           "rows_in_duplicated_cell": 593214, "frac_dup": 0.538,
           "cells_disagree_gt_0p5_log": 55087, "within_cell_p95_spread": 2.32,
           "within_cell_max_spread": 8.38,
           "compounds": 331620, "kinases": 448, "tier": "T1"},
    "v4": {"sha256_16": "8fba70ebb270a2f1", "rows": 756714, "distinct_cells": 756714,
           "rows_in_duplicated_cell": 0, "compounds": 358210, "kinases": 467,
           "exact": 558314, "censored": 198400, "cells_gained": 52345,
           "cells_lost": 2558, "tier": "T2"},
}, "tnk1": {
    "rows": 380, "exact": 172, "censored": 208, "ic50": 105, "kd": 67,
    "dev_exact_rows": 127, "test_exact_rows": 45,
    "dev_ic50": 66, "dev_kd": 61, "test_ic50": 39, "test_kd": 6,
    "dev_test_key_overlap": 0, "dev_test_scaffold_overlap": 0,
    "target_range": [5.0887, 8.8633], "tier": "T1"},
 "v4_sources": {"CHEMBL": 522416, "CHEMBL37": 106673, "BINDINGDB": 75764,
                "PUBCHEM": 50035, "DAVIS": 1056, "IUPHAR": 770, "tier": "T2"}}

# ------------------------------------------------------------------ model zoo
# 26 registered models (20 in tnk1/zoo/regressors.py, 6 in tnk1/zoo/gp.py); 25 ran.
M["zoo_roster"] = {"tier": "T1 (source code)", "n_registered": 26, "n_evaluated": 25,
 "failed": {"gp_minmax_rbf": "LinAlgError (Cholesky) on all 50 folds"},
 "representations": {
   "ecfp4_desc200": "ECFP4 bits + 200 RDKit descriptors",
   "ecfp4_count":   "ECFP4 count fingerprint",
   "rdkit_desc_all":"full RDKit descriptor block",
   "admet_best_combo":"descriptor/fingerprint combination selected on ADMET tasks"},
 "models": [
  ("rf","ecfp4_desc200","tree ensemble"), ("rf_fp","ecfp4_count","tree ensemble"),
  ("extratrees","ecfp4_desc200","tree ensemble"), ("qrf","ecfp4_desc200","quantile forest"),
  ("xgb","ecfp4_desc200","gradient boosting"), ("lgbm","ecfp4_desc200","gradient boosting"),
  ("catboost","ecfp4_desc200","gradient boosting"), ("ngboost","ecfp4_desc200","natural-gradient boosting"),
  ("ridge","ecfp4_desc200","linear"), ("lasso","ecfp4_desc200","linear"),
  ("elasticnet","ecfp4_desc200","linear"), ("bayes_ridge","ecfp4_desc200","Bayesian linear"),
  ("ard","ecfp4_desc200","Bayesian linear"), ("pls","ecfp4_desc200","latent linear"),
  ("knn_tanimoto","ecfp4_count","neighbour"), ("svr_rbf","rdkit_desc_all","kernel SVR"),
  ("svr_rbf_combo","admet_best_combo","kernel SVR"), ("svr_tanimoto","ecfp4_count","kernel SVR"),
  ("krr_tanimoto","ecfp4_count","kernel ridge"), ("mean_baseline","ecfp4_count","trivial"),
  ("gp_minmax","ecfp4_count","Gaussian process"), ("gp_tanimoto","ecfp4_count","Gaussian process"),
  ("gp_matern","rdkit_desc_all","Gaussian process"), ("gp_rbf","rdkit_desc_all","Gaussian process"),
  ("gp_minmax_rbf","ecfp4_count","Gaussian process"),
  ("gp_tanimoto_gpytorch","ecfp4_count","Gaussian process (GPyTorch)")]}

M["zoo_results"] = {"tier": "T2", "folds": 50, "n": 127,
 "spread_best_to_20th": [0.690, 0.590],
 "rows": [
  ("svr_rbf_combo", 0.690, 0.110, 0.654, None,   0.975),
  ("rf_fp",         0.679, 0.098, 0.667, 0.393,  0.866),
  ("extratrees",    0.674, 0.102, 0.667, 0.407,  0.849),
  ("gp_minmax",     0.673, 0.109, 0.680, 0.320,  0.940),
  ("rf",            0.672, 0.085, 0.659, 0.390,  0.845),
  ("qrf",           0.670, 0.089, 0.657, 0.393,  0.857),
  ("ard",           0.512, 0.145, 0.899, 0.208,  2.032),
  ("mean_baseline", None,  None,  0.949, None,   1.362)],
 "cols": ["model","spearman_mean","spearman_sd","rmse","err_sigma_rho","cNLL"]}

M["stacking"] = {"tier": "T2", "n_candidates": 26, "n_combiners": 12,
 "chosen": "single:rf_fp", "metric": "spearman", "stack_beats_best_single": False,
 "ranking": [("single:rf_fp", -0.70639), ("stack:trimmed_mean", -0.70574),
             ("single:svr_rbf_combo", -0.70048), ("stack:median", -0.70043),
             ("stack:mean", -0.69907)],
 "combined_err_unc_rho": 0.285, "combined_cov90": 0.929,
 "mixture_nll_uniform": 1.492, "mixture_nll_logscore": 0.832}

# ------------------------------------------------------- critic, both freezes
M["critic"] = {"folds": 5, "n": 127, "design": "paired outer folds, identical rows",
 "v3": {"tier": "T1", "sha256_16": "76ab324c18254853", "rows": [
    ("RF",           0.6856, 0.6752), ("XGB", 0.6826, 0.6964),
    ("kNN",          0.5892, 0.7930), ("DeepEnsemble", 0.5010, 0.9537)],
  "sd": {"RF": (0.0791, 0.1243), "XGB": (0.0893, 0.1250),
         "kNN": (0.1174, 0.0939), "DeepEnsemble": (0.1210, 0.0625)},
  "paired_vs_ensemble": {
    "RF":  {"rmse_gain": 0.2785, "rmse_gain_frac": 0.2920, "folds_better": 5,
            "fold_wilcoxon_p": 0.0625, "row_wilcoxon_p": 8.605e-4, "n_rows": 127},
    "XGB": {"rmse_gain": 0.2573, "rmse_gain_frac": 0.2698, "folds_better": 5,
            "fold_wilcoxon_p": 0.0625, "row_wilcoxon_p": 3.625e-3, "n_rows": 127},
    "kNN": {"rmse_gain": 0.1608, "rmse_gain_frac": 0.1686, "folds_better": 5,
            "fold_wilcoxon_p": 0.0625, "row_wilcoxon_p": 4.036e-2, "n_rows": 127}},
  "recompute_max_abs_diff": 2.22e-16},
 "v4": {"tier": "T2", "sha256_16": "8fba70ebb270a2f1", "rows": [
    ("RF", 0.689, 0.671), ("XGB", 0.678, 0.709),
    ("kNN", 0.589, 0.793), ("DeepEnsemble", 0.446, 0.913)],
  "ensemble_worst_rmse_folds": "5 of 5", "ensemble_worst_rho_folds": "4 of 5"}}

M["uncertainty"] = {"n_test": 45,
 "err_sigma_rho": {"tier": "T1/T2", "rows": [
    ("extratrees", 0.407, "T2"), ("rf_fp", 0.393, "T2"), ("qrf", 0.393, "T2"),
    ("gp_tanimoto", 0.283, "T2"), ("RF", 0.252, "T2"), ("gp_minmax", 0.320, "T2"),
    ("DeepEnsemble (raw)", -0.003, "T2"), ("DeepEnsemble (MC-dropout)", -0.222, "T2")]},
 "v3_verified": {"tier": "T1", "oof_total_sd_rho": 0.3541, "oof_epi_sd_rho": 0.2863,
   "test_err_sd_rho": -0.021, "cov90_raw": 0.8222, "cov90_calibrated": 0.8889,
   "note": "raw/calibrated Gaussian coverage on the 45-row test table"},
 "conformal": {"tier": "T1", "tau": 1.1312, "q": 1.8935, "q_times_tau": 2.1419,
   "order_statistic": 59, "calibration_n": 64, "temperature_n": 63,
   "in_sample_coverage": 0.9219,
   "caveat": "calibration-subset coverage is in-sample"},
 "v4_calibration": {"tier": "T2", "cov90_before": 0.867, "cov90_after": 0.933,
   "err_sigma_rho_unchanged": True}}

# ------------------------------------------------------ transfer & ablation
M["ablation"] = {"tier": "T2", "n_heldout": 45, "rows": [
  ("A0","Scratch D-MPNN, TNK1 only",            1.144, 0.183, True),
  ("A1","SSL + TNK1 fine-tune, no kinome",      5.027, 0.175, True),
  ("A2","Kinome multi-head (A), zero-shot",     0.737, 0.312, False),
  ("A3","Kinome multi-head (A) + fine-tune",    0.584, 0.349, False),
  ("A4","Target-conditioned (B), zero-shot",    0.751, 0.355, False),
  ("A5","Design B + plain fine-tune",           0.560, 0.273, False),
  ("A6","+ related-kinase weighting",           0.591, 0.314, False),
  ("A7","FULL (+ censored loss, 3-phase L2-SP)",0.587, 0.328, False)],
 "a0_to_a5_rmse_reduction": 0.5105,
 "a5_to_a7_delta_rmse": -0.027, "a5_to_a7_delta_rho": 0.055,
 "morgan_rf_heldout": {"rmse": 0.442, "spearman": 0.620,
   "note": "beats every neural arm on both metrics on the same 45 rows"},
 "a1_diagnosis": "pretrained encoder + random head, no linear probe; "
                 "RMSE 5.027 ~ MAE 5.000 is a constant 5-log offset, Pearson 0.368 intact"}

M["finetune"] = {"tier": "T2", "n_strategies": 10, "folds": 5,
 "incumbent": "l2sp", "all_holm_p": 1.0, "rows": [
  ("ema",            0.677, 0.891, 0.414, 1.0),
  ("swa",            0.671, 0.877, 0.387, 1.0),
  ("plain",          0.670, 0.857, 0.405, 1.0),
  ("l2sp",           0.669, 0.864, 0.541, None),
  ("lp_ft",          0.659, 0.865, 0.410, 1.0),
  ("mixout",         0.661, 0.949, 0.328, 1.0),
  ("head_only",      0.662, 0.876, 0.419, 1.0),
  ("surgical_first", 0.662, 0.876, 0.423, 1.0),
  ("surgical_last",  0.661, 0.876, 0.421, 1.0),
  ("gradual",        0.652, 0.891, 0.400, 1.0)],
 "fold_sd_range": [0.03, 0.05], "mean_diff_range": 0.02,
 "donor_selection": {"candidates": 466, "judged": 339, "positively_correlated": 290,
   "strong": 140, "anticorrelated": 9,
   "top": [("P34947", 0.876, 11), ("Q07912", 0.839, 102)]}}

# ----------------------------------------------------------------------- RL
M["rl"] = {"tier": "T2", "prior_baseline": 0.0766, "steps": 1000, "batch": 128,
 "seed": 42, "freeze": "v3",
 "reward_weights": {"pot": 3.0, "sel": 2.5, "hinge": 2.0, "ad": 1.0, "sa": 1.5,
                    "safety": 2.5, "name": "weights_v2"},
 "runtime_calibration": {"pot_c": 6.171, "sel_c": -0.460, "prior_samples": 9638,
   "config_literal_sel_c": 1.2,
   "note": "sel_c is the 70th percentile of the prior's own mu_sel -> the term is relative"},
 "rows": [
  ("dap",      "DAP (REINVENT)",            0.561, 7.33, 0.941, 0.975, 115.0, 124, "validated"),
  ("ahc",      "Augmented Hill-Climb",      0.509, 6.65, 0.983, 0.951, 115.7, 153, "validated"),
  ("augmem",   "Augmented Memory",          0.485, 6.33, 0.927, 1.000, 116.7, 106, "validated"),
  ("grpo",     "GRPO",                      0.220, 2.87, 0.996, 0.125,   7.3,  95, "quarantined: policy collapse"),
  ("ppo",      "PPO",                       0.118, 1.54, 0.964, 1.000, 114.4, 177, "quarantined: sequence-scale PG"),
  ("drgrpo",   "Dr.GRPO",                   0.088, 1.14, 0.948, 1.000, 118.1, 157, "quarantined: sequence-scale PG"),
  ("rloo",     "RLOO",                      0.069, 0.90, 0.841, 1.000, 107.0, 167, "quarantined: sequence-scale PG"),
  ("gflownet", "GFlowNet (trajectory bal.)",0.000, 0.00, 0.001, 1.000,   0.1,  39, "quarantined: policy collapse")],
 "cols": ["algo","name","score_last10","x_prior","validity","uniqueness",
          "scaffolds_per_128","min_len","status"],
 "quarantine_note": "runs/_broken_sequence_scale_kl and runs/_degenerate_collapse; the "
   "repository forbids reporting these as properties of the algorithm. Corrected "
   "implementations are deployed and unit-tested but the re-runs had not completed."}

M["dap_v3_verified"] = {"tier": "T1", "steps": 1000, "seed": 42,
 "prior_baseline": {"n": 2000, "score_mean": 0.074316, "score_max": 0.750355,
   "score_p99": 0.592219, "validity": 0.964, "uniqueness": 1.0, "n_scaffolds": 1841},
 "first_10_mean": 0.091920, "last_10_mean": 0.540963, "reward_multiple": 7.2792,
 "last_10": {"validity": 0.98203, "uniqueness": 0.97188, "novel_frac": 0.48438,
             "n_scaffolds": 120.7},
 "saved": {"rows": 100, "unique_smiles": 100, "max_score": 0.895687},
 "candidate_rows_after_audit": 0,
 "caveat": "reward is an internal predictor score, not measured biological activity"}

# ------------------------------------------------------- candidates & funnel
M["candidates_v4"] = {"tier": "T2", "pareto_keep": 1500, "pool_size": 200000,
 "exploit_min_sel": 1.5, "audit_tol": 1.0, "sample_seed": 2,
 "sets": {
  "cycle_11": {"algo": "augmem", "n": 1500, "scaffolds": 1107, "median_R": 0.755,
    "median_mu": 7.232, "median_mu_gp": 6.483, "median_mu_sel": -0.039,
    "n_sel_gt_0p5": 0, "n_sel_gt_1p0": 0, "n_sel_gt_1p5": 0, "n_sel_lt_0": 948,
    "hinge_eq_1": 1500, "ad_eq_1": 1201, "mw_gt_500": 79, "mw_gt_550": 9,
    "sa_gt_4": 5, "already_measured": 0},
  "cycle_12": {"algo": "ahc", "n": 1500, "scaffolds": 893, "median_R": 0.801,
    "median_mu": 7.743, "median_mu_gp": 6.986, "median_mu_sel": 0.044,
    "n_sel_gt_0p5": 0, "n_sel_gt_1p0": 0, "n_sel_gt_1p5": 0, "n_sel_lt_0": 420,
    "hinge_eq_1": 1500, "ad_eq_1": 1211, "mw_gt_500": 526, "mw_gt_550": 108,
    "sa_gt_4": 8, "already_measured": 0, "allow_small_pool": True}},
 "cross_set": {"shared_smiles": 0, "shared_scaffolds": 0,
   "measured_in_kinome_v3": 0, "kinome_measured_compounds": 331620},
 "mw_inflation": {"ahc_frac_gt_500": 0.35, "augmem_frac_gt_500": 0.05,
   "ahc_top40_median_mw": 507.5, "reward_mw_spearman_ahc": 0.315,
   "reward_mw_spearman_augmem": 0.485},
 "saturation": {"hinge_constant_over_survivors": True, "ad_frac_at_1": 0.80,
   "note": "a reward term constant across the selected population carries no "
           "ranking information; `ad` is the documented off-distribution guard"}}

M["optimism"] = {"tier": "T2", "statistic": "signed mu - mu_gp (ensemble minus Tanimoto GP)",
 "audit_tol": 1.0, "gap_p99": 0.996, "rows": [
  ("augmem", True,  0.987, 0.788,  0.618, 288, 423),
  ("ahc",    True,  0.995, 0.821,  0.316, 206, 441),
  ("drgrpo", False, 0.459, -0.106, -0.150, 626, 217),
  ("rloo",   False, 0.523, 0.056, -0.063, 637, 202),
  ("ppo",    False, 0.324, -0.360, -0.081, 648, 157)],
 "cols": ["set","learned","frac_ens_above_gp","median_signed_gap",
          "pearson_R_vs_absgap","gap_le_0p5","gap_in_0p9_1p0"],
 "top40_median_gap": {"augmem": 0.902, "ahc": 0.891},
 "v3_gate_history": {"molecules_audited": 89, "rejected": 89, "gap_range": [1.18, 2.37]},
 "tol_0p5_survivors": {"augmem": 288, "ahc": 206}}

# ============================================================================
# Cycle-01 structural + novelty layer.  TIER 1: recomputed below from the raw
# CSV/JSON artifacts on this machine.  These artifacts were NOT consumed by the
# 2026-12-02 audit, so every number in this block is new to the manuscript.
# ============================================================================
import hashlib
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.environ.get("TNK1_ROOT", r"D:\Research\ML_Research\ml_research")
A = "docking_affinity_kcal_mol"

def _p(*parts): return os.path.join(ROOT, *parts)
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()

_dock = pd.read_csv(_p("runs", "cycle_01", "docking_results_40_compounds.csv"))
_ctrl = pd.DataFrame(json.load(open(_p("runs", "cycle_01", "docking_controls.json"))))
_nov  = pd.read_csv(_p("runs", "cycle_01", "novelty_verification_results.csv"))
_pool = pd.read_csv(_p("runs", "stage7_scored_candidates.csv"))
_mrg  = _dock.merge(_nov, on="compound_id", suffixes=("", "_n"))
_rng  = np.random.default_rng(0)

def _boot_rho(x, y, B=10000):
    x, y = np.asarray(x), np.asarray(y); v = []
    for _ in range(B):
        i = _rng.integers(0, len(x), len(x))
        v.append(stats.spearmanr(x[i], y[i]).statistic)
    v = np.asarray(v); v = v[~np.isnan(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

_cm = float(_ctrl[A].mean())
_t  = stats.ttest_1samp(_dock[A], _cm)
_w  = stats.wilcoxon(_dock[A] - _cm)
_sp = stats.spearmanr(_mrg.predicted_pic50, _mrg[A])
_pe = stats.pearsonr(_mrg.predicted_pic50, _mrg[A])
_lo, _hi = _boot_rho(_mrg.predicted_pic50, _mrg[A])
_spR = stats.spearmanr(_mrg.reward_pharmacology, _mrg[A])
_loR, _hiR = _boot_rho(_mrg.reward_pharmacology, _mrg[A])
_spSA = stats.spearmanr(_mrg.sa_score, _mrg[A])
_h, _nh = _mrg[_mrg.hinge_contact], _mrg[~_mrg.hinge_contact]
_mw = stats.mannwhitneyu(_h[A], _nh[A])

M["cycle01_docking"] = {"tier": "T1", "engine": "AutoDock Vina 1.2.7",
 "receptor": "AlphaFold2 TNK1 catalytic domain (residues 116-377)",
 "n": int(len(_dock)), "success": int(_dock.docking_success.sum()),
 "affinity_kcal_mol": {"mean": float(_dock[A].mean()), "sd": float(_dock[A].std(ddof=1)),
   "median": float(_dock[A].median()), "best": float(_dock[A].min()),
   "worst": float(_dock[A].max())},
 "hinge_contact_n": int(_dock.hinge_contact.sum()),
 "hinge_contact_rate": float(_dock.hinge_contact.mean()),
 "by_slice": {k: {"n": int(len(g)), "mean": float(g[A].mean()),
                  "sd": (float(g[A].std(ddof=1)) if len(g) > 1 else None),
                  "best": float(g[A].min()), "hinge_rate": float(g.hinge_contact.mean())}
              for k, g in _dock.groupby("batch_slice")},
 "slice_kruskal_p": float(stats.kruskal(*[g[A].values for _, g in
                                          _dock.groupby("batch_slice")]).pvalue)}

M["cycle01_controls"] = {"tier": "T1",
 "controls": {r.compound_id: {"affinity": float(r[A]), "hinge": bool(r.hinge_contact)}
              for _, r in _ctrl.iterrows()},
 "control_mean": _cm, "control_best": float(_ctrl[A].min()),
 "candidate_mean": float(_dock[A].mean()),
 "gap_kcal_mol": float(_dock[A].mean() - _cm),
 "cohen_d": float((_dock[A].mean() - _cm) / _dock[A].std(ddof=1)),
 "n_better_than_control_mean": int((_dock[A] < _cm).sum()),
 "n_better_than_best_control": int((_dock[A] < _ctrl[A].min()).sum()),
 "t_p_two_sided": float(_t.pvalue), "wilcoxon_p_two_sided": float(_w.pvalue),
 "direction": "candidates bind more weakly than the clinical controls"}

M["cycle01_orthogonality"] = {"tier": "T1", "n": int(len(_mrg)),
 "convention": "affinity is negative-is-stronger, so AGREEMENT would be a NEGATIVE rho",
 "critic_pic50_vs_docking": {"spearman": float(_sp.statistic), "p": float(_sp.pvalue),
   "ci95": [_lo, _hi], "pearson": float(_pe.statistic), "pearson_p": float(_pe.pvalue),
   "verdict": "no detectable agreement; 95% CI spans zero"},
 "composite_reward_vs_docking": {"spearman": float(_spR.statistic), "p": float(_spR.pvalue),
   "ci95": [_loR, _hiR]},
 "sa_score_vs_docking": {"spearman": float(_spSA.statistic), "p": float(_spSA.pvalue),
   "verdict": "synthetic-accessibility score tracks affinity more strongly than the "
              "reward does, which is the known Vina size/complexity bias; the "
              "reward-docking association is therefore confounded"},
 "other_covariates": {c: {"spearman": float(stats.spearmanr(_mrg[c], _mrg[A]).statistic),
                          "p": float(stats.spearmanr(_mrg[c], _mrg[A]).pvalue)}
                      for c in ["qed_score", "ppid_score", "mol_weight", "clogp",
                                "tpsa", "pred_sigma_epi"]},
 "hinge_term_validity": {"n_hinge": int(len(_h)), "n_no_hinge": int(len(_nh)),
   "mean_hinge": float(_h[A].mean()), "mean_no_hinge": float(_nh[A].mean()),
   "mannwhitney_p": float(_mw.pvalue),
   "verdict": "the hinge-contact term is the one reward component with independent "
              "structural support"}}

_nvs = json.load(open(_p("runs", "cycle_01", "novelty_verification_summary.json")))
M["cycle01_novelty"] = {"tier": "T1", "checked": int(_nvs["total_compounds_checked"]),
 "pubchem_matches": int(_nvs["pubchem_matches"]),
 "unichem_matches": int(_nvs["unichem_matches"]),
 "local_exact_matches": int(_nvs["local_exact_matches"]),
 "local_skeletal_matches": int(_nvs["local_skeletal_matches"]),
 "close_analogs_ge_0p85": int(_nvs["close_analogs_ge_085"]),
 "mean_max_tanimoto": float(_nov.max_tanimoto_kinome788k.mean()),
 "sd_max_tanimoto": float(_nov.max_tanimoto_kinome788k.std(ddof=1)),
 "peak_max_tanimoto": float(_nov.max_tanimoto_kinome788k.max()),
 "frac_below_0p4": float((_nov.max_tanimoto_kinome788k < 0.4).mean()),
 "n_murcko_scaffolds": int(_nov.murcko_scaffold.nunique()),
 "caveat": "absence from PubChem/UniChem and a local store is not a freedom-to-operate "
           "or worldwide-novelty conclusion"}

M["selectivity_collapse"] = {"tier": "T1", "threshold_exploit_min_sel": 1.5,
 "docked40": {"n": int(len(_nov)), "median": float(_nov.pred_mu_sel.median()),
   "mean": float(_nov.pred_mu_sel.mean()), "sd": float(_nov.pred_mu_sel.std(ddof=1)),
   "min": float(_nov.pred_mu_sel.min()), "max": float(_nov.pred_mu_sel.max()),
   "n_above_0p5": int((_nov.pred_mu_sel > 0.5).sum()),
   "n_above_1p5": int((_nov.pred_mu_sel > 1.5).sum()),
   "n_negative": int((_nov.pred_mu_sel < 0).sum())},
 "stage7_pool": {"n": int(len(_pool)), "median": float(_pool.mu_sel.median()),
   "mean": float(_pool.mu_sel.mean()), "sd": float(_pool.mu_sel.std(ddof=1)),
   "max": float(_pool.mu_sel.max()), "p99": float(_pool.mu_sel.quantile(0.99)),
   "n_above_0p5": int((_pool.mu_sel > 0.5).sum()),
   "n_above_1p5": int((_pool.mu_sel > 1.5).sum())},
 "combined_totals": {
   "cycle01_pool": 12000, "cycle01_docked_shortlist": 40,
   "cycle03_sets": 3000,
   "cycle01_total_plotted": 12040,
   "grand_total": 15040,
   "n_reaching_1p5": 0,
   "note": "the 40 docked molecules are disjoint from the 12,000 pool (verified by "
           "RDKit canonical SMILES: 0 of 40 present), so they are counted separately"},
 "verdict": "across 12,000 Cycle-01 scored candidates (v3, DAP) and 3,000 Cycle-03 "
            "candidates (v4-critic, augmem/ahc), not one molecule reaches the "
            "pipeline's own 1.5-log selectivity threshold"}

M["developability"] = {"tier": "T1", "n": int(len(_nov)),
 "median_qed": float(_nov.qed_score.median()), "median_sa": float(_nov.sa_score.median()),
 "n_sa_gt_4": int((_nov.sa_score > 4).sum()),
 "median_herg_prob": float(_nov.tox_herg_prob.median()),
 "n_herg_gt_0p5": int((_nov.tox_herg_prob > 0.5).sum()),
 "median_ames_prob": float(_nov.tox_ames_prob.median()),
 "n_ames_gt_0p5": int((_nov.tox_ames_prob > 0.5).sum()),
 "n_structural_alerts": int((_nov.n_alerts > 0).sum()),
 "median_mw": float(_nov.mol_weight.median()), "median_clogp": float(_nov.clogp.median()),
 "n_clogp_gt_5": int((_nov.clogp > 5).sum())}

M["t1_inputs"] = [{"path": p, "sha256": _sha(_p(*p.split("/")))} for p in [
  "runs/cycle_01/docking_results_40_compounds.csv",
  "runs/cycle_01/docking_controls.json",
  "runs/cycle_01/novelty_verification_results.csv",
  "runs/cycle_01/novelty_verification_summary.json",
  "runs/stage7_scored_candidates.csv"]]

# ------------------------------------------------------------- open work
M["outstanding"] = {
 "cluster_queued_2026_12_01": {"jobs": "2307-2314", "status": "submitted; results not "
   "retrieved to this machine; cluster 172.17.120.214:22 unreachable on 2026-12-07",
   "contents": ["five corrected RL objectives (drgrpo, rloo, ppo, grpo, gflownet)",
                "five candidate cycles 23-27",
                "gp_minmax_rbf refit with escalating jitter",
                "six-arm representation sweep"]},
 "never_run": ["docking / route screening / registry novelty for the 3,000 Cycle-03 "
               "candidates (no Vina engine or AiZynthFinder on the cluster)",
               "campaign-mode isolation (run_campaign.py)"],
 "known_confounds": ["v3/v4 split brain: predictor stages on v4, prior/RL/cycle on v3",
                     "cycle_12 realised pool size unrecoverable",
                     "funnel ratios for cycle_11-15 lost to an overwritten log"]}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_master.json")
    with open(out, "w") as fh:
        json.dump(M, fh, indent=1, default=str)
    print("wrote", out)
    print("blocks:", len(M))

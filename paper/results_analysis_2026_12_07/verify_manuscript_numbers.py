"""Assert that every headline number in tnk1_audit_ieee.tex matches results_master.json.

Run after any edit to the manuscript. A FAIL means the paper and the data disagree.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(HERE, "results_master.json")))
TEX = open(os.path.join(HERE, "tnk1_audit_ieee.tex"), encoding="utf-8").read()

ok = bad = 0
def check(label, needle, expected=None, actual=None):
    """needle must appear in the manuscript; expected/actual must agree if given."""
    global ok, bad
    present = needle in TEX
    agree = True if expected is None else (
        abs(float(expected) - float(actual)) < 10 ** -(len(str(expected).split(".")[-1])))
    if present and agree:
        ok += 1
        print(f"  PASS  {label}")
    else:
        bad += 1
        why = "not found in manuscript" if not present else \
              f"manuscript says {expected}, data says {actual}"
        print(f"  FAIL  {label}: {why}  [{needle[:48]}]")

print("== critic, v3 (Tier 1) ==")
v3 = dict((m, (r, e)) for m, r, e in M["critic"]["v3"]["rows"])
check("RF v3 RMSE 0.675",       "RMSE 0.675", 0.675, round(v3["RF"][1], 3))
check("ensemble v3 RMSE 0.954", "0.954",      0.954, round(v3["DeepEnsemble"][1], 3))
check("RF v3 rho 0.686",        "0.686",      0.686, round(v3["RF"][0], 3))
check("ensemble v3 rho 0.501",  "0.501",      0.501, round(v3["DeepEnsemble"][0], 3))
p = M["critic"]["v3"]["paired_vs_ensemble"]["RF"]
check("29.2% reduction",        "29.2\\%",    29.2,  round(p["rmse_gain_frac"] * 100, 1))
check("fold Wilcoxon 0.0625",   "0.0625",     0.0625, p["fold_wilcoxon_p"])
check("row Wilcoxon 8.6e-4",    "8.6\\times10^{-4}", 8.6,
      round(p["row_wilcoxon_p"] * 1e4, 1))

print("== critic, v4 (Tier 2) ==")
v4 = dict((m, (r, e)) for m, r, e in M["critic"]["v4"]["rows"])
check("RF v4 RMSE 0.671",       "RF 0.671", 0.671, v4["RF"][1])
check("ensemble v4 RMSE 0.913", "0.913",    0.913, v4["DeepEnsemble"][1])
check("ensemble v4 rho 0.446",  "0.446",    0.446, v4["DeepEnsemble"][0])

print("== uncertainty ==")
es = dict((n, v) for n, v, _ in M["uncertainty"]["err_sigma_rho"]["rows"])
check("ensemble err-sigma -0.003", "-0.003", -0.003, es["DeepEnsemble (raw)"])
check("MC dropout -0.222",         "-0.222", -0.222, es["DeepEnsemble (MC-dropout)"])
check("extratrees +0.407",         "0.407",   0.407, es["extratrees"])
c = M["uncertainty"]["conformal"]
check("tau 1.131",  "1.131", 1.131, round(c["tau"], 3))
check("q 1.893",    "1.893", 1.893, round(c["q"], 3))
check("oof rho +0.354", "0.354", 0.354,
      round(M["uncertainty"]["v3_verified"]["oof_total_sd_rho"], 3))

print("== ablation / transfer ==")
ab = dict((r[0], r[2]) for r in M["ablation"]["rows"])
check("A0 1.144", "1.144", 1.144, ab["A0"])
check("A5 0.560", "0.560", 0.560, ab["A5"])
check("A7 0.587", "0.587", 0.587, ab["A7"])
check("A1 5.027", "5.027", 5.027, ab["A1"])
check("51% reduction", "51\\%", 51.0,
      round(M["ablation"]["a0_to_a5_rmse_reduction"] * 100, 0))
check("Morgan RF held-out 0.442", "0.442", 0.442,
      M["ablation"]["morgan_rf_heldout"]["rmse"])
check("all Holm p = 1.0", "p = 1.0$", 1.0, M["finetune"]["all_holm_p"])

print("== RL ==")
rl = dict((r[0], r) for r in M["rl"]["rows"])
check("DAP 7.33x",     "7.33", 7.33, rl["dap"][3])
check("AHC 6.65x",     "6.65", 6.65, rl["ahc"][3])
check("augmem 6.33x",  "6.33", 6.33, rl["augmem"][3])
check("prior 0.0766",  "0.0766", 0.0766, M["rl"]["prior_baseline"])
check("DAP T1 7.28x",  "7.28", 7.28, round(M["dap_v3_verified"]["reward_multiple"], 2))

print("== optimism ==")
op = dict((r[0], r) for r in M["optimism"]["rows"])
check("augmem frac 0.987", "0.987", 0.987, op["augmem"][2])
check("ahc frac 0.995",    "0.995", 0.995, op["ahc"][2])
check("augmem gap +0.788", "0.788", 0.788, op["augmem"][3])
check("ahc gap +0.821",    "0.821", 0.821, op["ahc"][3])
check("augmem r +0.618",   "0.618", 0.618, op["augmem"][4])
check("ppo frac 0.324",    "0.324", 0.324, op["ppo"][2])
check("gap p99 0.996",     "0.996", 0.996, M["optimism"]["gap_p99"])

print("== docking (Tier 1, recomputed) ==")
d, cc = M["cycle01_docking"], M["cycle01_controls"]
check("candidate mean -7.30", "-7.30 \\pm 1.46", -7.30, round(d["affinity_kcal_mol"]["mean"], 2))
check("candidate sd 1.46",    "1.46",   1.46,  round(d["affinity_kcal_mol"]["sd"], 2))
check("control mean -8.68",   "-8.68",  -8.68, round(cc["control_mean"], 2))
check("gap 1.37",             "1.37",   1.37,  round(cc["gap_kcal_mol"], 2))
check("Cohen d 0.94",         "d = 0.94", 0.94, round(cc["cohen_d"], 2))
check("7 of 40 beat ctrl mean", "7 of 40", 7, cc["n_better_than_control_mean"])
check("1 of 40 beat best ctrl", "1 of 40", 1, cc["n_better_than_best_control"])
check("t p 6.0e-7", "6.0\\times10^{-7}", 6.0, round(cc["t_p_two_sided"] * 1e7, 1))
check("hinge 27/40", "27/40", 27, d["hinge_contact_n"])

o = M["cycle01_orthogonality"]
check("critic-dock rho +0.152", "+0.152", 0.152,
      round(o["critic_pic50_vs_docking"]["spearman"], 3))
check("critic-dock p 0.35", "p = 0.35", 0.35,
      round(o["critic_pic50_vs_docking"]["p"], 2))
check("reward-dock -0.507", "-0.507", -0.507,
      round(o["composite_reward_vs_docking"]["spearman"], 3))
check("SA-dock +0.753", "+0.753", 0.753, round(o["sa_score_vs_docking"]["spearman"], 3))
h = o["hinge_term_validity"]
check("hinge -7.66 vs -6.56", "-7.66$ vs $-6.56", -7.66, round(h["mean_hinge"], 2))
check("hinge MW p 0.035", "p = 0.035", 0.035, round(h["mannwhitney_p"], 3))

print("== novelty & selectivity (Tier 1) ==")
n = M["cycle01_novelty"]
check("tanimoto 0.405", "0.405", 0.405, round(n["mean_max_tanimoto"], 3))
check("peak 0.542",     "0.542", 0.542, n["peak_max_tanimoto"])
check("22 scaffolds",   "22 Murcko", 22, n["n_murcko_scaffolds"])
check("pubchem 0",      "absent from PubChem", 0, n["pubchem_matches"])

sc = M["selectivity_collapse"]
check("docked median -1.09", "-1.09", -1.09, round(sc["docked40"]["median"], 2))
check("pool median -1.23",   "-1.23", -1.23, round(sc["stage7_pool"]["median"], 2))
check("pool max +0.25",      "+0.25", 0.25,  round(sc["stage7_pool"]["max"], 2))
check("pool p99 -0.28",      "-0.28", -0.28, round(sc["stage7_pool"]["p99"], 2))
ct = sc["combined_totals"]
check("0 above 1.5 in pool", "15{,}040", 0, sc["stage7_pool"]["n_above_1p5"])
total = (sc["stage7_pool"]["n"] + sc["docked40"]["n"]
         + sum(M["candidates_v4"]["sets"][k]["n"] for k in ("cycle_11", "cycle_12")))
check("15,040 grand total", "15{,}040", 15040, total)
check("12,040 Cycle-01 plotted", "12{,}040", 12040,
      sc["stage7_pool"]["n"] + sc["docked40"]["n"])
check("master grand_total agrees", "15{,}040", 15040, ct["grand_total"])

print("== data ==")
dv = M["data"]["freezes"]
check("v3 rows", "1{,}103{,}498", 1103498, dv["v3"]["rows"])
check("v4 rows", "756{,}714",      756714, dv["v4"]["rows"])
check("53.8% duplicated", "53.8\\%", 53.8, round(dv["v3"]["frac_dup"] * 100, 1))
check("172 exact", "172 exact", 172, M["data"]["tnk1"]["exact"])
check("127 dev", "127 development", 127, M["data"]["tnk1"]["dev_exact_rows"])
check("45 test", "45 held-out", 45, M["data"]["tnk1"]["test_exact_rows"])

print(f"\n{ok} passed, {bad} failed")
sys.exit(1 if bad else 0)

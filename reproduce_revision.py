"""Augmentation versus duplication (multi-class macro-F1): means, paired differences, Holm-adjusted tests and TOST.

Rebuilds the main augmentation table from the per-seed files in results_revision/.
Usage: python reproduce_revision.py
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
from reproduce_tables import t_interval, holm, tost_p, ci90

GEN = [("smote", "SMOTE"), ("copula", "Gaussian copula"), ("ctgan_c0", "CTGAN (base)"), ("ctgan_c1", "CTGAN (tuned)"),
       ("tvae_c0", "TVAE (base)"), ("tvae_c2", "TVAE (tuned)"), ("ddpm_c1", "TabDDPM (tuned)")]
MINOR = {"unsw_nb15": ["Analysis", "Backdoor", "Shellcode", "Worms"], "nsl_kdd": ["R2L", "U2R"]}

def load(ds):
    r = pd.read_csv(f"results_revision/{ds}/regimes_per_seed.csv")
    r = r.drop_duplicates(subset=["seed", "method", "regime", "model", "task", "param"], keep="last")
    cw = pd.read_csv(f"results_revision/{ds}/class_weighted.csv").drop_duplicates(["seed", "model"], keep="last")
    return r[r.task == "multiclass"], cw

def S(r, m, reg, mo, col):
    q = r[(r.method == m) & (r.regime == reg) & (r.model == mo)]
    return q.set_index("seed")[col].sort_index()

def run(ds):
    r, cw = load(ds)
    cols = ["macro_f1"] + [f"recall_{c}" for c in MINOR[ds]]
    rows, fam = [], []
    for mo in ("RF", "XGB"):
        base = S(r, "real", "R0", mo, "macro_f1"); dup = S(r, "real", "R1_ROS", mo, "macro_f1")
        assert len(base) == 5 and len(dup) == 5, (ds, mo)
        items = [("real", "R0", "Real only"), ("real", "R1_ROS", "Duplication"), ("cw", "cw", "Class weights")] + [(m, "R1", n) for m, n in GEN]
        for m, reg, name in items:
            if m == "cw":
                q = cw[cw.model == mo].set_index("seed").sort_index()
            else:
                q = r[(r.method == m) & (r.regime == reg) & (r.model == mo)].set_index("seed").sort_index()
            if len(q) != 5 and not (m == "ctgan_c1" and len(q) >= 3):
                if len(q): print(f"  !! {ds} {m} {mo}: only {len(q)} seeds - skipped", file=sys.stderr)
                continue
            d0 = (q.macro_f1 - base).dropna().to_numpy(); d1 = (q.macro_f1 - dup).dropna().to_numpy()
            row = dict(n=len(q), dataset=ds, detector=mo, method=m, name=name, f1=q.macro_f1.mean(), f1_sd=q.macro_f1.std(ddof=1),
                       d_r0=d0.mean(), ci_r0=t_interval(d0), d_dup=d1.mean(), ci_dup=t_interval(d1))
            for c in cols[1:]:
                row[c] = q[c].mean()
            if reg == "R1":
                fam.append((len(rows), d1))
            rows.append(row)
    p = holm([stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0 for _, d in fam])
    pe = holm([tost_p(d) if d.std() > 0 else (0.0 if abs(d.mean()) < 0.01 else 1.0) for _, d in fam])
    for (i, d), ph, peq in zip(fam, p, pe):
        lo, hi = ci90(d)
        verdict = ("equivalent" if peq < 0.05 else "worse" if (ph < 0.05 and d.mean() < 0) else
                   "better" if (ph < 0.05 and d.mean() > 0) else "inconclusive")
        rows[i].update(p_holm=ph, p_tost_holm=peq, verdict=verdict, family=len(fam))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    out = pd.concat([run(d) for d in ("unsw_nb15", "nsl_kdd")])
    os.makedirs("tables", exist_ok=True)
    out.to_csv("tables/augmentation_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[["dataset", "detector", "name", "f1", "d_r0", "d_dup", "ci_dup", "p_holm", "p_tost_holm", "verdict"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

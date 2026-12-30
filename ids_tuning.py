"""Hyperparameter tuning of CTGAN, TVAE and TabDDPM, and generation with a chosen setting.

Generators are fitted per class on training rows only. Select the dataset with DS=unsw_nb15
(default) or DS=nsl_kdd.

  python ids_tuning.py tune ctgan tvae ddpm
      try the declared settings on seed 0; score = mean validation macro-F1 (random forest and
      XGBoost, multi-class) after 100% augmentation of the rare classes
  python ids_tuning.py gen <family_cK> <seeds, comma separated> [classes, comma separated]
      generate with setting K of a family, e.g. gen ddpm_c1 0,1,2,3,4 R2L,U2R
"""
from __future__ import annotations

import json, math, os, sys, time

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
import ids_eval as E
from ids_synth import auto_discrete, postprocess, quality, safe
from ids_diffusion import gen_ddpm

DS = os.environ.get("DS", "unsw_nb15")
MINORITY = {"unsw_nb15": ["Analysis", "Backdoor", "Shellcode", "Worms"], "nsl_kdd": ["R2L", "U2R"]}[DS]

SPACE = {
    # c0 is the base setting (ctgan package architecture, 100 epochs, at least 1,500 optimiser steps)
    "ctgan": [
        dict(min_steps=1500, epochs=100),
        dict(min_steps=3000, epochs=200),
        dict(min_steps=1500, epochs=100, generator_dim=(512, 512), discriminator_dim=(512, 512)),
        dict(min_steps=1500, epochs=100, generator_lr=1e-3, discriminator_lr=1e-3),
        dict(min_steps=1500, epochs=100, batch_size=100),
        dict(min_steps=3000, epochs=200, batch_size=200, embedding_dim=64),
    ],
    "tvae": [
        dict(min_steps=1500, epochs=100),
        dict(min_steps=1500, epochs=100, loss_factor=10),
        dict(min_steps=1500, epochs=100, compress_dims=(256, 256), decompress_dims=(256, 256)),
        dict(min_steps=3000, epochs=200),
        dict(min_steps=3000, epochs=200, batch_size=100),
        dict(min_steps=1500, epochs=100, embedding_dim=32),
    ],
    "ddpm": [
        dict(steps=3000, lr=1e-3, d_layers=[256, 256, 256], timesteps=100),
        dict(steps=6000, lr=1e-3, d_layers=[256, 256, 256], timesteps=100),
        dict(steps=3000, lr=2e-3, d_layers=[256, 256, 256], timesteps=100),
        dict(steps=3000, lr=1e-3, d_layers=[512, 512, 512, 512], timesteps=100),
        dict(steps=3000, lr=1e-3, d_layers=[256, 256, 256], timesteps=1000),
        dict(steps=6000, lr=3e-3, d_layers=[256, 256, 256], timesteps=1000),
    ],
}


def gen_ct(X, n, seed, num, cat, family, **hp):
    from ctgan import CTGAN, TVAE

    hp = dict(hp)
    min_steps, epochs = hp.pop("min_steps"), hp.pop("epochs")
    bs_max = hp.pop("batch_size", 500)
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = len(X)
    bs = max(10, min(bs_max, (m // 10) * 10))
    ep = max(epochs, math.ceil(min_steps / max(m // bs, 1)))
    const = {c: X[c].iloc[0] for c in num + cat if X[c].nunique() == 1}
    num_f = [c for c in num if c not in const]
    cat_f = [c for c in cat if c not in const]
    df = X[num_f + cat_f].copy()
    for c in cat_f:
        df[c] = df[c].astype(str)
    Cls = CTGAN if family == "ctgan" else TVAE
    model = Cls(epochs=ep, batch_size=bs, enable_gpu=False, **hp)
    if hasattr(model, "set_random_state"):
        model.set_random_state(seed)
    model.fit(df, discrete_columns=auto_discrete(X, num_f, cat_f))
    S = model.sample(n)
    for c, v in const.items():
        S[c] = v
    return S


def load(seed):
    tr, va, te, sc = E.load_split(DS, seed)
    num = [c for c in sc["numeric"] if tr[c].nunique() > 1]
    cat = list(sc["categorical"])
    for d in (tr, va, te):
        for c in cat:
            d[c] = d[c].astype(str)
        d["category"] = d["category"].astype(str)
    return tr, va, te, sc, num, cat


def generate(tag, seed, classes):
    family, k = tag.rsplit("_c", 1)
    hp = SPACE[family][int(k)]
    tr, _, _, sc, num, cat = load(seed)
    out_dir = E.path("synth", DS, "", f"seed{seed}", tag)
    os.makedirs(out_dir, exist_ok=True)
    for cls in classes or sc["classes"]:
        f = os.path.join(out_dir, f"{safe(cls)}.parquet")
        if os.path.exists(f):
            continue
        real = tr[tr["category"] == cls]
        fit = real if len(real) <= 10000 else real.sample(10000, random_state=seed)
        t0 = time.time()
        if family == "ddpm":
            S = gen_ddpm(fit[num + cat], len(real), seed, num, cat, **hp)
        else:
            S = gen_ct(fit[num + cat], len(real), seed, num, cat, family, **hp)
        secs = time.time() - t0
        S = postprocess(S, real, num, cat)
        q = quality(real, S, num, cat, seed)
        S["category"], S["binary"], S["synthetic"] = cls, np.int8(cls != "Benign"), np.int8(1)
        for c in cat:
            S[c] = S[c].astype("category")
        S.to_parquet(f + ".tmp", index=False)
        os.replace(f + ".tmp", f)
        row = dict(seed=seed, method=tag, cls=cls, n_real=len(real), n_fit=len(fit), seconds=round(secs, 1), **q)
        log = os.path.join(E.ROOT, f"log_{DS}_{family}.csv")
        pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
        print(f"[done] {tag} seed{seed} {cls:14s} {secs:7.1f}s KS {q['mean_ks']:.3f}", flush=True)


def val_score(tag, seed=0):
    tr, va, _, sc, num, cat = load(seed)
    classes = sc["classes"]
    cidx = {c: i for i, c in enumerate(classes)}
    prep = E.Prep(sc).fit(tr)
    keep = prep.names + ["category"]
    parts = [tr[keep]]
    if tag != "R0":
        for c in MINORITY:
            if tag == "ROS":
                parts.append(tr[tr["category"] == c][keep])
            else:
                s = pd.read_parquet(E.path("synth", DS, "", f"seed{seed}", tag, f"{safe(c)}.parquet"))
                for k in cat:
                    s[k] = s[k].astype(str)
                s["category"] = s["category"].astype(str)
                parts.append(s[keep])
    mix = pd.concat(parts, ignore_index=True)
    X, y = prep.transform(mix), np.array([cidx[c] for c in mix["category"]])
    Xv, yv = prep.transform(va), va["category"].values
    out = {}
    for m in ("rf", "xgb"):
        name, clf = E.make_multi(m, seed)
        clf.fit(X, y)
        pred = np.array(classes)[clf.predict(Xv).astype(int)]
        out[name] = E.multiclass_metrics(yv, pred, classes)["macro_f1"]
    return out


# settings searched for each family (as reported in the paper)
SEARCHED = {"ctgan": [0, 1, 3, 4], "tvae": [0, 1, 2, 3, 4, 5], "ddpm": [0, 1, 2, 3]}


def tune(family):
    res = os.path.join(E.ROOT, f"tune_{family}.csv")
    for k in SEARCHED[family]:
        tag = f"{family}_c{k}"
        if os.path.exists(res) and tag in set(pd.read_csv(res)["tag"]):
            continue
        t0 = time.time()
        generate(tag, 0, MINORITY)
        sc = val_score(tag)
        row = dict(tag=tag, setting=json.dumps(SPACE[family][k]), val_rf=sc["RF"], val_xgb=sc["XGB"],
                   score=(sc["RF"] + sc["XGB"]) / 2, minutes=round((time.time() - t0) / 60, 1))
        pd.DataFrame([row]).to_csv(res, mode="a", header=not os.path.exists(res), index=False)
        print(f"[tune] {tag} score {row['score']:.4f} rf {sc['RF']:.4f} xgb {sc['XGB']:.4f} ({row['minutes']} min)", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        for fam in sys.argv[2:]:
            tune(fam)
    elif cmd == "gen":
        tag, seeds = sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
        classes = sys.argv[4].split(",") if len(sys.argv) > 4 else None
        for s in seeds:
            generate(tag, s, classes)

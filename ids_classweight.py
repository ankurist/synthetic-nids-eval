"""Class-weighted real-only baseline, multi-class, five seeds.

Usage: python ids_classweight.py <dataset>
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
import ids_eval as E
ds = sys.argv[1]
out = E.path("results", ds, "class_weighted.csv")
rows = []
for seed in range(5):
    tr, va, te, sc = E.load_split(ds, seed)
    classes = sc["classes"]; cidx = {c: i for i, c in enumerate(classes)}
    prep = E.Prep(sc).fit(tr); X, Xt = prep.transform(tr), prep.transform(te)
    y = np.array([cidx[c] for c in tr["category"].astype(str)]); yt = te["category"].astype(str).values
    for m in ("rf", "xgb"):
        name, clf = E.make_multi(m, seed)
        clf.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        pred = np.array(classes)[clf.predict(Xt).astype(int)]
        rows.append(dict(seed=seed, model=name, **E.multiclass_metrics(yt, pred, classes)))
    pd.DataFrame(rows).to_csv(out, index=False)
    print("class-weighted", ds, "seed", seed, flush=True)

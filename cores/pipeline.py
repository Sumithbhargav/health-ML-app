"""Modelling code for the diabetes predictor, copied from `diabetes_prediction_cv_three_models.ipynb`.

Only mechanical changes were made so the code can run outside the notebook:
  * the global `DEVICE` is passed in as an argument;
  * TabPFN helpers take the context rows directly instead of a fold index.
Architectures, hyper-parameters, preprocessing and the threshold rule are unchanged.
"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
MIN_ABS_CORR = 0.05            # notebook: weak-feature filter
INNER_VAL = 0.15               # notebook: share held back (real prevalence) for early stopping / meta-learner / thresholds
MAX_EPOCHS = 60                # notebook: MAX_EPOCHS when FAST_MODE = False
TABPFN_ROW_LIMIT = 10_000
TABPFN_BATCH = 8_000

# ---- tuned settings printed by the notebook (sections 4.1b, 4.2b, 4.3b) ----
NN_TUNED = {'width': 64, 'n_blocks': 3, 'dropout': 0.37483858318162244, 'lr': 0.00017866858288638677,
            'weight_decay': 0.00033408858148492175, 'batch_size': 256}
TABPFN_TUNED = {'n_estimators': 8, 'softmax_temperature': 1.039196365086843}
HGB_TUNED = {'learning_rate': 0.20338364650359916, 'max_iter': 200, 'max_leaf_nodes': 18, 'max_depth': 4,
             'min_samples_leaf': 53, 'l2_regularization': 0.0028200910592965744}
META_C_TUNED = 0.1

# ---- out-of-fold results from the notebook (tuned models @ screening threshold, 47,197 records) ----
CV_RESULTS = {
    "Custom NN":            dict(auc=0.7955, recall=0.8602, precision=0.2669, accuracy=0.6265, threshold=0.4068),
    "TabPFN (pre-trained)": dict(auc=0.7984, recall=0.8505, precision=0.2716, accuracy=0.6372, threshold=0.1657),
    "Hybrid (stack)":       dict(auc=0.8042, recall=0.8367, precision=0.2807, accuracy=0.6557, threshold=0.4474),
}


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ preprocessing (notebook §3)
def make_preprocessor(num, ordn, binc, nom):
    try: ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError: ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)          # older scikit-learn
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("ordinal", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ordn),
        ("binary", SimpleImputer(strategy="most_frequent"), binc),
        ("nominal", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)]), nom),
    ], remainder="drop").set_output(transform="pandas")


def oversample(Xd, yd, minority_ratio=1.0, seed=SEED):
    """Raise the minority class to `minority_ratio` x the majority: SMOTENC if imbalanced-learn is available, else random oversampling."""
    cat_mask = [c.startswith(("binary__", "nominal__")) for c in Xd.columns]
    try:
        from imblearn.over_sampling import SMOTENC
        Xr, yr = SMOTENC(categorical_features=cat_mask, sampling_strategy=minority_ratio, k_neighbors=5, random_state=seed).fit_resample(Xd, yd)
        return Xr, np.asarray(yr), "SMOTENC"
    except ImportError:
        rng = np.random.RandomState(seed); pos = np.where(yd == 1)[0]
        extra = rng.choice(pos, int(minority_ratio * (yd == 0).sum()) - len(pos), replace=True)
        return pd.concat([Xd, Xd.iloc[extra]], ignore_index=True), np.concatenate([yd, yd[extra]]), "random oversampling (fallback)"


def best_f2_threshold(y_, p):
    """Threshold that maximises F2 (recall weighted 2x precision) - the screening-oriented operating point."""
    prec, rec, thr = precision_recall_curve(y_, p)
    f2 = 5 * prec[:-1] * rec[:-1] / np.maximum(4 * prec[:-1] + rec[:-1], 1e-12)
    i = int(np.nanargmax(f2)); return float(f2[i]), float(thr[i])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


# ------------------------------------------------------------------ Model 1: residual MLP (notebook §4.1)
def _torch():
    import torch, torch.nn as nn
    return torch, nn


def build_mlp_classes():
    torch, nn = _torch()

    class ResBlock(nn.Module):
        """BatchNorm -> SiLU -> Dropout -> Linear, with an identity skip connection."""
        def __init__(self, d, dropout):
            super().__init__()
            self.f = nn.Sequential(nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        def forward(self, x): return x + self.f(x)

    class TabularResMLP(nn.Module):
        def __init__(self, n_in, width=128, n_blocks=2, dropout=0.2):
            super().__init__()
            self.stem = nn.Linear(n_in, width)
            self.blocks = nn.Sequential(*[ResBlock(width, dropout) for _ in range(n_blocks)])
            self.head = nn.Sequential(nn.BatchNorm1d(width), nn.SiLU(), nn.Linear(width, 1))
        def forward(self, x): return self.head(self.blocks(self.stem(x))).squeeze(-1)

    return ResBlock, TabularResMLP


def make_mlp(n_in, p):
    _, TabularResMLP = build_mlp_classes()
    return TabularResMLP(n_in, p["width"], p["n_blocks"], p["dropout"])


def predict_nn(model, X_, device="cpu"):
    torch, _ = _torch()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(X_, dtype=torch.float32, device=device))).cpu().numpy()


def train_nn(Xtr, ytr, Xva, yva, p, max_epochs, device="cpu", patience=8, seed=SEED, log=print):
    """AdamW + BCE; early stopping on validation ROC-AUC; returns the best-epoch model."""
    torch, nn = _torch()
    set_seed(seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=device); yt_ = torch.as_tensor(ytr, dtype=torch.float32, device=device)
    Xv = torch.as_tensor(Xva, dtype=torch.float32, device=device)
    n, bs = len(Xt), p["batch_size"]
    model = make_mlp(Xt.shape[1], p).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    g = torch.Generator(); g.manual_seed(seed)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, bad = -1.0, None, 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        for k in range(0, n - bs + 1, bs):               # drop the last partial batch (BatchNorm-safe)
            idx = perm[k:k + bs]
            opt.zero_grad(); loss_fn(model(Xt[idx]), yt_[idx]).backward(); opt.step()
        auc = roc_auc_score(yva, predict_nn(model, Xv, device))
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
        log(f"  [Custom NN] epoch {epoch + 1}: inner-val AUC {auc:.4f} (best {best_auc:.4f})")
    model.load_state_dict(best_state)
    return model, best_auc


# ------------------------------------------------------------------ Model 2: TabPFN v2 (notebook §4.2)
def tabpfn_chunks(yf, seed=SEED):
    """All balanced fit rows split into disjoint stratified chunks, each under the 10k limit."""
    n_chunks = int(np.ceil(len(yf) / TABPFN_ROW_LIMIT))
    if n_chunks == 1:
        return [np.arange(len(yf))]
    return [idx for _, idx in StratifiedKFold(n_chunks, shuffle=True, random_state=seed).split(np.zeros(len(yf)), yf.astype(int))]


def make_tabpfn(n_estimators=4, softmax_temperature=0.9, device="cpu", fit_mode=None):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    kw = dict(n_estimators=n_estimators, softmax_temperature=softmax_temperature,
              device=device, random_state=SEED, ignore_pretraining_limits=(device == "cpu"))
    if fit_mode:
        kw["fit_mode"] = fit_mode
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, **kw)


def tabpfn_predict(clf, X_, batch=TABPFN_BATCH):
    out, i = [], 0
    while i < len(X_):
        try:
            out.append(clf.predict_proba(X_[i:i + batch])[:, 1]); i += batch
        except Exception as e:
            if "out of memory" not in str(e).lower() or batch <= 500: raise
            import torch; torch.cuda.empty_cache(); batch //= 2
    return np.concatenate(out)


def fit_tabpfn_ensemble(Xf, yf, chunks, params, device="cpu", fit_mode=None, log=print):
    """One TabPFN per chunk ('fit' stores the context; no gradient steps)."""
    models = []
    for j, idx in enumerate(chunks):
        models.append(make_tabpfn(params["n_estimators"], params["softmax_temperature"], device, fit_mode)
                      .fit(Xf[idx], yf[idx].astype(int)))
        log(f"  [TabPFN] context chunk {j + 1}/{len(chunks)} ready ({len(idx):,} rows)")
    return models


def predict_tabpfn_ensemble(models, X_):
    return np.mean([tabpfn_predict(m, X_) for m in models], axis=0)

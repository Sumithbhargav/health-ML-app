"""Save / load the exported diabetes models and run predictions.

Bundle layout (written by scripts/export_diabetes_models.py):
    models/diabetes/
        config.json            settings, thresholds, dropped features, library versions
        preprocessor.joblib    fitted ColumnTransformer (imputers, scaler, one-hot)
        custom_nn.pt           TabularResMLP state_dict
        tabpfn_context.npz     balanced fit rows + chunk ids (TabPFN's "training" = its context)
        grad_boosting.joblib   HistGradientBoostingClassifier (hybrid component)
        meta_learner.joblib    LogisticRegression stacking NN + TabPFN + boosting
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np

from . import pipeline as PL
from .features import build_features

FILES = ["config.json", "preprocessor.joblib", "custom_nn.pt", "tabpfn_context.npz",
         "grad_boosting.joblib", "meta_learner.joblib"]
MODEL_NAMES = ["Custom NN", "TabPFN (pre-trained)", "Hybrid (stack)"]


class BundleError(RuntimeError):
    pass


def missing_files(bundle_dir) -> list[str]:
    return [f for f in FILES if not (Path(bundle_dir) / f).exists()]


def save_bundle(out_dir, *, config, preprocessor, nn_model, Xf, yf, chunk_id, hgb, meta):
    import torch
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    torch.save({k: v.cpu() for k, v in nn_model.state_dict().items()}, out / "custom_nn.pt")
    np.savez_compressed(out / "tabpfn_context.npz", Xf=Xf.astype(np.float32), yf=yf.astype(np.int8),
                        chunk_id=chunk_id.astype(np.int16))
    joblib.dump(hgb, out / "grad_boosting.joblib")
    joblib.dump(meta, out / "meta_learner.joblib")
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)


def library_versions():
    import sklearn, torch
    v = {"scikit-learn": sklearn.__version__, "torch": torch.__version__, "numpy": np.__version__}
    try:
        import tabpfn; v["tabpfn"] = getattr(tabpfn, "__version__", "unknown")
    except ImportError:
        v["tabpfn"] = "not installed"
    return v


class DiabetesPredictor:
    """Loads the bundle once; `predict(raw_df)` returns the three models' probabilities and verdicts."""

    def __init__(self, bundle_dir, device=None, log=print):
        import torch
        self.dir = Path(bundle_dir)
        miss = missing_files(self.dir)
        if miss:
            raise BundleError("The diabetes models have not been exported yet (missing: " + ", ".join(miss) +
                              "). Run `python scripts/export_diabetes_models.py --data path/to/LLCP2025.csv` first.")
        self.config = json.loads((self.dir / "config.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.version_warnings = [f"{lib} {self.config['versions'].get(lib)} was used to export the models but "
                                 f"{now} is installed; results may differ slightly."
                                 for lib, now in library_versions().items()
                                 if lib in ("scikit-learn", "tabpfn") and self.config["versions"].get(lib) not in (None, now)]
        try:
            self.pre = joblib.load(self.dir / "preprocessor.joblib")
            self.hgb = joblib.load(self.dir / "grad_boosting.joblib")
            self.meta = joblib.load(self.dir / "meta_learner.joblib")
            self.nn = PL.make_mlp(self.config["n_inputs"], self.config["nn_params"])
            self.nn.load_state_dict(torch.load(self.dir / "custom_nn.pt", map_location="cpu", weights_only=True))
            self.nn.to(self.device).eval()
        except Exception as e:
            raise BundleError(f"The exported diabetes model files could not be loaded ({type(e).__name__}: {e}). "
                              "Re-run the export script with the library versions listed in requirements.txt.")
        z = np.load(self.dir / "tabpfn_context.npz")
        Xf, yf, cid = z["Xf"], z["yf"], z["chunk_id"]
        chunks = [np.where(cid == c)[0] for c in np.unique(cid)]
        fit_mode = os.environ.get("TABPFN_FIT_MODE") or None
        try:
            self.tabpfn = PL.fit_tabpfn_ensemble(Xf, yf, chunks, self.config["tabpfn_params"], self.device, fit_mode, log)
        except Exception as e:
            raise BundleError(f"TabPFN could not be prepared ({type(e).__name__}: {e}). On first use TabPFN downloads "
                              "its pre-trained weights from Hugging Face, so internet access is needed once.")
        self.thresholds = self.config["thresholds"]

    @property
    def hidden_raw_columns(self) -> set:
        return set(self.config.get("dropped_raw_columns", []))

    def transform(self, raw_df):
        X = build_features(raw_df)
        return self.pre.transform(X).to_numpy(np.float32)

    def predict(self, raw_df) -> list[dict]:
        Xp = self.transform(raw_df)
        p_nn = PL.predict_nn(self.nn, Xp, self.device)
        p_tp = PL.predict_tabpfn_ensemble(self.tabpfn, Xp)
        p_hgb = self.hgb.predict_proba(Xp)[:, 1]
        Z = np.column_stack([PL.logit(p_nn), PL.logit(p_tp), PL.logit(p_hgb)])
        p_hyb = self.meta.predict_proba(Z)[:, 1]
        out = []
        for name, p in zip(MODEL_NAMES, [p_nn, p_tp, p_hyb]):
            thr = float(self.thresholds[name]); p = float(p[0])
            out.append(dict(name=name, p=p, threshold=thr, positive=p >= thr,
                            cv=self.config["cv_results"].get(name, {})))
        out[2]["components"] = dict(zip(["Custom NN", "TabPFN", "Gradient boosting"],
                                        [float(p_nn[0]), float(p_tp[0]), float(p_hgb[0])]))
        return out


def combine(results: list[dict]) -> dict:
    votes = sum(r["positive"] for r in results)
    n = len(results)
    return dict(n_models=n, votes_positive=int(votes), positive=votes * 2 > n, unanimous=votes in (0, n))

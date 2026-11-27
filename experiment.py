"""Q Horizon: a reproducible four-qubit wine classification experiment.

The protocol below is fixed before viewing scores. No cloud account is needed.
Quantum circuits are simulated with Qiskit; the classifier is scikit-learn SVC.
See README.md and SOURCES.md for explanations, attribution and limitations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CS = [0.1, 1.0, 10.0]
SCALES = [float(np.pi / 4), float(np.pi / 2), float(np.pi)]
GAMMAS = [0.1, 1.0, 10.0]
SEEDS = [42, 2026]
MODELS = ["classical_rbf", "q_linked", "q_simple", "q_phase", "q_unlinked", "classical_full13"]
LABELS = {
    "classical_rbf": "Ordinary model (4 summaries)",
    "q_linked": "Quantum: linked, repeated input",
    "q_simple": "Quantum: simple input",
    "q_phase": "Quantum: two rotations",
    "q_unlinked": "Quantum: repeated input, no links",
    "classical_full13": "Ordinary model (all 13 measurements)",
    "q_unlinked_matched": "No links, same settings as linked",
    "majority": "Always predict most common class",
}
PROTOCOL = {
    "dataset": "UCI Wine via sklearn.datasets.load_wine; 178 rows; 13 features; 3 cultivars",
    "primary_comparison": ["q_linked", "classical_rbf"],
    "outer_seeds": SEEDS, "outer_folds": 5, "inner_folds": 3,
    "preprocessing": "training-only StandardScaler, PCA(4,whiten=True,svd_solver=full), tanh",
    "classical_full13_preprocessing": "training-only StandardScaler, no PCA or tanh",
    "C_values": CS, "quantum_angles": SCALES, "rbf_gamma_values": GAMMAS,
    "selection_metric": "mean inner-validation macro F1; first grid entry wins exact ties",
    "quantum_qubits": 4, "quantum_execution": "Qiskit exact statevector simulator, no hardware or shot noise",
    "notes": "Each of six tuned models has 9 candidates and identical inner folds. Ablations are secondary. Fold SD is descriptive, not a confidence interval. Do not select a headline winner from test scores.",
}


class FourSummaries:
    """Learn the data preparation on training samples only."""
    def fit(self, x):
        self.scaler = StandardScaler().fit(x)
        self.pca = PCA(n_components=4, whiten=True, svd_solver="full")
        self.pca.fit(self.scaler.transform(x))
        return self

    def transform(self, x):
        return np.tanh(self.pca.transform(self.scaler.transform(x)))


def make_circuit(x, scale, design="q_linked"):
    """Return a four-qubit data-encoding circuit, starting in |0000>.

    q_simple: RY(scale*x) on each qubit.
    q_phase: RY(scale*x), then RZ(scale*x) on each qubit.
    q_linked: RY layer, CZ(0,1),CZ(1,2),CZ(2,3), RY layer.
    q_unlinked: two RY layers, no CZ. This equals RY(2*scale*x).
    q_final_links: simple input then CZ chain; a mathematical control.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (4,):
        raise ValueError("Exactly four features/qubits are required.")
    qc = QuantumCircuit(4)
    for q, value in enumerate(x):
        qc.ry(float(scale * value), q)
    if design == "q_phase":
        for q, value in enumerate(x):
            qc.rz(float(scale * value), q)
    elif design in {"q_linked", "q_final_links"}:
        for q in range(3):
            qc.cz(q, q + 1)
    elif design not in {"q_simple", "q_unlinked"}:
        raise ValueError(f"Unknown circuit: {design}")
    if design in {"q_linked", "q_unlinked"}:
        for q, value in enumerate(x):
            qc.ry(float(scale * value), q)
    return qc


def states(x, scale, design):
    return np.asarray([Statevector.from_instruction(make_circuit(row, scale, design)).data for row in x])


def kernel(left, right):
    """K(x,z)=|<phi(x)|phi(z)>|^2. Rows contain quantum states."""
    return np.clip(np.abs(left.conj() @ right.T) ** 2, 0.0, 1.0)


def prepare(x_train, x_other, full=False):
    prep = StandardScaler().fit(x_train) if full else FourSummaries().fit(x_train)
    return prep.transform(x_train), prep.transform(x_other), prep


def tune(x, y, inner_splits, model):
    """Validation never sees outer test rows; all transformations refit per fold."""
    candidates = SCALES if model.startswith("q_") else GAMMAS
    scores = {(float(s), float(c)): [] for s in candidates for c in CS}
    for itrain, ival in inner_splits:
        a, b, _ = prepare(x[itrain], x[ival], full=(model == "classical_full13"))
        for s in candidates:
            if model.startswith("q_"):
                train_states, val_states = states(a, s, model), states(b, s, model)
                kt, kv = kernel(train_states, train_states), kernel(val_states, train_states)
            for c in CS:
                if model.startswith("q_"):
                    clf = SVC(C=c, kernel="precomputed").fit(kt, y[itrain])
                    pred = clf.predict(kv)
                else:
                    clf = SVC(C=c, gamma=s, kernel="rbf").fit(a, y[itrain])
                    pred = clf.predict(b)
                scores[(float(s), float(c))].append(f1_score(y[ival], pred, average="macro", zero_division=0))
    best = max(scores, key=lambda item: np.mean(scores[item]))
    records = [{"setting": s, "C": c, "validation_macro_f1": float(np.mean(v))} for (s,c),v in scores.items()]
    return best, records


def fit_predict(x_train, y_train, x_test, model, setting):
    start = perf_counter()
    a, b, prep = prepare(x_train, x_test, full=(model == "classical_full13"))
    s, c = setting
    if model.startswith("q_"):
        sa, sb = states(a, s, model), states(b, s, model)
        kt, kv = kernel(sa, sa), kernel(sb, sa)
        clf = SVC(C=c, kernel="precomputed").fit(kt, y_train)
        pred = clf.predict(kv)
    else:
        clf = SVC(C=c, gamma=s, kernel="rbf").fit(a, y_train)
        pred = clf.predict(b)
    elapsed = perf_counter() - start
    variance = float(prep.pca.explained_variance_ratio_.sum()) if hasattr(prep, "pca") else None
    return pred, elapsed, variance


def sanity_checks():
    """Independent circuit checks catch incorrect overlap or gate construction."""
    rng = np.random.default_rng(741)
    x = rng.uniform(-1, 1, size=(8, 4))
    scale = np.pi / 2
    simple = states(x, scale, "q_simple")
    k = kernel(simple, simple)
    analytical = np.prod(np.cos(scale * (x[:, None, :] - x[None, :, :]) / 2) ** 2, axis=2)
    np.testing.assert_allclose(k, analytical, atol=1e-12)
    invariance = float(np.max(np.abs(k - kernel(states(x, scale, "q_final_links"), states(x, scale, "q_final_links")))))
    assert invariance < 1e-12
    norms = []
    mineigs = []
    for design in ["q_simple", "q_phase", "q_linked", "q_unlinked"]:
        st = states(x, scale, design)
        kk = kernel(st, st)
        np.testing.assert_allclose(np.sum(np.abs(st)**2, axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(np.diag(kk), 1, atol=1e-12)
        np.testing.assert_allclose(kk, kk.T, atol=1e-12)
        mineigs.append(float(np.linalg.eigvalsh(kk).min()))
        assert mineigs[-1] > -1e-10
    unlinked = kernel(states(x, scale, "q_unlinked"), states(x, scale, "q_unlinked"))
    np.testing.assert_allclose(unlinked, kernel(states(x, 2*scale, "q_simple"), states(x, 2*scale, "q_simple")), atol=1e-12)
    return {"passed": True, "final_links_kernel_max_difference": invariance,
            "product_kernel_max_error": float(np.max(np.abs(k-analytical))),
            "smallest_checked_eigenvalue": min(mineigs)}


def run(out_dir=None, quick=False):
    out = Path(out_dir) if out_dir else ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2))
    checks = sanity_checks()
    data = load_wine()
    x, y = data.data, data.target
    assert x.shape == (178, 13) and np.isfinite(x).all()
    assert np.bincount(y).tolist() == [59, 71, 48]
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    pd.DataFrame(x, columns=data.feature_names).assign(cultivar=y).to_csv(data_dir/"wine.csv",index=False)
    rows, predictions, validations, partitions = [], [], [], []
    seeds = SEEDS[:1] if quick else SEEDS
    start_all = perf_counter()
    with threadpool_limits(limits=1):
        for repeat, seed in enumerate(seeds, 1):
            outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for fold, (train, test) in enumerate(outer.split(x,y),1):
                if quick and fold > 1:
                    break
                assert not set(train) & set(test)
                partitions.append({"repeat": repeat, "fold": fold, "train": train.tolist(), "test": test.tolist()})
                inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed+fold).split(x[train],y[train]))
                settings = {}
                fold_outputs = []
                for model in MODELS:
                    t0 = perf_counter()
                    setting, val = tune(x[train], y[train], inner, model)
                    tune_sec = perf_counter()-t0
                    settings[model] = setting
                    for record in val:
                        validations.append({"repeat":repeat,"fold":fold,"model":model,**record})
                    pred, seconds, variance = fit_predict(x[train],y[train],x[test],model,setting)
                    fold_outputs.append((model,pred,seconds,tune_sec,variance,setting))
                pred, seconds, variance = fit_predict(x[train],y[train],x[test],"q_unlinked",settings["q_linked"])
                fold_outputs.append(("q_unlinked_matched",pred,seconds,0.0,variance,settings["q_linked"]))
                majority = int(np.bincount(y[train]).argmax())
                fold_outputs.append(("majority",np.full(len(test),majority),0.0,0.0,None,(np.nan,np.nan)))
                for model,pred,seconds,tune_sec,variance,setting in fold_outputs:
                    acc = accuracy_score(y[test],pred)
                    f1 = f1_score(y[test],pred,average="macro",zero_division=0)
                    rows.append({"repeat":repeat,"seed":seed,"fold":fold,"model":model,
                                 "n_train":len(train),"n_test":len(test),"accuracy":acc,"macro_f1":f1,
                                 "final_fit_predict_seconds":seconds,"tuning_seconds":tune_sec,
                                 "setting":setting[0],"C":setting[1],"retained_variance":variance})
                    for ix,true,pr in zip(test,y[test],pred):
                        predictions.append({"repeat":repeat,"fold":fold,"model":model,"row":int(ix),"true":int(true),"predicted":int(pr)})
                pd.DataFrame(rows).to_csv(out/"fold_results.csv",index=False)
                print(f"Repeat {repeat}, fold {fold}: quantum {rows[-7]['accuracy']:.3f}; results checkpointed.",flush=True)
    df, preds = pd.DataFrame(rows), pd.DataFrame(predictions)
    df.to_csv(out/"fold_results.csv",index=False)
    preds.to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(validations).to_csv(out/"validation_scores.csv",index=False)
    (out/"partitions.json").write_text(json.dumps(partitions,indent=2))
    summary = df.groupby("model",sort=False).agg(
        mean_accuracy=("accuracy","mean"),sd_accuracy=("accuracy","std"),
        mean_macro_f1=("macro_f1","mean"),sd_macro_f1=("macro_f1","std"),
        mean_final_seconds=("final_fit_predict_seconds","mean"),mean_tuning_seconds=("tuning_seconds","mean"),
    ).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    paired = df.pivot(index=["repeat","fold"],columns="model",values="accuracy")
    delta = paired.q_linked-paired.classical_rbf
    ablation_delta = paired.q_linked-paired.q_unlinked_matched
    cms = {m:confusion_matrix(g.true,g.predicted,labels=[0,1,2]).tolist() for m,g in preds.groupby("model")}
    versions = {p:importlib.metadata.version(p) for p in ["numpy","scipy","scikit-learn","qiskit","pandas","matplotlib","threadpoolctl"]}
    meta = {"full_run":not quick,"duration_seconds":perf_counter()-start_all,"versions":versions,
            "sanity_checks":checks,"paired_accuracy_delta_q_minus_classical_mean":float(delta.mean()),
            "paired_accuracy_delta_q_minus_classical_sd":float(delta.std()),
            "q_wins":int((delta>1e-12).sum()),"q_ties":int((abs(delta)<=1e-12).sum()),"q_losses":int((delta < -1e-12).sum()),
            "linked_minus_unlinked_matched_mean_accuracy":float(ablation_delta.mean()),
            "retained_variance_min":float(df.retained_variance.min()),"retained_variance_max":float(df.retained_variance.max()),
            "confusion_matrices":cms,"dataset_sha256":hashlib.sha256((data_dir/"wine.csv").read_bytes()).hexdigest(),
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print(summary.to_string(index=False),flush=True)
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--quick",action="store_true",help="One outer fold only; smoke check, not the submitted study")
    parser.add_argument("--out",default=None)
    parser.add_argument("--check",action="store_true",help="Only check quantum circuit mathematics")
    args=parser.parse_args()
    if args.check:
        print(json.dumps(sanity_checks(),indent=2))
    else:
        run(out_dir=args.out,quick=args.quick)

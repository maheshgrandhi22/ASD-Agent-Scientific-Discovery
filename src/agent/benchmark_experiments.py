"""Bounded ML benchmarks: fixed datasets, held-out labels remain on host."""
import hashlib
import json
import math
from pathlib import Path
import re

from src.agent.docker_sandbox import DockerSandbox
from src.agent.publication_verifier import PublicationVerifier

SPECS = {
    "diabetes": {"name": "Diabetes progression regression", "dataset": "scikit-learn load_diabetes", "task": "regression", "hypothesis": "A linear model trained on diabetes baseline measurements reduces holdout MAE versus the training-mean predictor."},
    "breast_cancer": {"name": "Wisconsin breast cancer classification", "dataset": "scikit-learn load_breast_cancer", "task": "classification", "hypothesis": "A logistic model trained on Wisconsin diagnostic features improves holdout balanced accuracy over a training-majority classifier."},
}


def _matches(kind, text, *, dataset=False):
    text = str(text).lower()
    if kind == "diabetes":
        return "diabetes" in text and ("progression" in text or "regression" in text) and (not dataset or any(s in text for s in ("442", "diabetes dataset", "diabetes data set", "least angle regression", "load_diabetes")))
    return "breast cancer" in text and any(s in text for s in ("classif", "diagnos", "predict")) and (not dataset or "wisconsin" in text)


def _kind(question):
    matches = [kind for kind in SPECS if _matches(kind, question)]
    return matches[0] if len(matches) == 1 else None


def route_benchmark(question, hypotheses, evidence, sandbox):
    kind = _kind(question)
    if kind is None:
        return {"status": "no_supported_experiment"}
    papers = [p for p in evidence if isinstance(p, dict) and PublicationVerifier.is_verified_record(p) and _matches(kind, " ".join(str(p.get(k, "")) for k in ("title", "abstract", "document", "verified_publication_title")), dataset=True)]
    if not papers:
        return {"status": "skipped_insufficient_evidence"}
    ids = {str(p.get("paper_id") or p.get("id") or "").strip().lower() for p in papers} - {""}
    candidates = [h for h in hypotheses if isinstance(h, dict) and str(h.get("supporting_paper_id") or "").strip().lower() in ids and _matches(kind, h.get("hypothesis", ""))]
    if not candidates:
        return {"status": "skipped_no_matching_hypothesis"}
    if not isinstance(sandbox, DockerSandbox):
        return {"status": "blocked", "reason": "Docker sandbox required."}
    try:
        report = run_benchmark(kind, sandbox)
        if report.get("status") != "success":
            return {"status": "failed", "reason": "Benchmark execution did not complete.", "results": report}
        return {"status": "completed", "selected_experiment": SPECS[kind]["name"], "selection_method": "verified_evidence_rule", "literature_hypothesis": candidates[0]["hypothesis"], "supporting_paper_id": candidates[0]["supporting_paper_id"], "tested_hypothesis": SPECS[kind]["hypothesis"], "scope": "Fixed literature-informed benchmark; not validation of the full literature hypothesis", "results": report}
    except Exception as error:
        return {"status": "failed", "error": str(error)}


TRAIN_CODE = '''
import json, math, statistics
X, y, H = data["X"], data["y"], data["holdout_X"]
classification = data["classification"]
n, d = len(y), len(X[0])
means = [statistics.mean(row[j] for row in X) for j in range(d)]
scales = [statistics.pstdev(row[j] for row in X) or 1.0 for j in range(d)]
def standardize(rows):
    return [[(v-m)/s for v,m,s in zip(row,means,scales)] for row in rows]
X, H = standardize(X), standardize(H)
weights = [0.0]*d
bias = 0.0 if classification else statistics.mean(y)
def predict(row):
    z = bias + sum(w*x for w,x in zip(weights,row))
    return 1/(1+math.exp(-max(-40,min(40,z)))) if classification else z
for _ in range(250):
    g = [0.0]*d
    gb = 0.0
    for row,target in zip(X,y):
        error = predict(row)-target
        gb += error
        for j,x in enumerate(row):
            g[j] += error*x
    for j in range(d):
        weights[j] -= 0.05*g[j]/n
    bias -= 0.05*gb/n
print(json.dumps({"predictions":[predict(row) for row in H]}, allow_nan=False))
'''


def build_training_code(X, y, holdout_X, classification):
    payload = {"X": X, "y": y, "holdout_X": holdout_X, "classification": classification}
    return "data = " + repr(payload) + "\n" + TRAIN_CODE


def _metrics(kind, y, pred, baseline):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score, mean_absolute_error, mean_squared_error, accuracy_score
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(42)
    if kind == "diabetes":
        differences = np.abs(y-baseline)-np.abs(y-pred)
        boot = [float(np.mean(rng.choice(differences, size=len(y), replace=True))) for _ in range(500)]
        return {"baseline_mae": float(mean_absolute_error(y, np.full(len(y),baseline))), "candidate_mae": float(mean_absolute_error(y,pred)), "baseline_rmse": float(mean_squared_error(y,np.full(len(y),baseline))**0.5), "candidate_rmse": float(mean_squared_error(y,pred)**0.5), "paired_mae_improvement": float(np.mean(differences)), "paired_mae_improvement_ci95": np.percentile(boot,[2.5,97.5]).tolist(), "bootstrap_replicates": 500}
    labels = (pred >= 0.5).astype(int)
    base = np.full(len(y),baseline)
    by_class = [np.flatnonzero(y == c) for c in (0,1)]
    boot = []
    for _ in range(500):
        idx = np.concatenate([rng.choice(group,size=len(group),replace=True) for group in by_class])
        boot.append(float(balanced_accuracy_score(y[idx],labels[idx])-balanced_accuracy_score(y[idx],base[idx])))
    return {"baseline_accuracy": float(accuracy_score(y,base)), "candidate_accuracy": float(accuracy_score(y,labels)), "baseline_balanced_accuracy": float(balanced_accuracy_score(y,base)), "candidate_balanced_accuracy": float(balanced_accuracy_score(y,labels)), "baseline_auroc": 0.5, "candidate_auroc": float(roc_auc_score(y,pred)), "balanced_accuracy_improvement_ci95": np.percentile(boot,[2.5,97.5]).tolist(), "bootstrap_replicates": 500, "positive_label": "malignant (original sklearn label 0)"}


def run_benchmark(kind, sandbox=None):
    from sklearn.datasets import load_diabetes, load_breast_cancer
    from sklearn.model_selection import train_test_split
    import sklearn
    if kind not in SPECS:
        raise ValueError("Unsupported benchmark")
    sandbox = DockerSandbox() if sandbox is None else sandbox
    if not isinstance(sandbox, DockerSandbox):
        raise ValueError("Docker sandbox required")
    classification = kind == "breast_cancer"
    ds = load_breast_cancer() if classification else load_diabetes(scaled=False)
    X = ds.data.tolist()
    y = [int(v == 0) for v in ds.target] if classification else ds.target.tolist()
    train, holdout = train_test_split(list(range(len(y))), test_size=0.2, random_state=42, stratify=y if classification else None)
    train_y = [y[i] for i in train]
    code = build_training_code([X[i] for i in train], train_y, [X[i] for i in holdout], classification)
    result = sandbox.execute(code, timeout_seconds=45)
    if result.get("status") != "success":
        return {"status": result.get("status", "failed"), "error": result.get("error", "Sandbox execution failed")}
    pred = json.loads(result["output"])["predictions"]
    if not isinstance(pred,list) or len(pred) != len(holdout) or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or (classification and not 0<=v<=1) for v in pred):
        raise ValueError("Invalid holdout prediction output")
    baseline = int(sum(train_y)*2 >= len(train_y)) if classification else sum(train_y)/len(train_y)
    metrics = _metrics(kind, [y[i] for i in holdout], pred, baseline)
    return {"status": "success", "dataset": SPECS[kind]["dataset"], "hypothesis": SPECS[kind]["hypothesis"], "model": "Logistic regression" if classification else "Linear regression", "training_samples": len(train), "holdout_samples": len(holdout), "features": len(X[0]), "epochs": 250, "training_performed": True, "holdout_evaluation_performed": True, "holdout_labels_sent_to_sandbox": False, "split_seed": 42, "sklearn_version": sklearn.__version__, "dataset_sha256": hashlib.sha256(json.dumps([X,y],separators=(",", ":")).encode()).hexdigest(), "split_sha256": hashlib.sha256(json.dumps([train,holdout]).encode()).hexdigest(), **metrics, "limitations": ["Single fixed public benchmark and prespecified model; no clinical claims.", "Bootstrap intervals describe this holdout only, not external validation.", "Literature relevance is rule-based; benchmark does not prove the broader candidate hypothesis."]}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Execute a fixed benchmark inside Docker; standalone, not a literature discovery.")
    parser.add_argument("kind",choices=list(SPECS))
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    report = run_benchmark(args.kind)
    report["execution_mode"] = "standalone_benchmark"
    result = json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(result+"\n",encoding="utf-8")
    print(result)
    return 0 if report["status"] == "success" else 1

if __name__ == "__main__":
    raise SystemExit(main())


import base64
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score

from src.agent.docker_sandbox import DockerSandbox


def run_toxicity_experiment(sandbox=None, output_path="data/toxicity_experiment_results.json"):

    dataset_path = Path("data/tox21.csv.gz")

    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=["smiles", "SR-p53"])

    molecules = {}
    invalid_count = 0

    print("Preparing molecular structures...", flush=True)

    for row in df.to_dict("records"):

        mol = Chem.MolFromSmiles(str(row["smiles"]))

        if mol is None:
            invalid_count += 1
            continue

        canonical = Chem.MolToSmiles(
            mol, isomericSmiles=False
        )

        molecules.setdefault(canonical, set()).add(
            int(row["SR-p53"])
        )

    X, y, groups = [], [], []

    conflicts = 0

    feature_names = [
        "MolecularWeight",
        "LogP",
        "TPSA",
        "HydrogenBondDonors",
        "HydrogenBondAcceptors",
        "RotatableBonds",
        "RingCount",
        "FractionCSP3"
    ]

    for smiles, labels in sorted(molecules.items()):

        if len(labels) != 1:
            conflicts += 1
            continue

        mol = Chem.MolFromSmiles(smiles)

        features = [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Lipinski.NumRotatableBonds(mol),
            Lipinski.RingCount(mol),
            Descriptors.FractionCSP3(mol)
        ]

        if not all(math.isfinite(v) for v in features):
            continue

        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol
        )

        X.append([round(float(v), 4) for v in features])
        y.append(next(iter(labels)))
        groups.append(scaffold or "__acyclic__")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)

    print("Unique valid molecules:", len(y))
    print("Conflicting labels excluded:", conflicts)
    print("Invalid molecular records:", invalid_count)

    splitter = GroupShuffleSplit(
        n_splits=20,
        test_size=0.20,
        random_state=42
    )

    for train, test in splitter.split(X, groups=groups):

        if 0.10 <= len(test) / len(y) <= 0.35:
            break

    else:
        raise RuntimeError("No suitable scaffold split.")

    assert not set(groups[train]) & set(groups[test])

    assert len(np.unique(y[train])) == 2
    assert len(np.unique(y[test])) == 2

    print("Training molecules:", len(train))
    print("Holdout molecules:", len(test))
    print("Scaffold overlap: 0")
    print("Training positives:", int(y[train].sum()))
    print("Holdout positives:", int(y[test].sum()))

    payload = {
        "X_train": X[train].tolist(),
        "y_train": y[train].tolist(),
        "X_test": X[test].tolist()
    }

    encoded = base64.b64encode(
        zlib.compress(
            json.dumps(payload).encode("utf-8")
        )
    ).decode("ascii")

    code = "encoded = " + repr(encoded) + "\n" + """
import base64, json, zlib, math, struct

data = json.loads(
    zlib.decompress(base64.b64decode(encoded))
)

X = data["X_train"]
y = data["y_train"]
test = data["X_test"]

n = len(X)
d = len(X[0])

means = [
    sum(row[j] for row in X) / n
    for j in range(d)
]

scales = [
    math.sqrt(
        sum((row[j]-means[j])**2 for row in X) / n
    ) or 1.0
    for j in range(d)
]

def transform(row):
    return [
        max(-10.0, min(10.0, (row[j]-means[j])/scales[j]))
        for j in range(d)
    ]

X = [transform(row) for row in X]
test = [transform(row) for row in test]

prior = sum(y) / n

weights = [0.0] * d
bias = math.log(prior / (1-prior))

def sigmoid(x):
    x = max(-40.0, min(40.0, x))
    return 1.0 / (1.0 + math.exp(-x))

for epoch in range(150):

    gradients = [0.0] * d
    bias_gradient = 0.0

    for row, target in zip(X, y):

        prediction = sigmoid(
            bias + sum(w*v for w,v in zip(weights,row))
        )

        error = prediction - target
        bias_gradient += error

        for j in range(d):
            gradients[j] += error * row[j]

    for j in range(d):
        weights[j] -= 0.1 * (
            gradients[j]/n + 0.001*weights[j]
        )

    bias -= 0.1 * bias_gradient/n

predictions = [
    sigmoid(
        bias + sum(w*v for w,v in zip(weights,row))
    )
    for row in test
]

packed = struct.pack(
    "<" + "f"*len(predictions),
    *predictions
)

print(json.dumps({
    "training_performed": True,
    "training_samples": n,
    "holdout_samples": len(predictions),
    "epochs": 150,
    "baseline_probability": prior,
    "weights": weights,
    "bias": bias,
    "feature_means": means,
    "feature_scales": scales,
    "predictions": base64.b64encode(
        packed
    ).decode("ascii")
}))
"""

    print("\nTraining inside Docker...", flush=True)

    result = (sandbox if sandbox is not None else DockerSandbox()).execute(
        code, timeout_seconds=60
    )

    print("Docker status:", result["status"])

    if result["status"] != "success":
        raise RuntimeError(str(result))

    trained = json.loads(result["output"])

    packed = base64.b64decode(
        trained.pop("predictions")
    )

    predictions = np.asarray(
        struct.unpack(
            "<" + "f"*len(test), packed
        )
    )

    observed = y[test]

    baseline = np.full(
        len(test), trained["baseline_probability"]
    )

    baseline_auc = roc_auc_score(observed, baseline)
    model_auc = roc_auc_score(observed, predictions)

    baseline_ap = average_precision_score(
        observed, baseline
    )

    model_ap = average_precision_score(
        observed, predictions
    )

    # Bootstrap whole holdout scaffolds, not individual rows.
    rng = np.random.default_rng(42)

    test_groups = groups[test]

    clusters = [
        np.flatnonzero(test_groups == group)
        for group in np.unique(test_groups)
    ]

    bootstrap_auc = []

    for _ in range(300):

        sampled = rng.integers(
            0, len(clusters), size=len(clusters)
        )

        indices = np.concatenate(
            [clusters[i] for i in sampled]
        )

        if len(np.unique(observed[indices])) < 2:
            continue

        bootstrap_auc.append(
            roc_auc_score(
                observed[indices],
                predictions[indices]
            )
        )

    ci = (
        np.percentile(
            bootstrap_auc, [2.5, 97.5]
        ).tolist()
        if len(bootstrap_auc) >= 100
        else None
    )

    report = {
        "status": "completed",
        "dataset": "Tox21",
        "dataset_sha256": hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest(),
        "endpoint": "SR-p53 assay activity",
        "supporting_publication":
            "https://doi.org/10.1039/D3RA07322J",
        "hypothesis": (
            "Molecular descriptors improve SR-p53 "
            "activity prediction over a constant "
            "probability baseline."
        ),
        "model": "Logistic regression",
        "split": "Scaffold group holdout",
        "scaffold_overlap": 0,
        "holdout_labels_sent_to_docker": False,
        "feature_names": feature_names,
        "rdkit_version": rdBase.rdkitVersion,
        "training_samples": len(train),
        "holdout_samples": len(test),
        "baseline_auroc": float(baseline_auc),
        "model_auroc": float(model_auc),
        "baseline_average_precision": float(baseline_ap),
        "model_average_precision": float(model_ap),
        "auroc_95_percent_bootstrap_ci": ci,
        "bootstrap_valid_replicates": len(bootstrap_auc),
        "training_details": trained,
        "limitations": [
            "Single assay endpoint and scaffold split.",
            "Exploratory literature-informed experiment.",
            "Not a replication of MolToxPred.",
            "Assay activity does not establish human toxicity.",
            "Not intended for clinical or regulatory use."
        ]
    }

    output = Path(output_path)

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n=== FINAL TOXICITY EXPERIMENT RESULTS ===")
    print("Training samples:", len(train))
    print("Holdout samples:", len(test))
    print("Scaffold overlap: 0")
    print("Baseline AUROC:", round(baseline_auc, 4))
    print("Model AUROC:", round(model_auc, 4))
    print("Baseline AP:", round(baseline_ap, 4))
    print("Model AP:", round(model_ap, 4))
    print("AUROC 95% confidence interval:", ci)
    print("Report saved:", output)

    print("MOLECULAR TOXICITY EXPERIMENT COMPLETED")

    return report


if __name__ == "__main__":
    run_toxicity_experiment()

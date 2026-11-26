
import json

from sklearn.datasets import load_diabetes
from src.agent.docker_sandbox import DockerSandbox
from src.agent.statistical_critic import StatisticalCritic


def run_ml_training(sandbox=None):

    dataset = load_diabetes(scaled=False)

    payload = {
        "X": dataset.data.tolist(),
        "y": dataset.target.tolist()
    }

    code = "data = " + repr(payload) + "\n" + """
import json
import math
import random
import statistics

X, y = data["X"], data["y"]

indices = list(range(len(y)))
random.Random(42).shuffle(indices)

split = int(len(indices) * 0.8)
train = indices[:split]
holdout = indices[split:]

n = len(X[0])

means = [
    statistics.mean(X[i][j] for i in train)
    for j in range(n)
]

scales = [
    statistics.pstdev(X[i][j] for i in train) or 1.0
    for j in range(n)
]

X = [
    [(row[j] - means[j]) / scales[j] for j in range(n)]
    for row in X
]

weights = [0.0] * n
baseline = statistics.mean(y[i] for i in train)
bias = baseline

epochs = 350
learning_rate = 0.03

for epoch in range(epochs):

    gradient = [0.0] * n
    bias_gradient = 0.0

    for i in train:

        prediction = bias + sum(
            w * x for w, x in zip(weights, X[i])
        )

        error = prediction - y[i]
        bias_gradient += error

        for j in range(n):
            gradient[j] += error * X[i][j]

    for j in range(n):
        weights[j] -= learning_rate * gradient[j] / len(train)

    bias -= learning_rate * bias_gradient / len(train)

predictions = [
    bias + sum(w * x for w, x in zip(weights, X[i]))
    for i in holdout
]

rows = [
    {
        "observed": y[i],
        "baseline_prediction": baseline,
        "candidate_prediction": p,
        "data_split": "holdout"
    }
    for i, p in zip(holdout, predictions)
]

b = [y[i] - baseline for i in holdout]
c = [y[i] - p for i, p in zip(holdout, predictions)]

def mae(errors):
    return statistics.mean(abs(e) for e in errors)

def rmse(errors):
    return math.sqrt(statistics.mean(e * e for e in errors))

print(json.dumps({
    "dataset": "Diabetes regression dataset",
    "model": "Gradient descent linear regression",
    "training_samples": len(train),
    "holdout_samples": len(holdout),
    "features": n,
    "epochs": epochs,
    "baseline_mae": mae(b),
    "candidate_mae": mae(c),
    "baseline_rmse": rmse(b),
    "candidate_rmse": rmse(c),
    "mae_improvement_percent": 100 * (mae(b)-mae(c))/mae(b),
    "trained_weights": weights,
    "trained_bias": bias,
    "training_performed": True,
    "holdout_evaluation_performed": True,
    "holdout_predictions": rows
}))
"""

    sandbox = sandbox if sandbox is not None else DockerSandbox()

    result = sandbox.execute(code, timeout_seconds=45)

    if result.get("status") != "success":
        return result

    report = json.loads(result["output"])

    report["statistical_critic"] = StatisticalCritic().evaluate(
        report["holdout_predictions"]
    )

    report["status"] = "success"

    report["limitations"] = [
        "Fixed demonstration dataset and model.",
        "Single reproducible random train-test split.",
        "Not validation of an unrelated literature hypothesis.",
        "Not intended for clinical use."
    ]

    return report

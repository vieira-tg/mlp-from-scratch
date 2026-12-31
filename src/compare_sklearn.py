"""Comparação do MLP do zero com o MLPClassifier do scikit-learn.

O script roda cinco seeds (0 a 4) no mesmo dataset e na mesma divisão. Ele
grava os resultados do MLP do zero e do scikit-learn em results/metrics.json.
O script compare_pytorch.py acrescenta a terceira implementação ao mesmo
arquivo.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from data import load_data
from mlp_scratch import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_EPOCHS,
    DEFAULT_EPSILON,
    DEFAULT_HIDDEN_SIZES,
    DEFAULT_LEARNING_RATE,
    MLP,
    evaluate_binary_classifier,
)

from sklearn.neural_network import MLPClassifier


SEEDS = [0, 1, 2, 3, 4]
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"

SCALAR_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "log_loss",
    "brier",
    "mcc",
    "cohen_kappa",
]


def run_scratch_seed(seed: int, data: dict) -> dict:
    """Treina o MLP do zero para uma seed e devolve métricas e curvas."""
    layer_sizes = [data["n_features"], *DEFAULT_HIDDEN_SIZES, 1]
    model = MLP(
        layer_sizes,
        seed=seed,
        learning_rate=DEFAULT_LEARNING_RATE,
        beta1=DEFAULT_BETA1,
        beta2=DEFAULT_BETA2,
        epsilon=DEFAULT_EPSILON,
    )

    history = model.train(
        data["X_train"],
        data["y_train"],
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        X_val=data["X_val"],
        y_val=data["y_val"],
    )

    probabilities = model.predict_proba(data["X_test"])
    metrics = evaluate_binary_classifier(data["y_test"], probabilities)

    return {
        "seed": seed,
        "n_iter": DEFAULT_EPOCHS,
        "metrics": metrics,
        "train_loss_curve": history["train_loss"],
        "val_loss_curve": history["val_loss"],
    }


def run_sklearn_seed(seed: int, data: dict) -> dict:
    """Treina o MLPClassifier com os mesmos hiperparâmetros principais."""
    model = MLPClassifier(
        hidden_layer_sizes=DEFAULT_HIDDEN_SIZES,
        activation="relu",
        solver="adam",
        alpha=0.0,
        batch_size=DEFAULT_BATCH_SIZE,
        learning_rate="constant",
        learning_rate_init=DEFAULT_LEARNING_RATE,
        max_iter=DEFAULT_EPOCHS,
        shuffle=True,
        random_state=seed,
        tol=0.0,
        early_stopping=False,
        n_iter_no_change=DEFAULT_EPOCHS,
        beta_1=DEFAULT_BETA1,
        beta_2=DEFAULT_BETA2,
        epsilon=DEFAULT_EPSILON,
    )

    model.fit(data["X_train"], data["y_train"])

    # A coluna 1 é a probabilidade da classe positiva.
    probabilities = model.predict_proba(data["X_test"])[:, 1].tolist()
    metrics = evaluate_binary_classifier(data["y_test"], probabilities)

    # A perda registrada pelo scikit-learn é a perda de treino por época.
    train_loss_curve = [float(value) for value in model.loss_curve_]

    return {
        "seed": seed,
        "n_iter": int(model.n_iter_),
        "metrics": metrics,
        "train_loss_curve": train_loss_curve,
        "val_loss_curve": [],
    }


def summarize_runs(runs: list[dict]) -> dict:
    """Calcula média e desvio padrão amostral das métricas escalares."""
    summary: dict[str, dict] = {}

    for metric_name in SCALAR_METRICS:
        values = [run["metrics"][metric_name] for run in runs]
        summary[metric_name] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values),
        }

    # A matriz de confusão é somada entre as seeds, não calculada como média.
    total_matrix = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for run in runs:
        for key in total_matrix:
            total_matrix[key] += run["metrics"]["confusion_matrix"][key]
    summary["confusion_matrix_sum"] = total_matrix

    return summary


def summarize_curve(curves: list[list[float]]) -> dict:
    """Resume curvas de perda em média e desvio padrão por época."""
    if not curves:
        return {"mean": [], "std": []}

    length = len(curves[0])
    for curve in curves:
        if len(curve) != length:
            raise ValueError("As curvas precisam ter o mesmo número de épocas.")

    mean_curve: list[float] = []
    std_curve: list[float] = []
    for epoch in range(length):
        values = [curve[epoch] for curve in curves]
        mean_curve.append(statistics.mean(values))
        std_curve.append(statistics.stdev(values))

    return {"mean": mean_curve, "std": std_curve}


def build_block(runs: list[dict]) -> dict:
    """Monta o bloco de resultados de uma implementação."""
    train_curves = [run["train_loss_curve"] for run in runs]
    val_curves = [
        run["val_loss_curve"] for run in runs if run["val_loss_curve"]
    ]

    block = {
        "runs": runs,
        "summary": summarize_runs(runs),
        "train_loss_curve_summary": summarize_curve(train_curves),
    }

    if val_curves:
        block["val_loss_curve_summary"] = summarize_curve(val_curves)

    return block


def load_existing_metrics() -> dict:
    """Carrega o metrics.json existente, se houver."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def save_metrics(metrics: dict) -> None:
    """Grava o metrics.json com UTF-8 e indentação legível."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)


def build_common_metadata(data: dict) -> dict:
    """Reúne configuração e informação do dataset usada por todas as seeds."""
    return {
        "dataset": {
            "name": "two_moons_synthetic",
            "data_seed": 42,
            "n_train": len(data["X_train"]),
            "n_val": len(data["X_val"]),
            "n_test": len(data["X_test"]),
            "n_features": data["n_features"],
            "normalization": "z-score ajustado apenas no treino",
        },
        "config": {
            "hidden_sizes": list(DEFAULT_HIDDEN_SIZES),
            "activation": "relu",
            "output_activation": "sigmoid",
            "loss": "binary_cross_entropy",
            "optimizer": "adam",
            "learning_rate": DEFAULT_LEARNING_RATE,
            "beta1": DEFAULT_BETA1,
            "beta2": DEFAULT_BETA2,
            "epsilon": DEFAULT_EPSILON,
            "epochs": DEFAULT_EPOCHS,
            "batch_size": DEFAULT_BATCH_SIZE,
            "seeds": SEEDS,
            "std_definition": "desvio padrão amostral (ddof=1)",
        },
    }


def main() -> None:
    """Executa o MLP do zero e o scikit-learn nas cinco seeds."""
    data = load_data()

    scratch_runs: list[dict] = []
    sklearn_runs: list[dict] = []

    for seed in SEEDS:
        scratch_run = run_scratch_seed(seed, data)
        sklearn_run = run_sklearn_seed(seed, data)
        scratch_runs.append(scratch_run)
        sklearn_runs.append(sklearn_run)

        print(
            f"seed={seed} | scratch acc={scratch_run['metrics']['accuracy']:.6f} | "
            f"sklearn acc={sklearn_run['metrics']['accuracy']:.6f}"
        )

    metrics = load_existing_metrics()
    metrics.update(build_common_metadata(data))
    metrics["scratch"] = build_block(scratch_runs)
    metrics["sklearn"] = build_block(sklearn_runs)
    save_metrics(metrics)

    scratch_summary = metrics["scratch"]["summary"]
    sklearn_summary = metrics["sklearn"]["summary"]

    print(
        "scratch accuracy: "
        f"{scratch_summary['accuracy']['mean']:.6f} "
        f"± {scratch_summary['accuracy']['std']:.6f}"
    )
    print(
        "sklearn accuracy: "
        f"{sklearn_summary['accuracy']['mean']:.6f} "
        f"± {sklearn_summary['accuracy']['std']:.6f}"
    )
    print(f"Resultados salvos em {METRICS_PATH.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()

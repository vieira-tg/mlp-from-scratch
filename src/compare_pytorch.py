"""Comparação do MLP do zero com uma rede equivalente em PyTorch.

O script roda cinco seeds (0 a 4), usa a mesma divisão e os mesmos
hiperparâmetros principais e acrescenta o bloco "pytorch" ao
results/metrics.json. Execute compare_sklearn.py antes para que o arquivo
contenha também o MLP do zero e o scikit-learn.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from compare_sklearn import (
    SEEDS,
    build_block,
    build_common_metadata,
    load_existing_metrics,
    save_metrics,
)
from data import load_data
from mlp_scratch import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_EPOCHS,
    DEFAULT_EPSILON,
    DEFAULT_HIDDEN_SIZES,
    DEFAULT_LEARNING_RATE,
    evaluate_binary_classifier,
)


def run_pytorch_seed(seed: int, data: dict) -> dict:
    """Treina a rede PyTorch para uma seed e devolve métricas e curvas."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.float32).view(-1, 1)
    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.float32).view(-1, 1)
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(data["n_features"], DEFAULT_HIDDEN_SIZES[0]),
        nn.ReLU(),
        nn.Linear(DEFAULT_HIDDEN_SIZES[0], DEFAULT_HIDDEN_SIZES[1]),
        nn.ReLU(),
        nn.Linear(DEFAULT_HIDDEN_SIZES[1], 1),
        nn.Sigmoid(),
    )

    # Inicialização Xavier explícita para ficar mais próxima da implementação
    # do zero e da inicialização usada pelo scikit-learn.
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=DEFAULT_LEARNING_RATE,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        eps=DEFAULT_EPSILON,
    )

    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(
        dataset,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    train_loss_curve: list[float] = []
    val_loss_curve: list[float] = []

    for _ in range(DEFAULT_EPOCHS):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

        # A perda da época é calculada no conjunto completo, depois das
        # atualizações, para ficar comparável ao MLP do zero.
        model.eval()
        with torch.no_grad():
            train_loss = criterion(model(X_train), y_train).item()
            val_loss = criterion(model(X_val), y_val).item()

        train_loss_curve.append(train_loss)
        val_loss_curve.append(val_loss)

    model.eval()
    with torch.no_grad():
        probabilities = model(X_test).view(-1).tolist()

    metrics = evaluate_binary_classifier(data["y_test"], probabilities)

    return {
        "seed": seed,
        "n_iter": DEFAULT_EPOCHS,
        "metrics": metrics,
        "train_loss_curve": train_loss_curve,
        "val_loss_curve": val_loss_curve,
    }


def _format_mean_std(summary: dict, metric_name: str) -> str:
    """Formata uma métrica como média ± desvio padrão."""
    values = summary[metric_name]
    return f"{values['mean']:.4f} ± {values['std']:.4f}"


def generate_metrics_table(metrics: dict, output_path: Path) -> None:
    """Gera a tabela Markdown a partir do metrics.json já calculado."""
    model_labels = [
        ("MLP do zero", "scratch"),
        ("scikit-learn", "sklearn"),
        ("PyTorch", "pytorch"),
    ]
    metric_columns = [
        ("accuracy", "Acurácia"),
        ("balanced_accuracy", "Acurácia balanceada"),
        ("precision", "Precisão"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("roc_auc", "ROC AUC"),
        ("log_loss", "Log loss"),
        ("brier", "Brier"),
        ("mcc", "MCC"),
        ("cohen_kappa", "Kappa"),
    ]

    lines = [
        "# Resultados reais",
        "",
        "Média ± desvio padrão amostral (ddof=1) das 5 seeds (0 a 4), "
        "calculados no conjunto de teste.",
        "",
        "| Implementação | " + " | ".join(label for _, label in metric_columns) + " |",
        "|---|" + "|".join("---:" for _ in metric_columns) + "|",
    ]

    for model_label, model_key in model_labels:
        summary = metrics[model_key]["summary"]
        values = [
            _format_mean_std(summary, metric_name)
            for metric_name, _ in metric_columns
        ]
        lines.append(f"| {model_label} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Matrizes de confusão somadas",
            "",
            "| Implementação | TN | FP | FN | TP |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for model_label, model_key in model_labels:
        matrix = metrics[model_key]["summary"]["confusion_matrix_sum"]
        lines.append(
            f"| {model_label} | {matrix['tn']} | {matrix['fp']} | "
            f"{matrix['fn']} | {matrix['tp']} |"
        )

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def generate_loss_plot(metrics: dict, output_path: Path) -> None:
    """Gera um único gráfico com a loss média de treino das três implementações."""
    model_labels = [
        ("MLP do zero", "scratch", "#1f77b4"),
        ("scikit-learn", "sklearn", "#ff7f0e"),
        ("PyTorch", "pytorch", "#2ca02c"),
    ]

    figure, axis = plt.subplots(figsize=(8.0, 5.0))

    for model_label, model_key, color in model_labels:
        curve = metrics[model_key]["train_loss_curve_summary"]
        means = curve["mean"]
        stds = curve["std"]
        epochs = list(range(1, len(means) + 1))
        lower = [max(0.0, means[index] - stds[index]) for index in range(len(means))]
        upper = [means[index] + stds[index] for index in range(len(means))]

        axis.plot(epochs, means, label=model_label, color=color)
        axis.fill_between(epochs, lower, upper, color=color, alpha=0.18)

    axis.set_xlabel("Época")
    axis.set_ylabel("Loss de treino (entropia cruzada binária)")
    axis.set_title("Loss por época — média e desvio padrão das 5 seeds")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def generate_outputs(metrics: dict) -> None:
    """Gera a tabela Markdown e o gráfico único da Fase 5."""
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    generate_metrics_table(metrics, results_dir / "metrics.md")
    generate_loss_plot(metrics, results_dir / "loss_curves.png")
    print("Tabela salva em results/metrics.md")
    print("Gráfico salvo em results/loss_curves.png")


def main() -> None:
    """Executa a rede PyTorch nas cinco seeds e grava o bloco no JSON."""
    data = load_data()
    pytorch_runs: list[dict] = []

    for seed in SEEDS:
        run = run_pytorch_seed(seed, data)
        pytorch_runs.append(run)
        print(
            f"seed={seed} | pytorch acc={run['metrics']['accuracy']:.6f} | "
            f"loss={run['train_loss_curve'][-1]:.6f}"
        )

    metrics = load_existing_metrics()
    has_all_models = "scratch" in metrics and "sklearn" in metrics
    if not has_all_models:
        print(
            "AVISO: metrics.json sem os blocos scratch/sklearn. "
            "Rode compare_sklearn.py primeiro para o arquivo completo."
        )

    metrics.update(build_common_metadata(data))
    metrics["pytorch"] = build_block(pytorch_runs)
    save_metrics(metrics)

    if has_all_models:
        generate_outputs(metrics)
    else:
        print("Tabela e gráfico não gerados: faltam os blocos scratch/sklearn.")

    summary = metrics["pytorch"]["summary"]
    print(
        "pytorch accuracy: "
        f"{summary['accuracy']['mean']:.6f} "
        f"± {summary['accuracy']['std']:.6f}"
    )
    print("Resultados salvos em results/metrics.json")


if __name__ == "__main__":
    main()

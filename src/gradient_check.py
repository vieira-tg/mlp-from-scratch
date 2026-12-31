"""Verificação numérica dos gradientes da MLP implementada do zero.

O script compara os gradientes calculados pelo ``backward`` com diferenças
finitas centrais, parâmetro a parâmetro, usando apenas Python puro.
"""

from __future__ import annotations

import sys

from data import load_data
from mlp_scratch import MLP


# Passo usado na diferença finita central.
EPSILON = 1e-5


def _mean_loss(model: MLP, X: list[list[float]], y: list[int]) -> float:
    """Calcula a média da entropia cruzada binária dos exemplos fornecidos."""
    total = 0.0
    for index in range(len(X)):
        probability, _ = model.forward(X[index])
        total += model.binary_cross_entropy(y[index], probability)
    return total / len(X)


def _mean_gradients(
    model: MLP, X: list[list[float]], y: list[int]
) -> tuple[list[list[list[float]]], list[list[float]]]:
    """Acumula os gradientes de cada exemplo e devolve a média deles."""
    total_weights: list[list[list[float]]] = [
        [[0.0 for _ in row] for row in layer] for layer in model.weights
    ]
    total_biases: list[list[float]] = [
        [0.0 for _ in layer] for layer in model.biases
    ]

    for index in range(len(X)):
        probability, cache = model.forward(X[index])
        _ = probability
        gradients_weights, gradients_biases = model.backward(X[index], y[index], cache)

        for layer_index in range(len(model.weights)):
            for neuron in range(len(model.weights[layer_index])):
                for previous in range(len(model.weights[layer_index][neuron])):
                    total_weights[layer_index][neuron][previous] += (
                        gradients_weights[layer_index][neuron][previous]
                    )
                total_biases[layer_index][neuron] += (
                    gradients_biases[layer_index][neuron]
                )

    for layer_index in range(len(model.weights)):
        for neuron in range(len(model.weights[layer_index])):
            for previous in range(len(model.weights[layer_index][neuron])):
                total_weights[layer_index][neuron][previous] /= len(X)
            total_biases[layer_index][neuron] /= len(X)

    return total_weights, total_biases


def _relative_error(analytic: float, numerical: float) -> float:
    """Calcula o erro relativo entre o gradiente analítico e o numérico."""
    return abs(analytic - numerical) / (abs(analytic) + abs(numerical) + 1e-12)


def check_gradients(
    seed: int = 123,
    n_examples: int = 3,
    hidden_sizes: tuple[int, ...] = (3,),
) -> dict:
    """Compara cada gradiente analítico com sua diferença finita central.

    Entrada:
        seed: seed usada para inicializar a rede.
        n_examples: quantidade de exemplos de treino usados na verificação.
        hidden_sizes: tamanhos das camadas ocultas.

    Saída:
        dicionário com o maior erro relativo, o parâmetro que o produziu e as
        contagens de pesos e biases verificados.
    """
    data = load_data()
    X = data["X_train"][:n_examples]
    y = data["y_train"][:n_examples]

    layer_sizes = [2, *hidden_sizes, 1]
    model = MLP(layer_sizes, seed=seed)

    analytic_weights, analytic_biases = _mean_gradients(model, X, y)

    max_relative_error = 0.0
    max_parameter = ""
    weights_checked = 0
    biases_checked = 0

    # Verifica cada peso alterando apenas um parâmetro por vez.
    for layer_index in range(len(model.weights)):
        for neuron in range(len(model.weights[layer_index])):
            for previous in range(len(model.weights[layer_index][neuron])):
                original = model.weights[layer_index][neuron][previous]

                model.weights[layer_index][neuron][previous] = original + EPSILON
                loss_plus = _mean_loss(model, X, y)

                model.weights[layer_index][neuron][previous] = original - EPSILON
                loss_minus = _mean_loss(model, X, y)

                # Restaura exatamente o valor original antes de continuar.
                model.weights[layer_index][neuron][previous] = original

                numerical = (loss_plus - loss_minus) / (2.0 * EPSILON)
                analytic = analytic_weights[layer_index][neuron][previous]
                error = _relative_error(analytic, numerical)
                weights_checked += 1

                if error > max_relative_error:
                    max_relative_error = error
                    max_parameter = (
                        f"weights[{layer_index}][{neuron}][{previous}]"
                    )

    # Verifica cada bias da mesma forma.
    for layer_index in range(len(model.biases)):
        for neuron in range(len(model.biases[layer_index])):
            original = model.biases[layer_index][neuron]

            model.biases[layer_index][neuron] = original + EPSILON
            loss_plus = _mean_loss(model, X, y)

            model.biases[layer_index][neuron] = original - EPSILON
            loss_minus = _mean_loss(model, X, y)

            # Restaura exatamente o valor original antes de continuar.
            model.biases[layer_index][neuron] = original

            numerical = (loss_plus - loss_minus) / (2.0 * EPSILON)
            analytic = analytic_biases[layer_index][neuron]
            error = _relative_error(analytic, numerical)
            biases_checked += 1

            if error > max_relative_error:
                max_relative_error = error
                max_parameter = f"biases[{layer_index}][{neuron}]"

    return {
        "max_relative_error": max_relative_error,
        "max_parameter": max_parameter,
        "weights_checked": weights_checked,
        "biases_checked": biases_checked,
        "epsilon": EPSILON,
        "n_examples": n_examples,
    }


def main() -> None:
    """Executa a verificação e reporta o resultado no console."""
    result = check_gradients()

    print(f"Maior erro relativo: {result['max_relative_error']:.12e}")
    print(f"Pesos verificados: {result['weights_checked']}")
    print(f"Biases verificados: {result['biases_checked']}")
    print(f"Parâmetro com maior erro: {result['max_parameter']}")

    if result["max_relative_error"] < 1e-5:
        print("APROVADO")
        sys.exit(0)

    print("FALHOU")
    sys.exit(1)


if __name__ == "__main__":
    main()

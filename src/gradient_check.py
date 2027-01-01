"""Verificação numérica dos gradientes da MLP implementada do zero.

O script compara os gradientes calculados pelo ``backward`` com diferenças
finitas centrais, parâmetro a parâmetro, usando apenas Python puro.
"""

import sys

from data import load_data
from mlp_scratch import MLP


# Passo usado na diferença finita central.
EPSILON = 1e-5


def _mean_gradients(model, X, y):
    """Acumula os gradientes de cada exemplo e devolve a média deles."""
    total_pesos = model._criar_zeros_pesos()
    total_vieses = model._criar_zeros_vieses()

    for indice in range(len(X)):
        probabilidade, cache = model.forward(X[indice])
        _ = probabilidade
        gradientes_pesos, gradientes_vieses = model.backward(
            X[indice], y[indice], cache
        )

        for camada in range(len(model.weights)):
            for neuronio in range(len(model.weights[camada])):
                for anterior in range(len(model.weights[camada][neuronio])):
                    total_pesos[camada][neuronio][anterior] += (
                        gradientes_pesos[camada][neuronio][anterior]
                    )
                total_vieses[camada][neuronio] += (
                    gradientes_vieses[camada][neuronio]
                )

    for camada in range(len(model.weights)):
        for neuronio in range(len(model.weights[camada])):
            for anterior in range(len(model.weights[camada][neuronio])):
                total_pesos[camada][neuronio][anterior] /= len(X)
            total_vieses[camada][neuronio] /= len(X)

    return total_pesos, total_vieses


def _relative_error(analytic, numerical):
    """Calcula o erro relativo entre o gradiente analítico e o numérico."""
    return abs(analytic - numerical) / (abs(analytic) + abs(numerical) + 1e-12)


def check_gradients(seed=123, n_examples=3, hidden_sizes=(3,)):
    """Compara cada gradiente analítico com sua diferença finita central."""
    data = load_data()
    X = data["X_train"][:n_examples]
    y = data["y_train"][:n_examples]

    layer_sizes = [2, *hidden_sizes, 1]
    model = MLP(layer_sizes, seed=seed)

    pesos_analiticos, vieses_analiticos = _mean_gradients(model, X, y)

    maior_erro_relativo = 0.0
    maior_parametro = ""
    pesos_verificados = 0
    vieses_verificados = 0

    # Verifica cada peso alterando apenas um parâmetro por vez.
    for camada in range(len(model.weights)):
        for neuronio in range(len(model.weights[camada])):
            for anterior in range(len(model.weights[camada][neuronio])):
                original = model.weights[camada][neuronio][anterior]

                model.weights[camada][neuronio][anterior] = original + EPSILON
                perda_mais = model.dataset_loss(X, y)

                model.weights[camada][neuronio][anterior] = original - EPSILON
                perda_menos = model.dataset_loss(X, y)

                # Restaura exatamente o valor original antes de continuar.
                model.weights[camada][neuronio][anterior] = original

                numerico = (perda_mais - perda_menos) / (2.0 * EPSILON)
                analitico = pesos_analiticos[camada][neuronio][anterior]
                erro = _relative_error(analitico, numerico)
                pesos_verificados += 1

                if erro > maior_erro_relativo:
                    maior_erro_relativo = erro
                    maior_parametro = (
                        f"weights[{camada}][{neuronio}][{anterior}]"
                    )

    # Verifica cada bias da mesma forma.
    for camada in range(len(model.biases)):
        for neuronio in range(len(model.biases[camada])):
            original = model.biases[camada][neuronio]

            model.biases[camada][neuronio] = original + EPSILON
            perda_mais = model.dataset_loss(X, y)

            model.biases[camada][neuronio] = original - EPSILON
            perda_menos = model.dataset_loss(X, y)

            # Restaura exatamente o valor original antes de continuar.
            model.biases[camada][neuronio] = original

            numerico = (perda_mais - perda_menos) / (2.0 * EPSILON)
            analitico = vieses_analiticos[camada][neuronio]
            erro = _relative_error(analitico, numerico)
            vieses_verificados += 1

            if erro > maior_erro_relativo:
                maior_erro_relativo = erro
                maior_parametro = f"biases[{camada}][{neuronio}]"

    return {
        "max_relative_error": maior_erro_relativo,
        "max_parameter": maior_parametro,
        "weights_checked": pesos_verificados,
        "biases_checked": vieses_verificados,
        "epsilon": EPSILON,
        "n_examples": n_examples,
    }


def main():
    """Executa a verificação e reporta o resultado no console."""
    resultado = check_gradients()

    print(f"Maior erro relativo: {resultado['max_relative_error']:.12e}")
    print(f"Pesos verificados: {resultado['weights_checked']}")
    print(f"Biases verificados: {resultado['biases_checked']}")
    print(f"Parâmetro com maior erro: {resultado['max_parameter']}")

    if resultado["max_relative_error"] < 1e-5:
        print("APROVADO")
        sys.exit(0)

    print("FALHOU")
    sys.exit(1)


if __name__ == "__main__":
    main()

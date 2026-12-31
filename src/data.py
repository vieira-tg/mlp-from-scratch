"""Dados sintéticos e divisão treino/validação/teste.

O projeto não encontrou o dataset original citado no enunciado. Para manter o
repositório público e reproduzível, usamos um problema sintético de duas luas,
gerado localmente com a biblioteca padrão do Python. Nenhum arquivo externo de
dados é distribuído. A seed fica fixa e registrada no código.
"""

from __future__ import annotations

import math
import random


# Constantes do dataset. Alterar estes valores muda os resultados e deve ser
# registrado no README.
DATA_SEED = 42
N_SAMPLES = 600
NOISE = 0.15
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def generate_two_moons(
    n_samples: int = N_SAMPLES,
    noise: float = NOISE,
    seed: int = DATA_SEED,
) -> tuple[list[list[float]], list[int]]:
    """Gera duas luas entrelaçadas com ruído gaussiano.

    Entrada:
        n_samples: número total de exemplos; precisa ser par.
        noise: desvio padrão do ruído adicionado às duas coordenadas.
        seed: seed do gerador aleatório.

    Saída:
        X: lista com n_samples listas de duas coordenadas.
        y: lista com n_samples rótulos 0 ou 1.

    Critério de pronto: com os valores padrão, a função retorna 600 exemplos,
    sendo 300 de cada classe, sem usar numpy.
    """
    if n_samples % 2 != 0:
        raise ValueError("n_samples precisa ser par para manter as classes balanceadas.")
    if noise < 0.0:
        raise ValueError("noise não pode ser negativo.")

    rng = random.Random(seed)
    samples: list[tuple[list[float], int]] = []
    half = n_samples // 2

    # Cada classe é construída separadamente. A segunda lua é refletida e
    # deslocada para produzir a sobreposição típica do problema two moons.
    for class_id in (0, 1):
        for _ in range(half):
            angle = rng.uniform(0.0, math.pi)
            x1 = math.cos(angle)
            x2 = math.sin(angle)

            if class_id == 1:
                x1 = 1.0 - x1
                x2 = 0.5 - x2

            x1 += rng.gauss(0.0, noise)
            x2 += rng.gauss(0.0, noise)

            samples.append(([x1, x2], class_id))

    # Mistura os exemplos para que a ordem não favoreça nenhuma classe.
    rng.shuffle(samples)

    X = [sample[0] for sample in samples]
    y = [sample[1] for sample in samples]
    return X, y


def _shuffle_in_place(values: list, rng: random.Random) -> None:
    """Embaralha uma lista no lugar usando o gerador informado."""
    rng.shuffle(values)


def stratified_split(
    X: list[list[float]],
    y: list[int],
    seed: int = DATA_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> tuple[
    tuple[list[list[float]], list[int]],
    tuple[list[list[float]], list[int]],
    tuple[list[list[float]], list[int]],
]:
    """Divide os dados em treino, validação e teste de forma estratificada.

    Entrada:
        X: features.
        y: rótulos.
        seed: seed usada para embaralhar.
        train_ratio: fração de treino.
        val_ratio: fração de validação.

    Saída:
        (X_train, y_train), (X_val, y_val), (X_test, y_test).

    Critério de pronto: nenhum índice aparece em mais de um conjunto e a
    proporção de classes é preservada em cada conjunto.
    """
    if len(X) != len(y):
        raise ValueError("X e y precisam ter o mesmo tamanho.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio precisa estar entre 0 e 1.")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio precisa estar entre 0 e 1.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio precisa ser menor que 1.")

    rng = random.Random(seed)
    indices_by_class: dict[int, list[int]] = {}

    for index, label in enumerate(y):
        indices_by_class.setdefault(label, []).append(index)

    # Embaralha os índices de cada classe antes de reparti-los. Assim cada
    # conjunto mantém aproximadamente a mesma proporção de rótulos.
    for label in sorted(indices_by_class):
        _shuffle_in_place(indices_by_class[label], rng)

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for label in sorted(indices_by_class):
        indices = indices_by_class[label]
        n_class = len(indices)
        n_train = int(round(n_class * train_ratio))
        n_val = int(round(n_class * val_ratio))

        if n_train + n_val > n_class:
            raise ValueError("As proporções geram mais exemplos do que os disponíveis.")

        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])

    _shuffle_in_place(train_indices, rng)
    _shuffle_in_place(val_indices, rng)
    _shuffle_in_place(test_indices, rng)

    X_train = [X[index] for index in train_indices]
    y_train = [y[index] for index in train_indices]
    X_val = [X[index] for index in val_indices]
    y_val = [y[index] for index in val_indices]
    X_test = [X[index] for index in test_indices]
    y_test = [y[index] for index in test_indices]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def standardize_features(
    X_train: list[list[float]],
    X_val: list[list[float]],
    X_test: list[list[float]],
) -> dict:
    """Padroniza as features com média e desvio padrão do treino.

    Entrada:
        X_train, X_val, X_test: listas de features.

    Saída:
        dicionário com as listas transformadas, além de mean e std usados.

    Critério de pronto: a média de cada coluna do treino fica próxima de zero
    e o desvio padrão próximo de um, sem olhar validação ou teste.
    """
    if not X_train:
        raise ValueError("X_train não pode estar vazio.")

    n_features = len(X_train[0])
    means = [0.0] * n_features
    stds = [0.0] * n_features

    # Calcula a média de cada coluna usando somente o conjunto de treino.
    for column in range(n_features):
        total = 0.0
        for row in X_train:
            total += row[column]
        means[column] = total / len(X_train)

    # Calcula o desvio padrão populacional de cada coluna do treino.
    for column in range(n_features):
        total = 0.0
        for row in X_train:
            difference = row[column] - means[column]
            total += difference * difference
        variance = total / len(X_train)
        stds[column] = math.sqrt(variance)

        # Evita divisão por zero caso alguma coluna seja constante.
        if stds[column] == 0.0:
            stds[column] = 1.0

    def transform(X: list[list[float]]) -> list[list[float]]:
        transformed: list[list[float]] = []
        for row in X:
            new_row: list[float] = []
            for column in range(n_features):
                new_row.append((row[column] - means[column]) / stds[column])
            transformed.append(new_row)
        return transformed

    return {
        "X_train": transform(X_train),
        "X_val": transform(X_val),
        "X_test": transform(X_test),
        "mean": means,
        "std": stds,
    }


def load_data(seed: int = DATA_SEED) -> dict:
    """Gera, divide e padroniza o dataset sintético.

    Entrada:
        seed: seed usada tanto na geração quanto na divisão.

    Saída:
        dicionário com X_train, y_train, X_val, y_val, X_test, y_test,
        mean, std, n_features e n_classes.

    Critério de pronto: os três conjuntos existem, são disjuntos e as
    features estão padronizadas com estatísticas do treino.
    """
    X, y = generate_two_moons(seed=seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(
        X, y, seed=seed
    )
    scaled = standardize_features(X_train, X_val, X_test)

    return {
        "X_train": scaled["X_train"],
        "y_train": y_train,
        "X_val": scaled["X_val"],
        "y_val": y_val,
        "X_test": scaled["X_test"],
        "y_test": y_test,
        "mean": scaled["mean"],
        "std": scaled["std"],
        "n_features": len(scaled["X_train"][0]),
        "n_classes": 2,
    }


if __name__ == "__main__":
    # Execução direta apenas confere tamanhos e balanceamento dos conjuntos.
    data = load_data()
    print(f"Treino: {len(data['X_train'])} exemplos")
    print(f"Validação: {len(data['X_val'])} exemplos")
    print(f"Teste: {len(data['X_test'])} exemplos")
    print(f"Média do treino: {data['mean']}")
    print(f"Desvio padrão do treino: {data['std']}")

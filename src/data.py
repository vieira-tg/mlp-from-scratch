"""Dados sintéticos e divisão treino/validação/teste.

O projeto gera localmente um problema sintético de duas luas usando apenas a
biblioteca padrão do Python. Nenhum arquivo externo de dados é necessário.
"""

import math
import random


# Constantes do dataset. Alterar estes valores muda os resultados e deve ser
# registrado no README.
DATA_SEED = 42
N_SAMPLES = 600
NOISE = 0.15
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def generate_two_moons(n_samples=N_SAMPLES, noise=NOISE, seed=DATA_SEED):
    """Gera duas luas entrelaçadas com ruído gaussiano.

    Devolve:
        X: lista com n_samples listas de duas coordenadas.
        y: lista com n_samples rótulos 0 ou 1.
    """
    if n_samples % 2 != 0:
        raise ValueError("n_samples precisa ser par para manter as classes balanceadas.")
    if noise < 0.0:
        raise ValueError("noise não pode ser negativo.")

    rng = random.Random(seed)
    exemplos = []
    metade = n_samples // 2

    # Cada classe é construída separadamente. A segunda lua é refletida e
    # deslocada para produzir a sobreposição típica do problema two moons.
    for classe in (0, 1):
        for _ in range(metade):
            angulo = rng.uniform(0.0, math.pi)
            x1 = math.cos(angulo)
            x2 = math.sin(angulo)

            if classe == 1:
                x1 = 1.0 - x1
                x2 = 0.5 - x2

            x1 += rng.gauss(0.0, noise)
            x2 += rng.gauss(0.0, noise)

            exemplos.append(([x1, x2], classe))

    # Mistura os exemplos para que a ordem não favoreça nenhuma classe.
    rng.shuffle(exemplos)

    X = [exemplo[0] for exemplo in exemplos]
    y = [exemplo[1] for exemplo in exemplos]
    return X, y


def stratified_split(
    X,
    y,
    seed=DATA_SEED,
    train_ratio=TRAIN_RATIO,
    val_ratio=VAL_RATIO,
):
    """Divide os dados em treino, validação e teste de forma estratificada.

    Devolve:
        (X_train, y_train), (X_val, y_val), (X_test, y_test).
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
    indices_por_classe = {}

    for indice, rotulo in enumerate(y):
        if rotulo not in indices_por_classe:
            indices_por_classe[rotulo] = []
        indices_por_classe[rotulo].append(indice)

    # Embaralha os índices de cada classe antes de reparti-los. Assim cada
    # conjunto mantém aproximadamente a mesma proporção de rótulos.
    for rotulo in sorted(indices_por_classe):
        rng.shuffle(indices_por_classe[rotulo])

    indices_treino = []
    indices_val = []
    indices_teste = []

    for rotulo in sorted(indices_por_classe):
        indices = indices_por_classe[rotulo]
        total_classe = len(indices)
        n_treino = int(round(total_classe * train_ratio))
        n_val = int(round(total_classe * val_ratio))

        if n_treino + n_val > total_classe:
            raise ValueError("As proporções geram mais exemplos do que os disponíveis.")

        indices_treino.extend(indices[:n_treino])
        indices_val.extend(indices[n_treino:n_treino + n_val])
        indices_teste.extend(indices[n_treino + n_val:])

    rng.shuffle(indices_treino)
    rng.shuffle(indices_val)
    rng.shuffle(indices_teste)

    X_train = [X[indice] for indice in indices_treino]
    y_train = [y[indice] for indice in indices_treino]
    X_val = [X[indice] for indice in indices_val]
    y_val = [y[indice] for indice in indices_val]
    X_test = [X[indice] for indice in indices_teste]
    y_test = [y[indice] for indice in indices_teste]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def standardize_features(X_train, X_val, X_test):
    """Padroniza as features com média e desvio padrão do treino."""
    if not X_train:
        raise ValueError("X_train não pode estar vazio.")

    n_features = len(X_train[0])
    medias = [0.0] * n_features
    desvios = [0.0] * n_features

    # Calcula a média de cada coluna usando somente o conjunto de treino.
    for coluna in range(n_features):
        total = 0.0
        for linha in X_train:
            total += linha[coluna]
        medias[coluna] = total / len(X_train)

    # Calcula o desvio padrão populacional de cada coluna do treino.
    for coluna in range(n_features):
        total = 0.0
        for linha in X_train:
            diferenca = linha[coluna] - medias[coluna]
            total += diferenca * diferenca
        variancia = total / len(X_train)
        desvios[coluna] = math.sqrt(variancia)

        # Evita divisão por zero caso alguma coluna seja constante.
        if desvios[coluna] == 0.0:
            desvios[coluna] = 1.0

    def transformar(X):
        transformado = []
        for linha in X:
            nova_linha = []
            for coluna in range(n_features):
                nova_linha.append(
                    (linha[coluna] - medias[coluna]) / desvios[coluna]
                )
            transformado.append(nova_linha)
        return transformado

    return {
        "X_train": transformar(X_train),
        "X_val": transformar(X_val),
        "X_test": transformar(X_test),
        "mean": medias,
        "std": desvios,
    }


def load_data(seed=DATA_SEED):
    """Gera, divide e padroniza o dataset sintético."""
    X, y = generate_two_moons(seed=seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(
        X, y, seed=seed
    )
    padronizado = standardize_features(X_train, X_val, X_test)

    return {
        "X_train": padronizado["X_train"],
        "y_train": y_train,
        "X_val": padronizado["X_val"],
        "y_val": y_val,
        "X_test": padronizado["X_test"],
        "y_test": y_test,
        "mean": padronizado["mean"],
        "std": padronizado["std"],
        "n_features": len(padronizado["X_train"][0]),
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

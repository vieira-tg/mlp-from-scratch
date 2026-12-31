"""MLP binário implementado do zero com Python puro.

O arquivo contém:
    * forward pass com ativação ReLU nas camadas ocultas;
    * saída sigmoide e perda de entropia cruzada binária;
    * backward pass escrito à mão;
    * otimizador Adam;
    * métricas de classificação binária.

Não há numpy, pandas, scikit-learn nem PyTorch neste arquivo. Os laços são
explícitos para deixar o cálculo visível e auditável.
"""

from __future__ import annotations

import math
import random

from data import load_data


# Hiperparâmetros usados nas comparações. As comparações com scikit-learn e
# PyTorch precisam repetir estes valores.
DEFAULT_HIDDEN_SIZES = (16, 16)
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.999
DEFAULT_EPSILON = 1e-8
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 32


def sigmoid(value: float) -> float:
    """Calcula a sigmoide de forma estável para valores muito grandes."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class MLP:
    """Rede neural feedforward pequena, binária e totalmente em Python puro."""

    def __init__(
        self,
        layer_sizes: list[int] | tuple[int, ...],
        seed: int = 0,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        beta1: float = DEFAULT_BETA1,
        beta2: float = DEFAULT_BETA2,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("A rede precisa ter pelo menos entrada e saída.")
        if layer_sizes[-1] != 1:
            raise ValueError("Esta implementação é binária: a saída deve ter tamanho 1.")

        self.layer_sizes = list(layer_sizes)
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.rng = random.Random(seed)

        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []
        self._initialize_parameters()

        # Estados do Adam: um acumulador de primeiro momento e outro de
        # segundo momento para cada peso e cada bias.
        self.first_moment_weights = self._zeros_like_weights()
        self.second_moment_weights = self._zeros_like_weights()
        self.first_moment_biases = self._zeros_like_biases()
        self.second_moment_biases = self._zeros_like_biases()
        self.adam_step = 0

    def _initialize_parameters(self) -> None:
        """Inicializa pesos com Xavier/Glorot uniforme e biases com zero."""
        for layer_index in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[layer_index]
            fan_out = self.layer_sizes[layer_index + 1]
            limit = math.sqrt(6.0 / (fan_in + fan_out))

            layer_weights: list[list[float]] = []
            for _ in range(fan_out):
                row: list[float] = []
                for _ in range(fan_in):
                    row.append(self.rng.uniform(-limit, limit))
                layer_weights.append(row)

            self.weights.append(layer_weights)
            self.biases.append([0.0 for _ in range(fan_out)])

    def _zeros_like_weights(self) -> list[list[list[float]]]:
        """Cria uma estrutura de zeros com o mesmo formato dos pesos."""
        zeros: list[list[list[float]]] = []
        for layer in self.weights:
            zero_layer: list[list[float]] = []
            for row in layer:
                zero_layer.append([0.0 for _ in row])
            zeros.append(zero_layer)
        return zeros

    def _zeros_like_biases(self) -> list[list[float]]:
        """Cria uma estrutura de zeros com o mesmo formato dos biases."""
        return [[0.0 for _ in layer] for layer in self.biases]

    def forward(self, x: list[float]) -> tuple[float, dict]:
        """Executa o forward pass para um exemplo.

        Entrada:
            x: lista com uma feature por neurônio de entrada.

        Saída:
            probabilidade da classe 1 e cache com ativações intermediárias.

        Critério de pronto: a saída fica no intervalo (0, 1) e o cache contém
        todas as ativações necessárias para o backward.
        """
        if len(x) != self.layer_sizes[0]:
            raise ValueError("O exemplo não tem o número esperado de features.")

        activations: list[list[float]] = [list(x)]
        pre_activations: list[list[float]] = []
        current = list(x)

        for layer_index in range(len(self.weights)):
            layer_weights = self.weights[layer_index]
            layer_biases = self.biases[layer_index]
            z_values: list[float] = []

            # Combinação linear de cada neurônio da camada atual.
            for neuron in range(len(layer_weights)):
                total = layer_biases[neuron]
                for previous in range(len(current)):
                    total += layer_weights[neuron][previous] * current[previous]
                z_values.append(total)

            pre_activations.append(z_values)

            # A última camada usa sigmoide; as ocultas usam ReLU.
            if layer_index == len(self.weights) - 1:
                current = [sigmoid(value) for value in z_values]
            else:
                current = [value if value > 0.0 else 0.0 for value in z_values]

            activations.append(current)

        probability = activations[-1][0]
        cache = {
            "activations": activations,
            "pre_activations": pre_activations,
        }
        return probability, cache

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        """Retorna a probabilidade da classe 1 para cada exemplo."""
        probabilities: list[float] = []
        for x in X:
            probability, _ = self.forward(x)
            probabilities.append(probability)
        return probabilities

    def predict(self, X: list[list[float]], threshold: float = 0.5) -> list[int]:
        """Converte probabilidades em rótulos 0 ou 1."""
        predictions: list[int] = []
        for probability in self.predict_proba(X):
            predictions.append(1 if probability >= threshold else 0)
        return predictions

    @staticmethod
    def binary_cross_entropy(y_true: int, y_probability: float) -> float:
        """Calcula a entropia cruzada binária de um único exemplo."""
        probability = min(max(y_probability, 1e-15), 1.0 - 1e-15)
        return -(y_true * math.log(probability) + (1 - y_true) * math.log(1.0 - probability))

    def dataset_loss(self, X: list[list[float]], y: list[int]) -> float:
        """Calcula a perda média de um conjunto."""
        if len(X) != len(y):
            raise ValueError("X e y precisam ter o mesmo tamanho.")
        if not X:
            raise ValueError("O conjunto não pode estar vazio.")

        total = 0.0
        for index in range(len(X)):
            probability, _ = self.forward(X[index])
            total += self.binary_cross_entropy(y[index], probability)
        return total / len(X)

    def backward(self, x: list[float], y_true: int, cache: dict) -> tuple[list, list]:
        """Calcula os gradientes dos pesos e biases para um exemplo.

        Entrada:
            x: features do exemplo.
            y_true: rótulo correto.
            cache: dicionário devolvido por forward.

        Saída:
            gradientes dos pesos e gradientes dos biases, na mesma estrutura
            de self.weights e self.biases.

        Critério de pronto: os gradientes têm o mesmo formato dos parâmetros
        e podem ser comparados com diferenças finitas.
        """
        activations = cache["activations"]
        pre_activations = cache["pre_activations"]
        number_of_layers = len(self.weights)

        # Para saída sigmoide + entropia cruzada, o delta da saída é a - y.
        delta = [activations[-1][0] - y_true]

        gradients_weights: list[list[list[float]]] = [
            [] for _ in range(number_of_layers)
        ]
        gradients_biases: list[list[float]] = [
            [] for _ in range(number_of_layers)
        ]

        # Percorre as camadas de trás para frente.
        for layer_index in range(number_of_layers - 1, -1, -1):
            layer_weights = self.weights[layer_index]
            layer_inputs = activations[layer_index]

            gradient_layer_weights: list[list[float]] = []
            for neuron in range(len(layer_weights)):
                gradient_row: list[float] = []
                for previous in range(len(layer_inputs)):
                    gradient_row.append(delta[neuron] * layer_inputs[previous])
                gradient_layer_weights.append(gradient_row)

            gradients_weights[layer_index] = gradient_layer_weights
            gradients_biases[layer_index] = list(delta)

            if layer_index > 0:
                previous_delta: list[float] = []
                previous_pre_activation = pre_activations[layer_index - 1]

                for previous in range(len(layer_weights[0])):
                    total = 0.0
                    for neuron in range(len(layer_weights)):
                        total += layer_weights[neuron][previous] * delta[neuron]

                    # Derivada da ReLU: 1 para valores positivos, 0 caso contrário.
                    if previous_pre_activation[previous] <= 0.0:
                        total = 0.0
                    previous_delta.append(total)

                delta = previous_delta

        return gradients_weights, gradients_biases

    def _apply_adam(
        self,
        gradients_weights: list[list[list[float]]],
        gradients_biases: list[list[float]],
        batch_size: int,
    ) -> None:
        """Atualiza pesos e biases com Adam para um lote."""
        self.adam_step += 1
        step = self.adam_step

        for layer_index in range(len(self.weights)):
            for neuron in range(len(self.weights[layer_index])):
                for previous in range(len(self.weights[layer_index][neuron])):
                    gradient = (
                        gradients_weights[layer_index][neuron][previous] / batch_size
                    )

                    first = (
                        self.beta1 * self.first_moment_weights[layer_index][neuron][previous]
                        + (1.0 - self.beta1) * gradient
                    )
                    second = (
                        self.beta2 * self.second_moment_weights[layer_index][neuron][previous]
                        + (1.0 - self.beta2) * gradient * gradient
                    )

                    self.first_moment_weights[layer_index][neuron][previous] = first
                    self.second_moment_weights[layer_index][neuron][previous] = second

                    first_corrected = first / (1.0 - self.beta1 ** step)
                    second_corrected = second / (1.0 - self.beta2 ** step)

                    self.weights[layer_index][neuron][previous] -= (
                        self.learning_rate
                        * first_corrected
                        / (math.sqrt(second_corrected) + self.epsilon)
                    )

                gradient_bias = gradients_biases[layer_index][neuron] / batch_size

                first_bias = (
                    self.beta1 * self.first_moment_biases[layer_index][neuron]
                    + (1.0 - self.beta1) * gradient_bias
                )
                second_bias = (
                    self.beta2 * self.second_moment_biases[layer_index][neuron]
                    + (1.0 - self.beta2) * gradient_bias * gradient_bias
                )

                self.first_moment_biases[layer_index][neuron] = first_bias
                self.second_moment_biases[layer_index][neuron] = second_bias

                first_bias_corrected = first_bias / (1.0 - self.beta1 ** step)
                second_bias_corrected = second_bias / (1.0 - self.beta2 ** step)

                self.biases[layer_index][neuron] -= (
                    self.learning_rate
                    * first_bias_corrected
                    / (math.sqrt(second_bias_corrected) + self.epsilon)
                )

    def train(
        self,
        X: list[list[float]],
        y: list[int],
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        X_val: list[list[float]] | None = None,
        y_val: list[int] | None = None,
        verbose: bool = False,
    ) -> dict:
        """Treina a rede com mini-lotes e Adam.

        Entrada:
            X, y: conjunto de treino.
            epochs: número de épocas.
            batch_size: tamanho do lote.
            X_val, y_val: conjunto opcional de validação.
            verbose: imprime a perda a cada 10 épocas quando True.

        Saída:
            histórico com train_loss e val_loss por época.

        Critério de pronto: o histórico tem exatamente uma perda por época e
        o estado do modelo é atualizado em todos os lotes.
        """
        if len(X) != len(y):
            raise ValueError("X e y precisam ter o mesmo tamanho.")
        if not X:
            raise ValueError("O conjunto de treino não pode estar vazio.")
        if batch_size <= 0:
            raise ValueError("batch_size precisa ser positivo.")

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        indices = list(range(len(X)))

        for epoch in range(epochs):
            # Embaralha os índices no início de cada época. A mesma seed
            # reproduz esta ordem.
            self.rng.shuffle(indices)

            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start:start + batch_size]
                accumulated_weights = [
                    [[0.0 for _ in row] for row in layer] for layer in self.weights
                ]
                accumulated_biases = [
                    [0.0 for _ in layer] for layer in self.biases
                ]

                for index in batch_indices:
                    probability, cache = self.forward(X[index])
                    # A perda em si não entra no backward porque a derivada
                    # de sigmoide + BCE já foi simplificada para (a - y).
                    _ = self.binary_cross_entropy(y[index], probability)
                    gradients_weights, gradients_biases = self.backward(
                        X[index], y[index], cache
                    )

                    for layer_index in range(len(self.weights)):
                        for neuron in range(len(self.weights[layer_index])):
                            for previous in range(
                                len(self.weights[layer_index][neuron])
                            ):
                                accumulated_weights[layer_index][neuron][previous] += (
                                    gradients_weights[layer_index][neuron][previous]
                                )
                            accumulated_biases[layer_index][neuron] += (
                                gradients_biases[layer_index][neuron]
                            )

                self._apply_adam(
                    accumulated_weights,
                    accumulated_biases,
                    len(batch_indices),
                )

            train_loss = self.dataset_loss(X, y)
            history["train_loss"].append(train_loss)

            if X_val is not None and y_val is not None:
                history["val_loss"].append(self.dataset_loss(X_val, y_val))

            if verbose and (epoch + 1) % 10 == 0:
                message = f"Época {epoch + 1:3d} | loss treino: {train_loss:.6f}"
                if X_val is not None:
                    message += f" | loss validação: {history['val_loss'][-1]:.6f}"
                print(message)

        return history


def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    """Calcula a matriz de confusão binária no formato TN, FP, FN, TP."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred precisam ter o mesmo tamanho.")

    tn = 0
    fp = 0
    fn = 0
    tp = 0

    for index in range(len(y_true)):
        if y_true[index] == 0 and y_pred[index] == 0:
            tn += 1
        elif y_true[index] == 0 and y_pred[index] == 1:
            fp += 1
        elif y_true[index] == 1 and y_pred[index] == 0:
            fn += 1
        elif y_true[index] == 1 and y_pred[index] == 1:
            tp += 1
        else:
            raise ValueError("Os rótulos precisam ser 0 ou 1.")

    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    """Calcula a acurácia."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred precisam ter o mesmo tamanho.")
    correct = 0
    for index in range(len(y_true)):
        if y_true[index] == y_pred[index]:
            correct += 1
    return correct / len(y_true)


def precision_recall_f1(y_true: list[int], y_pred: list[int]) -> tuple[float, float, float]:
    """Calcula precisão, recall e F1 para a classe positiva."""
    matrix = confusion_matrix(y_true, y_pred)
    tp = matrix["tp"]
    fp = matrix["fp"]
    fn = matrix["fn"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def balanced_accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    """Calcula a média entre sensibilidade e especificidade."""
    matrix = confusion_matrix(y_true, y_pred)
    tp = matrix["tp"]
    tn = matrix["tn"]
    fp = matrix["fp"]
    fn = matrix["fn"]

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return (sensitivity + specificity) / 2.0


def matthews_corrcoef(y_true: list[int], y_pred: list[int]) -> float:
    """Calcula o coeficiente de correlação de Matthews."""
    matrix = confusion_matrix(y_true, y_pred)
    tp = matrix["tp"]
    tn = matrix["tn"]
    fp = matrix["fp"]
    fn = matrix["fn"]

    numerator = (tp * tn) - (fp * fn)
    denominator_squared = (
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    if denominator_squared == 0:
        return 0.0
    return numerator / math.sqrt(denominator_squared)


def cohen_kappa_score(y_true: list[int], y_pred: list[int]) -> float:
    """Calcula o kappa de Cohen."""
    total = len(y_true)
    if total == 0:
        raise ValueError("O conjunto não pode estar vazio.")

    matrix = confusion_matrix(y_true, y_pred)
    observed_agreement = (matrix["tp"] + matrix["tn"]) / total

    true_positive_rate = (matrix["tp"] + matrix["fn"]) / total
    predicted_positive_rate = (matrix["tp"] + matrix["fp"]) / total
    true_negative_rate = (matrix["tn"] + matrix["fp"]) / total
    predicted_negative_rate = (matrix["tn"] + matrix["fn"]) / total

    expected_agreement = (
        true_positive_rate * predicted_positive_rate
        + true_negative_rate * predicted_negative_rate
    )

    if expected_agreement == 1.0:
        return 0.0
    return (observed_agreement - expected_agreement) / (1.0 - expected_agreement)


def roc_auc_score(y_true: list[int], y_probability: list[float]) -> float:
    """Calcula a AUC pela estatística de Mann-Whitney, com tratamento de empates."""
    if len(y_true) != len(y_probability):
        raise ValueError("y_true e y_probability precisam ter o mesmo tamanho.")

    positive_count = 0
    negative_count = 0
    for label in y_true:
        if label == 1:
            positive_count += 1
        elif label == 0:
            negative_count += 1
        else:
            raise ValueError("Os rótulos precisam ser 0 ou 1.")

    if positive_count == 0 or negative_count == 0:
        raise ValueError("A AUC exige as duas classes.")

    # Ordena pelo score e atribui posto médio aos empates.
    order = sorted(range(len(y_probability)), key=lambda index: y_probability[index])
    ranks = [0.0] * len(y_probability)
    position = 0

    while position < len(order):
        end = position
        while (
            end + 1 < len(order)
            and y_probability[order[end + 1]] == y_probability[order[position]]
        ):
            end += 1

        average_rank = ((position + 1) + (end + 1)) / 2.0
        for index in range(position, end + 1):
            ranks[order[index]] = average_rank
        position = end + 1

    positive_rank_sum = 0.0
    for index in range(len(y_true)):
        if y_true[index] == 1:
            positive_rank_sum += ranks[index]

    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)


def log_loss(y_true: list[int], y_probability: list[float]) -> float:
    """Calcula a entropia cruzada binária média."""
    if len(y_true) != len(y_probability):
        raise ValueError("y_true e y_probability precisam ter o mesmo tamanho.")

    total = 0.0
    for index in range(len(y_true)):
        probability = min(max(y_probability[index], 1e-15), 1.0 - 1e-15)
        total -= (
            y_true[index] * math.log(probability)
            + (1 - y_true[index]) * math.log(1.0 - probability)
        )
    return total / len(y_true)


def brier_score(y_true: list[int], y_probability: list[float]) -> float:
    """Calcula o Brier score médio."""
    if len(y_true) != len(y_probability):
        raise ValueError("y_true e y_probability precisam ter o mesmo tamanho.")

    total = 0.0
    for index in range(len(y_true)):
        difference = y_probability[index] - y_true[index]
        total += difference * difference
    return total / len(y_true)


def evaluate_binary_classifier(
    y_true: list[int],
    y_probability: list[float],
    threshold: float = 0.5,
) -> dict:
    """Reúne as métricas binárias usadas no projeto."""
    y_pred = [1 if probability >= threshold else 0 for probability in y_probability]
    precision, recall, f1 = precision_recall_f1(y_true, y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(y_true, y_probability),
        "log_loss": log_loss(y_true, y_probability),
        "brier": brier_score(y_true, y_probability),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def main() -> None:
    """Treina uma rede de referência e imprime a perda e as métricas finais."""
    data = load_data()
    layer_sizes = [data["n_features"], *DEFAULT_HIDDEN_SIZES, 1]

    model = MLP(layer_sizes, seed=0)
    initial_loss = model.dataset_loss(data["X_train"], data["y_train"])

    history = model.train(
        data["X_train"],
        data["y_train"],
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        X_val=data["X_val"],
        y_val=data["y_val"],
        verbose=False,
    )

    probabilities = model.predict_proba(data["X_test"])
    metrics = evaluate_binary_classifier(data["y_test"], probabilities)

    print(f"Arquitetura: {layer_sizes}")
    print(f"Seed do modelo: 0")
    print(f"Loss inicial (treino): {initial_loss:.8f}")
    first_five = ", ".join(
        f"{value:.8f}" for value in history["train_loss"][:5]
    )
    print(f"Loss das 5 primeiras épocas (treino): {first_five}")
    print(f"Loss final (treino): {history['train_loss'][-1]:.8f}")
    print(f"Loss final (validação): {history['val_loss'][-1]:.8f}")
    print(f"Acurácia final (teste): {metrics['accuracy']:.6f}")
    print(f"F1 final (teste): {metrics['f1']:.6f}")


if __name__ == "__main__":
    main()

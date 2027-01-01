"""MLP binário implementado do zero com Python puro.

O arquivo contém:
    * forward pass com ReLU nas camadas ocultas;
    * saída sigmoide e perda de entropia cruzada binária;
    * backward pass escrito à mão;
    * otimizador Adam;
    * métricas de classificação binária.

Não há numpy, pandas, scikit-learn nem PyTorch neste arquivo.
Os laços são explícitos para deixar o cálculo visível.
"""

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


def sigmoid(value):
    """Calcula a sigmoide de forma estável para valores muito grandes."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class MLP:
    """Rede neural feedforward pequena, binária e totalmente em Python puro.

    Os pesos ficam em self.weights no formato:
        weights[camada][neuronio][conexao_anterior]

    Os biases ficam em self.biases no formato:
        biases[camada][neuronio]
    """

    def __init__(
        self,
        layer_sizes,
        seed=0,
        learning_rate=DEFAULT_LEARNING_RATE,
        beta1=DEFAULT_BETA1,
        beta2=DEFAULT_BETA2,
        epsilon=DEFAULT_EPSILON,
    ):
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

        self.weights = []
        self.biases = []
        self._initialize_parameters()

        # Estados do Adam: m = primeiro momento, v = segundo momento.
        # Existem um valor para cada peso e para cada bias.
        self.m_pesos = self._criar_zeros_pesos()
        self.v_pesos = self._criar_zeros_pesos()
        self.m_vieses = self._criar_zeros_vieses()
        self.v_vieses = self._criar_zeros_vieses()
        self.passo_adam = 0

    def _initialize_parameters(self):
        """Inicializa pesos com Xavier/Glorot uniforme e biases com zero."""
        for camada in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[camada]
            fan_out = self.layer_sizes[camada + 1]
            limite = math.sqrt(6.0 / (fan_in + fan_out))

            pesos_camada = []
            for _ in range(fan_out):
                linha = []
                for _ in range(fan_in):
                    linha.append(self.rng.uniform(-limite, limite))
                pesos_camada.append(linha)

            self.weights.append(pesos_camada)
            self.biases.append([0.0 for _ in range(fan_out)])

    def _criar_zeros_pesos(self):
        """Cria uma estrutura de zeros com o mesmo formato dos pesos."""
        zeros = []
        for camada in self.weights:
            zeros_camada = []
            for linha in camada:
                zeros_camada.append([0.0 for _ in linha])
            zeros.append(zeros_camada)
        return zeros

    def _criar_zeros_vieses(self):
        """Cria uma estrutura de zeros com o mesmo formato dos biases."""
        return [[0.0 for _ in camada] for camada in self.biases]

    def forward(self, x):
        """Executa o forward pass para um exemplo.

        Devolve a probabilidade da classe 1 e um cache com as ativações
        intermediárias usadas no backward.
        """
        if len(x) != self.layer_sizes[0]:
            raise ValueError("O exemplo não tem o número esperado de features.")

        ativacoes = [list(x)]
        pre_ativacoes = []
        atual = list(x)

        for camada in range(len(self.weights)):
            pesos_camada = self.weights[camada]
            vieses_camada = self.biases[camada]
            z_valores = []

            # Combinação linear de cada neurônio da camada atual.
            for neuronio in range(len(pesos_camada)):
                total = vieses_camada[neuronio]
                for anterior in range(len(atual)):
                    total += pesos_camada[neuronio][anterior] * atual[anterior]
                z_valores.append(total)

            pre_ativacoes.append(z_valores)

            # A última camada usa sigmoide; as ocultas usam ReLU.
            if camada == len(self.weights) - 1:
                atual = [sigmoid(valor) for valor in z_valores]
            else:
                atual = [valor if valor > 0.0 else 0.0 for valor in z_valores]

            ativacoes.append(atual)

        probabilidade = ativacoes[-1][0]
        cache = {
            "activations": ativacoes,
            "pre_activations": pre_ativacoes,
        }
        return probabilidade, cache

    def predict_proba(self, X):
        """Retorna a probabilidade da classe 1 para cada exemplo."""
        probabilidades = []
        for x in X:
            probabilidade, _ = self.forward(x)
            probabilidades.append(probabilidade)
        return probabilidades

    def predict(self, X, threshold=0.5):
        """Converte probabilidades em rótulos 0 ou 1."""
        previsoes = []
        for probabilidade in self.predict_proba(X):
            previsoes.append(1 if probabilidade >= threshold else 0)
        return previsoes

    @staticmethod
    def binary_cross_entropy(y_true, y_probability):
        """Calcula a entropia cruzada binária de um único exemplo."""
        probabilidade = min(max(y_probability, 1e-15), 1.0 - 1e-15)
        return -(
            y_true * math.log(probabilidade)
            + (1 - y_true) * math.log(1.0 - probabilidade)
        )

    def dataset_loss(self, X, y):
        """Calcula a perda média de um conjunto."""
        if len(X) != len(y):
            raise ValueError("X e y precisam ter o mesmo tamanho.")
        if not X:
            raise ValueError("O conjunto não pode estar vazio.")

        total = 0.0
        for indice in range(len(X)):
            probabilidade, _ = self.forward(X[indice])
            total += self.binary_cross_entropy(y[indice], probabilidade)
        return total / len(X)

    def backward(self, x, y_true, cache):
        """Calcula os gradientes dos pesos e biases para um exemplo.

        Devolve os gradientes na mesma estrutura de self.weights e self.biases.
        """
        ativacoes = cache["activations"]
        pre_ativacoes = cache["pre_activations"]
        total_camadas = len(self.weights)

        # Para saída sigmoide + entropia cruzada, o delta da saída é a - y.
        delta = [ativacoes[-1][0] - y_true]

        gradientes_pesos = [[] for _ in range(total_camadas)]
        gradientes_vieses = [[] for _ in range(total_camadas)]

        # Percorre as camadas de trás para frente.
        for camada in range(total_camadas - 1, -1, -1):
            pesos_camada = self.weights[camada]
            entradas_camada = ativacoes[camada]

            gradiente_camada = []
            for neuronio in range(len(pesos_camada)):
                linha_gradiente = []
                for anterior in range(len(entradas_camada)):
                    linha_gradiente.append(delta[neuronio] * entradas_camada[anterior])
                gradiente_camada.append(linha_gradiente)

            gradientes_pesos[camada] = gradiente_camada
            gradientes_vieses[camada] = list(delta)

            if camada > 0:
                delta_anterior = []
                pre_ativacao_anterior = pre_ativacoes[camada - 1]

                for anterior in range(len(pesos_camada[0])):
                    total = 0.0
                    for neuronio in range(len(pesos_camada)):
                        total += pesos_camada[neuronio][anterior] * delta[neuronio]

                    # Derivada da ReLU: 1 para valores positivos, 0 caso contrário.
                    if pre_ativacao_anterior[anterior] <= 0.0:
                        total = 0.0
                    delta_anterior.append(total)

                delta = delta_anterior

        return gradientes_pesos, gradientes_vieses

    def _apply_adam(self, gradientes_pesos, gradientes_vieses, batch_size):
        """Atualiza pesos e biases com Adam para um lote."""
        self.passo_adam += 1
        passo = self.passo_adam

        for camada in range(len(self.weights)):
            for neuronio in range(len(self.weights[camada])):
                # Atualiza cada peso da camada.
                for anterior in range(len(self.weights[camada][neuronio])):
                    gradiente = (
                        gradientes_pesos[camada][neuronio][anterior] / batch_size
                    )

                    m = (
                        self.beta1 * self.m_pesos[camada][neuronio][anterior]
                        + (1.0 - self.beta1) * gradiente
                    )
                    v = (
                        self.beta2 * self.v_pesos[camada][neuronio][anterior]
                        + (1.0 - self.beta2) * gradiente * gradiente
                    )

                    self.m_pesos[camada][neuronio][anterior] = m
                    self.v_pesos[camada][neuronio][anterior] = v

                    m_corrigido = m / (1.0 - self.beta1 ** passo)
                    v_corrigido = v / (1.0 - self.beta2 ** passo)

                    self.weights[camada][neuronio][anterior] -= (
                        self.learning_rate
                        * m_corrigido
                        / (math.sqrt(v_corrigido) + self.epsilon)
                    )

                # Atualiza o bias do neurônio.
                gradiente_bias = gradientes_vieses[camada][neuronio] / batch_size

                m_bias = (
                    self.beta1 * self.m_vieses[camada][neuronio]
                    + (1.0 - self.beta1) * gradiente_bias
                )
                v_bias = (
                    self.beta2 * self.v_vieses[camada][neuronio]
                    + (1.0 - self.beta2) * gradiente_bias * gradiente_bias
                )

                self.m_vieses[camada][neuronio] = m_bias
                self.v_vieses[camada][neuronio] = v_bias

                m_bias_corrigido = m_bias / (1.0 - self.beta1 ** passo)
                v_bias_corrigido = v_bias / (1.0 - self.beta2 ** passo)

                self.biases[camada][neuronio] -= (
                    self.learning_rate
                    * m_bias_corrigido
                    / (math.sqrt(v_bias_corrigido) + self.epsilon)
                )

    def train(
        self,
        X,
        y,
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        X_val=None,
        y_val=None,
        verbose=False,
    ):
        """Treina a rede com mini-lotes e Adam.

        Devolve um histórico com as perdas de treino e de validação por época.
        """
        if len(X) != len(y):
            raise ValueError("X e y precisam ter o mesmo tamanho.")
        if not X:
            raise ValueError("O conjunto de treino não pode estar vazio.")
        if batch_size <= 0:
            raise ValueError("batch_size precisa ser positivo.")

        historico = {"train_loss": [], "val_loss": []}
        indices = list(range(len(X)))

        for epoca in range(epochs):
            # Embaralha os índices no início de cada época.
            self.rng.shuffle(indices)

            for inicio in range(0, len(indices), batch_size):
                indices_lote = indices[inicio:inicio + batch_size]
                pesos_acumulados = self._criar_zeros_pesos()
                vieses_acumulados = self._criar_zeros_vieses()

                for indice in indices_lote:
                    probabilidade, cache = self.forward(X[indice])
                    # A perda em si não entra no backward porque a derivada
                    # de sigmoide + BCE já foi simplificada para (a - y).
                    _ = self.binary_cross_entropy(y[indice], probabilidade)
                    gradientes_pesos, gradientes_vieses = self.backward(
                        X[indice], y[indice], cache
                    )

                    for camada in range(len(self.weights)):
                        for neuronio in range(len(self.weights[camada])):
                            for anterior in range(
                                len(self.weights[camada][neuronio])
                            ):
                                pesos_acumulados[camada][neuronio][anterior] += (
                                    gradientes_pesos[camada][neuronio][anterior]
                                )
                            vieses_acumulados[camada][neuronio] += (
                                gradientes_vieses[camada][neuronio]
                            )

                self._apply_adam(
                    pesos_acumulados,
                    vieses_acumulados,
                    len(indices_lote),
                )

            perda_treino = self.dataset_loss(X, y)
            historico["train_loss"].append(perda_treino)

            if X_val is not None and y_val is not None:
                historico["val_loss"].append(self.dataset_loss(X_val, y_val))

            if verbose and (epoca + 1) % 10 == 0:
                mensagem = f"Época {epoca + 1:3d} | loss treino: {perda_treino:.6f}"
                if X_val is not None:
                    mensagem += f" | loss validação: {historico['val_loss'][-1]:.6f}"
                print(mensagem)

        return historico


def confusion_matrix(y_true, y_pred):
    """Calcula a matriz de confusão binária no formato TN, FP, FN, TP."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred precisam ter o mesmo tamanho.")

    tn = 0
    fp = 0
    fn = 0
    tp = 0

    for indice in range(len(y_true)):
        if y_true[indice] == 0 and y_pred[indice] == 0:
            tn += 1
        elif y_true[indice] == 0 and y_pred[indice] == 1:
            fp += 1
        elif y_true[indice] == 1 and y_pred[indice] == 0:
            fn += 1
        elif y_true[indice] == 1 and y_pred[indice] == 1:
            tp += 1
        else:
            raise ValueError("Os rótulos precisam ser 0 ou 1.")

    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def accuracy_score(y_true, y_pred):
    """Calcula a acurácia."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred precisam ter o mesmo tamanho.")
    acertos = 0
    for indice in range(len(y_true)):
        if y_true[indice] == y_pred[indice]:
            acertos += 1
    return acertos / len(y_true)


def precision_recall_f1(y_true, y_pred):
    """Calcula precisão, recall e F1 para a classe positiva."""
    matriz = confusion_matrix(y_true, y_pred)
    tp = matriz["tp"]
    fp = matriz["fp"]
    fn = matriz["fn"]

    precisao = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precisao * recall / (precisao + recall)
        if (precisao + recall) > 0
        else 0.0
    )
    return precisao, recall, f1


def balanced_accuracy_score(y_true, y_pred):
    """Calcula a média entre sensibilidade e especificidade."""
    matriz = confusion_matrix(y_true, y_pred)
    tp = matriz["tp"]
    tn = matriz["tn"]
    fp = matriz["fp"]
    fn = matriz["fn"]

    sensibilidade = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return (sensibilidade + especificidade) / 2.0


def matthews_corrcoef(y_true, y_pred):
    """Calcula o coeficiente de correlação de Matthews."""
    matriz = confusion_matrix(y_true, y_pred)
    tp = matriz["tp"]
    tn = matriz["tn"]
    fp = matriz["fp"]
    fn = matriz["fn"]

    numerador = (tp * tn) - (fp * fn)
    denominador_quadrado = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denominador_quadrado == 0:
        return 0.0
    return numerador / math.sqrt(denominador_quadrado)


def cohen_kappa_score(y_true, y_pred):
    """Calcula o kappa de Cohen."""
    total = len(y_true)
    if total == 0:
        raise ValueError("O conjunto não pode estar vazio.")

    matriz = confusion_matrix(y_true, y_pred)
    concordancia_observada = (matriz["tp"] + matriz["tn"]) / total

    taxa_positivo_real = (matriz["tp"] + matriz["fn"]) / total
    taxa_positivo_previsto = (matriz["tp"] + matriz["fp"]) / total
    taxa_negativo_real = (matriz["tn"] + matriz["fp"]) / total
    taxa_negativo_previsto = (matriz["tn"] + matriz["fn"]) / total

    concordancia_esperada = (
        taxa_positivo_real * taxa_positivo_previsto
        + taxa_negativo_real * taxa_negativo_previsto
    )

    if concordancia_esperada == 1.0:
        return 0.0
    return (concordancia_observada - concordancia_esperada) / (
        1.0 - concordancia_esperada
    )


def roc_auc_score(y_true, y_probability):
    """Calcula a AUC pela estatística de Mann-Whitney, com tratamento de empates."""
    if len(y_true) != len(y_probability):
        raise ValueError("y_true e y_probability precisam ter o mesmo tamanho.")

    total_positivos = 0
    total_negativos = 0
    for rotulo in y_true:
        if rotulo == 1:
            total_positivos += 1
        elif rotulo == 0:
            total_negativos += 1
        else:
            raise ValueError("Os rótulos precisam ser 0 ou 1.")

    if total_positivos == 0 or total_negativos == 0:
        raise ValueError("A AUC exige as duas classes.")

    # Ordena pelo score e atribui posto médio aos empates.
    ordem = sorted(
        range(len(y_probability)),
        key=lambda indice: y_probability[indice],
    )
    postos = [0.0] * len(y_probability)
    posicao = 0

    while posicao < len(ordem):
        fim = posicao
        while (
            fim + 1 < len(ordem)
            and y_probability[ordem[fim + 1]] == y_probability[ordem[posicao]]
        ):
            fim += 1

        posto_medio = ((posicao + 1) + (fim + 1)) / 2.0
        for indice in range(posicao, fim + 1):
            postos[ordem[indice]] = posto_medio
        posicao = fim + 1

    soma_postos_positivos = 0.0
    for indice in range(len(y_true)):
        if y_true[indice] == 1:
            soma_postos_positivos += postos[indice]

    return (
        soma_postos_positivos
        - total_positivos * (total_positivos + 1) / 2.0
    ) / (total_positivos * total_negativos)


def log_loss(y_true, y_probability):
    """Calcula a entropia cruzada binária média."""
    if len(y_true) != len(y_probability):
        raise ValueError("y_true e y_probability precisam ter o mesmo tamanho.")

    total = 0.0
    for indice in range(len(y_true)):
        probabilidade = min(max(y_probability[indice], 1e-15), 1.0 - 1e-15)
        total -= (
            y_true[indice] * math.log(probabilidade)
            + (1 - y_true[indice]) * math.log(1.0 - probabilidade)
        )
    return total / len(y_true)


def brier_score(y_true, y_probability):
    """Calcula o Brier score médio."""
    if len(y_true) != len(y_probability):
        raise ValueError("y_true e y_probability precisam ter o mesmo tamanho.")

    total = 0.0
    for indice in range(len(y_true)):
        diferenca = y_probability[indice] - y_true[indice]
        total += diferenca * diferenca
    return total / len(y_true)


def evaluate_binary_classifier(y_true, y_probability, threshold=0.5):
    """Reúne as métricas binárias usadas no projeto."""
    y_pred = [1 if probabilidade >= threshold else 0 for probabilidade in y_probability]
    precisao, recall, f1 = precision_recall_f1(y_true, y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precisao,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(y_true, y_probability),
        "log_loss": log_loss(y_true, y_probability),
        "brier": brier_score(y_true, y_probability),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def main():
    """Treina uma rede de referência e imprime a perda e as métricas finais."""
    data = load_data()
    layer_sizes = [data["n_features"], *DEFAULT_HIDDEN_SIZES, 1]

    model = MLP(layer_sizes, seed=0)
    perda_inicial = model.dataset_loss(data["X_train"], data["y_train"])

    historico = model.train(
        data["X_train"],
        data["y_train"],
        epochs=DEFAULT_EPOCHS,
        batch_size=DEFAULT_BATCH_SIZE,
        X_val=data["X_val"],
        y_val=data["y_val"],
        verbose=False,
    )

    probabilidades = model.predict_proba(data["X_test"])
    metricas = evaluate_binary_classifier(data["y_test"], probabilidades)

    print(f"Arquitetura: {layer_sizes}")
    print(f"Seed do modelo: 0")
    print(f"Loss inicial (treino): {perda_inicial:.8f}")
    primeiras_cinco = ", ".join(
        f"{valor:.8f}" for valor in historico["train_loss"][:5]
    )
    print(f"Loss das 5 primeiras épocas (treino): {primeiras_cinco}")
    print(f"Loss final (treino): {historico['train_loss'][-1]:.8f}")
    print(f"Loss final (validação): {historico['val_loss'][-1]:.8f}")
    print(f"Acurácia final (teste): {metricas['accuracy']:.6f}")
    print(f"F1 final (teste): {metricas['f1']:.6f}")


if __name__ == "__main__":
    main()

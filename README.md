# mlp-from-scratch

## Sobre

Projeto desenvolvido na pós-graduação em IA Aplicada (IFG).

Implementa um MLP binário do zero em Python puro, sem numpy e sem bibliotecas de aprendizado de máquina no núcleo. O projeto inclui forward pass, backward pass escrito à mão, otimizador Adam, verificação numérica de gradientes, testes com `pytest` e comparação com scikit-learn e PyTorch no mesmo conjunto de dados.

Os cálculos ficam visíveis em laços `for` explícitos: pesos, biases, ativações e atualizações do Adam estão no código.

## Dataset

O dataset é gerado por `src/data.py`, sem arquivos externos:

- problema sintético de duas luas (`two moons`) com 600 exemplos, 2 features e 2 classes (300 exemplos por classe);
- ruído gaussiano com desvio padrão 0.15;
- seed de geração e divisão igual a 42;
- divisão estratificada: 70% treino (420), 15% validação (90) e 15% teste (90);
- normalização z-score ajustada apenas no treino.

Para gerar e conferir os dados:

```bash
python src/data.py
```

## Estrutura

```text
mlp-from-scratch/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── .editorconfig
├── .gitattributes
├── src/
│   ├── mlp_scratch.py       # MLP, forward, backward, Adam e métricas
│   ├── data.py              # geração, divisão e padronização
│   ├── gradient_check.py    # verificação por diferenças finitas
│   ├── compare_sklearn.py   # MLP do zero + scikit-learn
│   └── compare_pytorch.py   # PyTorch, tabela e gráfico
├── tests/
│   └── test_mlp.py
└── results/
    ├── phase1_baseline.json
    ├── metrics.json
    ├── metrics.md
    └── loss_curves.png
```

## Instalação

Ambiente usado: Python 3.14.4 no Linux, com PyTorch CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

O `requirements.txt` fixa as versões diretas do projeto. O índice extra é necessário para instalar `torch==2.15.0+cpu`.

## Como rodar

Execute a partir da raiz do repositório, com o ambiente virtual ativado:

```bash
python src/data.py
python src/mlp_scratch.py
python src/gradient_check.py
python -m pytest -q
python src/compare_sklearn.py
python src/compare_pytorch.py
```

`compare_pytorch.py` acrescenta o bloco do PyTorch em `results/metrics.json` e gera `results/metrics.md` e `results/loss_curves.png`. Por isso, rode `compare_sklearn.py` antes.

## Configuração do experimento

- Arquitetura: `2 -> 16 -> 16 -> 1`
- Ativação oculta: ReLU
- Ativação de saída: sigmoide
- Perda: entropia cruzada binária
- Otimizador: Adam
- Learning rate: 0.01
- Betas: 0.9 e 0.999
- Epsilon: 1e-8
- Épocas: 100
- Tamanho do lote: 32
- Seeds dos modelos: 0, 1, 2, 3 e 4

## Gradient checking

O `backward` calcula o gradiente analítico de cada peso e bias. O script `src/gradient_check.py` perturba um parâmetro por vez com diferenças finitas centrais usando `epsilon = 1e-5` e compara o resultado numérico com o analítico.

O erro relativo é `|a - n| / (|a| + |n| + 1e-12)`, em que `a` é o gradiente analítico e `n` é o numérico. A verificação usa uma rede `2 -> 3 -> 1`, seed 123 e os três primeiros exemplos de treino.

## Resultados

Média ± desvio padrão amostral das 5 seeds (0 a 4) no conjunto de teste com 90 exemplos:

| Implementação | Acurácia | Acurácia balanceada | Precisão | Recall | F1 | ROC AUC | Log loss | Brier | MCC | Kappa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP do zero | 0.9911 ± 0.0050 | 0.9911 ± 0.0050 | 1.0000 ± 0.0000 | 0.9822 ± 0.0099 | 0.9910 ± 0.0050 | 1.0000 ± 0.0000 | 0.0135 ± 0.0042 | 0.0051 ± 0.0019 | 0.9824 ± 0.0098 | 0.9822 ± 0.0099 |
| scikit-learn | 0.9911 ± 0.0050 | 0.9911 ± 0.0050 | 1.0000 ± 0.0000 | 0.9822 ± 0.0099 | 0.9910 ± 0.0050 | 1.0000 ± 0.0000 | 0.0120 ± 0.0030 | 0.0046 ± 0.0014 | 0.9824 ± 0.0098 | 0.9822 ± 0.0099 |
| PyTorch | 0.9911 ± 0.0050 | 0.9911 ± 0.0050 | 1.0000 ± 0.0000 | 0.9822 ± 0.0099 | 0.9910 ± 0.0050 | 1.0000 ± 0.0000 | 0.0137 ± 0.0050 | 0.0051 ± 0.0021 | 0.9824 ± 0.0098 | 0.9822 ± 0.0099 |

![Curvas de loss por época](results/loss_curves.png)

Matrizes de confusão somadas nas 5 seeds:

| Implementação | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| MLP do zero | 225 | 0 | 4 | 221 |
| scikit-learn | 225 | 0 | 4 | 221 |
| PyTorch | 225 | 0 | 4 | 221 |

O baseline da seed 0 está em `results/phase1_baseline.json`: perda inicial de treino `0.6923319384`, perda final de treino `0.0187700237`, perda final de validação `0.0060338889` e acurácia de teste `0.9888888889`.

As três implementações apresentam o mesmo desempenho médio nas métricas de classificação, com 4 erros em 450 previsões de teste somadas.

## Glossário

**Dados e treino**

- **Ruído gaussiano:** valores aleatórios de uma distribuição normal com média 0 e desvio padrão 0.15, somados às coordenadas dos pontos para que as duas classes se sobreponham.
- **Seed 42:** semente do gerador aleatório usada para gerar o dataset e dividir os conjuntos; com o mesmo valor, os dados e a divisão são sempre iguais.
- **Normalização z-score:** transforma cada feature em `(valor - média) / desvio padrão`. No projeto é aplicada às 2 features de entrada, usando média e desvio padrão calculados apenas no treino.
- **Épocas:** quantidade de passagens completas pelo conjunto de treino (100).
- **Tamanho do lote:** quantidade de exemplos acumulados antes de cada atualização dos pesos (32).
- **Seeds dos modelos (0 a 4):** sementes que controlam a inicialização dos pesos e a ordem dos lotes em cada um dos cinco treinos independentes.

**Modelo e otimização**

- **Arquitetura `2 -> 16 -> 16 -> 1`:** 2 neurônios de entrada (as 2 features), duas camadas ocultas com 16 neurônios cada (ReLU) e 1 neurônio de saída (sigmoide, probabilidade da classe 1).
- **Entropia cruzada binária:** perda `-[y * log(p) + (1 - y) * log(1 - p)]`, que mede o erro entre o rótulo verdadeiro `y` e a probabilidade prevista `p`.
- **Atualização do Adam:** o otimizador mantém médias móveis do gradiente (`m`) e do gradiente ao quadrado (`v`) para cada peso e bias e ajusta cada parâmetro com passo adaptativo.
- **Learning rate (0.01):** tamanho do passo aplicado na atualização dos pesos.
- **Betas (0.9 e 0.999):** fatores de decaimento das médias móveis do primeiro e do segundo momento do gradiente.
- **Epsilon (1e-8):** constante pequena somada ao denominador para evitar divisão por zero.
- **Gradiente analítico:** derivada exata da perda em relação a cada peso e bias, calculada pelo `backward` com a regra da cadeia; o gradient checking compara esse valor com uma aproximação numérica.
- **Loss de treino:** entropia cruzada binária média sobre todos os exemplos de treino, calculada ao final de cada época em `dataset_loss`.

**Métricas**

- **Acurácia balanceada:** média entre a sensibilidade (`TP / (TP + FN)`) e a especificidade (`TN / (TN + FP)`).
- **Precisão:** entre os exemplos previstos como classe 1, a fração que realmente é classe 1 (`TP / (TP + FP)`).
- **Recall:** entre os exemplos que são classe 1, a fração que o modelo encontrou (`TP / (TP + FN)`).
- **F1:** média harmônica entre precisão e recall.
- **ROC AUC:** probabilidade de um exemplo positivo receber score maior que um negativo; 1.0 é o máximo.
- **Log loss:** entropia cruzada binária média calculada com as probabilidades previstas.
- **Brier:** média do erro quadrático entre a probabilidade prevista e o rótulo verdadeiro.
- **MCC:** correlação de Matthews entre rótulos reais e previstos, variando de -1 a 1.
- **Kappa:** concordância entre previsto e real descontando o que seria esperado por acaso, variando de -1 a 1.

## Licença

MIT. Veja `LICENSE`.

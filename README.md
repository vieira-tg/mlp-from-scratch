# mlp-from-scratch

## Contexto acadêmico

Desenvolvido durante a pós-graduação em IA Aplicada (IFG).

## O que é

Este repositório implementa um MLP binário do zero em Python puro, sem numpy e sem bibliotecas de aprendizado de máquina no núcleo da rede. A implementação inclui forward pass, backward pass escrito à mão, otimizador Adam, verificação numérica de gradientes, testes com pytest e comparação com scikit-learn e PyTorch no mesmo conjunto de dados.

O objetivo é tornar visíveis os cálculos que normalmente ficam dentro das bibliotecas: cada peso, bias, ativação e atualização do Adam está em laços `for` explícitos.

## Dataset

Não há dataset externo nem arquivo de dados distribuído no repositório. O arquivo `src/data.py` gera um problema sintético de duas luas (`two moons`) com 600 exemplos, duas features e duas classes:

- 300 exemplos de cada classe;
- ruído gaussiano com desvio padrão 0.15;
- seed de geração e divisão igual a 42;
- divisão estratificada de 70% treino, 15% validação e 15% teste;
- normalização z-score ajustada apenas no treino.

Como o dataset é gerado pelo próprio código, não há material de terceiros nem dataset sem licença clara sendo redistribuído. Para obter os dados, basta executar `python src/data.py`.

## Como instalar

Ambiente usado: Python 3.14.4 no Ubuntu 26.04 (Linux), com PyTorch CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

O arquivo `requirements.txt` fixa as versões efetivamente instaladas. O PyTorch foi instalado como `2.15.0+cpu`; o índice extra acima é necessário para essa variante.

## Como rodar

Execute a partir da raiz do repositório:

```bash
python src/data.py
python src/mlp_scratch.py
python src/gradient_check.py
python -m pytest -q
python src/compare_sklearn.py
python src/compare_pytorch.py
```

A ordem importa: `compare_pytorch.py` acrescenta o bloco do PyTorch ao `results/metrics.json` criado por `compare_sklearn.py` e, ao final, gera também `results/metrics.md` e `results/loss_curves.png`.

## Estrutura de pastas

```text
mlp-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── LICENSE
├── src/
│   ├── mlp_scratch.py       # MLP, forward, backward, Adam e métricas
│   ├── data.py              # geração, split e padronização
│   ├── gradient_check.py    # diferenças finitas centrais
│   ├── compare_sklearn.py   # MLP do zero + scikit-learn
│   └── compare_pytorch.py   # PyTorch, gráfico e tabela
├── tests/
│   └── test_mlp.py
└── results/
    ├── phase1_baseline.json
    ├── metrics.json
    ├── metrics.md
    └── loss_curves.png
```

O diretório `.venv/` é local, fica fora do versionamento e não faz parte da estrutura publicada.

## Configuração do experimento

- Arquitetura: `2 -> 16 -> 16 -> 1`;
- ativação oculta: ReLU;
- ativação de saída: sigmoide;
- perda: entropia cruzada binária;
- otimizador: Adam;
- learning rate: 0.01;
- betas: 0.9 e 0.999;
- epsilon: 1e-8;
- épocas: 100;
- tamanho do lote: 32;
- seeds dos modelos: 0, 1, 2, 3 e 4.

## Gradient checking

O `backward` calcula o gradiente analítico de cada peso e bias. O script `src/gradient_check.py` perturba um parâmetro por vez com diferenças finitas centrais, usando `epsilon = 1e-5`, e compara o resultado numérico com o analítico. O erro relativo é `|a - n| / (|a| + |n| + 1e-12)`, em que `a` é o gradiente analítico e `n` é o numérico.

A verificação usa uma rede pequena `2 -> 3 -> 1`, seed 123 e os três primeiros exemplos de treino. O maior erro relativo medido foi `2.753367010601e-09`, abaixo do limite de `1e-5`; a execução terminou com `APROVADO`.

## Resultados reais

A tabela abaixo foi gerada a partir de `results/metrics.json`. Os valores são média ± desvio padrão amostral das 5 seeds, calculados no conjunto de teste com 90 exemplos.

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

O baseline inicial de uma seed está em `results/phase1_baseline.json`: perda inicial de treino `0.6923319384`, perda final de treino `0.0187700237`, perda final de validação `0.0060338889` e acurácia de teste `0.9888888889` para a seed 0.

## Conclusão

Nas 5 seeds, as três implementações tiveram a mesma acurácia média, o mesmo F1, o mesmo ROC AUC e a mesma matriz de confusão somada. O MLP do zero não superou o scikit-learn e ficou praticamente empatado com o PyTorch: o log loss médio foi `0.0135`, contra `0.0120` do scikit-learn e `0.0137` do PyTorch. A acurácia média é idêntica; a matriz somada tem apenas 4 erros em 450 previsões (90 exemplos × 5 seeds), então os números não sustentam a afirmação de superioridade de qualquer uma das implementações.

## Diferenças anotadas na comparação

- A inicialização dos pesos não é idêntica. O MLP do zero usa Xavier/Glorot uniforme com o gerador `random` do Python; o scikit-learn usa a própria inicialização internamente e o PyTorch usa Xavier uniforme com o gerador do próprio PyTorch.
- A ordem dos mini-lotes não é idêntica entre as três implementações, embora todas usem lote 32, 100 épocas e a mesma seed de modelo. Cada biblioteca tem seu próprio gerador de números aleatórios.
- O MLP do zero e o PyTorch registram a perda de treino no conjunto completo depois de cada época. O scikit-learn registra a sua própria `loss_curve_` por época.
- O scikit-learn emitiu `ConvergenceWarning` nas 5 seeds porque atingiu `max_iter=100` sem convergir. O limite foi mantido para respeitar o mesmo número de épocas.
- Nenhuma implementação usou parada antecipada. O scikit-learn foi configurado com `early_stopping=False`, `alpha=0` e `n_iter_no_change=100`; o MLP do zero e o PyTorch também treinaram as 100 épocas.
- O conjunto de validação foi registrado, mas não foi usado para escolher época ou modelo.

## Limitações

- O dataset é sintético e pequeno; os resultados não podem ser generalizados para dados reais.
- O teste tem apenas 90 exemplos; uma diferença de um exemplo altera a acurácia em aproximadamente 0.0111.
- O scikit-learn não convergiu em 100 épocas e emitiu avisos de convergência.
- Não houve busca de hiperparâmetros, validação cruzada, regularização, dropout ou teste estatístico entre as implementações.
- O PyTorch foi executado somente em CPU.
- As métricas foram calculadas pelas mesmas funções Python do projeto a partir das probabilidades previstas; não foram usadas implementações externas de métricas.

## Não executado

- Treinamento em GPU: não executado.
- Validação cruzada: não executada.
- Busca de hiperparâmetros: não executada.
- Outros datasets: não executados.
- Teste estatístico entre as implementações: não executado.

## Licença

O projeto usa a licença MIT já presente no arquivo `LICENSE`.

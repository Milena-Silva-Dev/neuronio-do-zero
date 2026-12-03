# 🧠 Neurônio do Zero

Redes neurais construídas **só com Python e NumPy**, sem PyTorch nem TensorFlow.
O projeto conta uma história: de um único neurônio até uma rede com camadas, mini-batch,
otimizadores, regularização (L2 e dropout) e classificação multiclasse.

> Projeto didático criado durante meu MBA para consolidar o que aprendi em Deep Learning.

![Treinamento](images/treinamento.gif)

## A história

| Passo | O que acontece | Script |
|---|---|---|
| 1 | Um neurônio aprende as portas **AND** e **OR** | `examples/01_neuronio_unico.py` |
| 2 | O mesmo neurônio **falha** no **XOR** | `examples/02_problema_xor.py` |
| 3 | Adicionamos **camadas** e o XOR é resolvido | `examples/03_rede_com_camadas.py` |
| 4 | Caso mais realista: dataset das *luas* | `examples/04_caso_real_moons.py` |
| 5 | Por que a ativação precisa ser **não linear** | `examples/05_ativacao_linear.py` |
| 6 | Experimentos: taxa de aprendizado, otimizadores, L2 | `examples/06_experimentos.py` |
| 7 | **Multiclasse**: dígitos escritos à mão com softmax | `examples/07_digitos_softmax.py` |
| 8 | GIF do treinamento | `examples/08_gif_treinamento.py` |
| 9 | **Dropout** contra overfitting | `examples/09_dropout.py` |

Prefere ler em formato de notebook? Veja a pasta [`notebooks/`](notebooks/), com a mesma jornada
explicada passo a passo e com os resultados já executados.

### 1. Um neurônio resolve AND e OR
![AND e OR](images/01_and_or.png)

Um neurônio calcula uma soma ponderada (`z = w·x + b`), passa por uma função de ativação
e traça **uma reta** para separar as classes. Isso basta para AND e OR.

### 2. O limite: o problema do XOR
![XOR falha](images/02_xor_falha.png)

No XOR nenhuma reta separa os 0s dos 1s. O neurônio fica preso em 50% de acurácia
e a loss estagna.

### 3. Camadas resolvem o que um neurônio não resolve
![XOR com MLP](images/03_xor_mlp.png)

Com uma camada oculta (rede 2-4-1) e backpropagation, a rede aprende uma fronteira **não linear**
e acerta 100%.

### 4. Dataset das luas
![Moons](images/04_moons.png)

Sem camada oculta a rede chega a 79% no teste; com camada oculta, 98%.

### 5. Sem não linearidade, camadas não adiantam
![Ativação linear](images/05_ativacao_linear.png)

Mesma rede 2-4-1, mudando só a ativação da camada oculta: com ativação **linear** ela falha no XOR
(50%), com **tanh** acerta (100%). O script também mostra numericamente que duas camadas lineares
equivalem a **uma só** (diferença da ordem de 1e-17).

### 6. Experimentos

**Taxa de aprendizado.** Com `0.01` e `0.1` a loss desce devagar, `1.0` funciona bem,
e `20.0` faz a loss oscilar violentamente (passos grandes demais ultrapassam o mínimo).

![Taxa de aprendizado](images/06a_taxa_aprendizado.png)

**Otimizadores** (mini-batch de 32). Neste problema pequeno, o Momentum escapou de um platô
em que SGD e Adam ficaram parados por mais tempo. Não é uma regra geral: o resultado depende
do problema e dos hiperparâmetros.

![Otimizadores](images/06b_otimizadores.png)

**Regularização L2.** Rede grande, poucos dados e muito ruído: sem L2 a rede decora o treino (100%)
e cai no teste (80,8%); com L2 a fronteira fica mais suave e o teste sobe um pouco (82,5%).

![Regularização](images/06c_regularizacao.png)

### 7. Dígitos escritos à mão (multiclasse)
![Curvas](images/07_digitos_curvas.png)
![Previsões](images/07_digitos_previsoes.png)

Rede 64-32-10 com ReLU, softmax e entropia cruzada, treinada com Adam e mini-batch:
cerca de **97% de acurácia no teste**.

### 9. Dropout
![Dropout](images/09_dropout.png)

No mesmo cenário de overfitting do experimento de L2, desligar aleatoriamente uma fração dos
neurônios durante o treino reduziu a diferença entre treino e teste:

| Dropout | Treino | Teste |
|---|---|---|
| 0,0 | 100,0% | 80,8% |
| 0,3 | 98,8% | 83,3% |
| 0,5 | 92,5% | 85,8% |

O conjunto de teste tem só 120 amostras, então a melhora é um indício, não uma prova.

## O que está implementado do zero

- **Ativações** (`src/activations.py`): sigmoide, tanh, ReLU, softmax, degrau e derivadas
- **Neurônio** (`src/neuron.py`): regra do perceptron e gradiente descendente
- **Camada densa** (`src/layers.py`): forward e backward vetorizados, com dropout
- **MLP** (`src/mlp.py`): backpropagation, mini-batch, L2, dropout, saída binária ou multiclasse
- **Otimizadores** (`src/optimizers.py`): SGD, Momentum e Adam
- **Losses** (`src/losses.py`): MSE, entropia cruzada binária e categórica
- **Gradient checking** (`MLP.checar_gradientes`): valida o backprop comparando com derivadas
  numéricas (diferença relativa ~1e-8, inclusive com softmax)

## Estrutura do projeto

```
neuronio-do-zero/
├── src/          # a biblioteca (neurônio, camadas, MLP, otimizadores...)
├── examples/     # scripts 01 a 09, um por passo da história
├── notebooks/    # os mesmos passos em Jupyter, já executados
├── tests/        # testes automatizados (pytest)
├── images/       # gráficos e GIF usados neste README
└── requirements.txt
```

## Como rodar

```bash
git clone https://github.com/SEU_USUARIO/neuronio-do-zero.git
cd neuronio-do-zero
python -m venv .venv && source .venv/bin/activate   # opcional
pip install -r requirements.txt

python -m examples.01_neuronio_unico
# ... e assim por diante até 09_dropout

pytest                                              # roda os testes
jupyter notebook notebooks/                         # abre os notebooks
```

Uso rápido da biblioteca:

```python
import numpy as np
from src.mlp import MLP
from src.optimizers import Adam

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0], dtype=float)            # XOR

rede = MLP([2, 4, 1], ativacao_oculta="tanh")       # 2 entradas, 4 ocultos, 1 saída
rede.treinar(X, y, otimizador=Adam(0.05), epocas=2000, batch_size=4)
print(rede.prever(X))                               # [0 1 1 0]
```

## O que aprendi

**Por que a função de ativação precisa ser não linear?**
Sem ela, cada camada faz apenas uma conta linear, e várias contas lineares em sequência equivalem
a uma única conta linear. Ou seja, empilhar camadas não traria nenhum ganho, e a rede só conseguiria
traçar retas, como o neurônio sozinho que falhou no XOR. A não linearidade (tanh, ReLU...) é o que
permite à rede aprender fronteiras curvas e problemas mais complexos.

**Como a regra da cadeia gera o backpropagation?**
Ao mudar os pesos e vieses de cada camada, o erro final da rede também muda. A regra da cadeia
mede esse efeito multiplicando as derivadas de cada etapa (peso, soma, ativação, camada seguinte,
até a loss). O backpropagation faz essa multiplicação **de trás para frente**, reaproveitando os
resultados da camada seguinte, e assim descobre quanto cada peso contribuiu para o erro.

**Por que a derivada da sigmoide é `s·(1 − s)`?**
A derivada dá a inclinação da curva naquele ponto (o gradiente). Ela pode ser escrita usando o
**próprio valor de saída** `s`, que já foi calculado no forward pass, então não preciso recalcular
a exponencial. Também aprendi que essa inclinação vale no máximo 0,25 e fica quase nula nas pontas,
o que pode fazer o gradiente "desaparecer" em redes muito profundas.

**O que muda quando aumento neurônios, camadas ou a taxa de aprendizado?**
- *Mais neurônios e camadas:* a rede consegue representar coisas mais complexas e captar mais
  detalhes. O lado ruim é que ela também pode **memorizar** o treino (overfitting), como vi nos
  experimentos de L2 e dropout, além de ficar mais custosa de treinar.
- *Taxa de aprendizado:* com passos pequenos a rede se aproxima do mínimo (onde o gradiente chega
  perto de zero) sem ultrapassá-lo. Com passos grandes demais ela oscila ao redor do mínimo ou até
  diverge, como mostrou o experimento com taxa 20. Por outro lado, passos pequenos demais deixam o
  treino muito lento. Por isso é preciso encontrar um equilíbrio.

## Testes

```bash
pytest
```

A suíte (32 testes) verifica, entre outras coisas: derivadas das ativações contra derivadas
numéricas, **gradient checking** do backprop (binário e softmax), que o MLP resolve o XOR e o
neurônio único não, que cada otimizador reduz a loss, que o L2 encolhe os pesos e que o dropout
só atua no treino.

## Próximos passos

- [x] Mini-batch e embaralhamento dos dados
- [x] Otimizadores (Momentum, Adam)
- [x] Regularização L2
- [x] Classificação multiclasse com softmax (dígitos 8x8)
- [x] GIF animado do treinamento
- [x] Dropout
- [x] Notebooks Jupyter explicativos
- [x] Testes automatizados (pytest)
- [ ] Early stopping e conjunto de validação
- [ ] Batch normalization
- [ ] Comparar com a mesma rede em PyTorch

## Licença

MIT

"""
Passo 9: dropout, outra forma de combater overfitting.

A cada passo de treino, desligamos aleatoriamente uma fração dos neurônios
ocultos. A rede não pode depender de um neurônio específico e acaba aprendendo
representações mais robustas. Na hora de prever, todos os neurônios ficam ligados.

Mesmo cenário do experimento de L2: rede grande, poucos dados, muito ruído.

Rode da raiz do projeto:  python -m examples.09_dropout
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from src.mlp import MLP
from src.optimizers import Adam
from src.plots import fronteira_de_decisao

Xr, yr = make_moons(n_samples=200, noise=0.4, random_state=3)
X_tr, X_te, y_tr, y_te = train_test_split(Xr, yr, test_size=0.6, random_state=3)

fig, eixos = plt.subplots(1, 3, figsize=(15, 4))
for ax, drop in zip(eixos, [0.0, 0.3, 0.5]):
    rede = MLP([2, 64, 64, 1], ativacao_oculta="tanh", seed=0, dropout=drop)
    rede.treinar(X_tr, y_tr, otimizador=Adam(0.01), epocas=800)
    a_tr, a_te = rede.acuracia(X_tr, y_tr), rede.acuracia(X_te, y_te)
    print(f"dropout={drop:<4} | treino {a_tr:.1%} | teste {a_te:.1%}")
    fronteira_de_decisao(rede, X_tr, y_tr, f"dropout = {drop}\ntreino {a_tr:.0%} | teste {a_te:.0%}", ax=ax)
plt.tight_layout()
plt.savefig("images/09_dropout.png", dpi=130)
print("Gráfico salvo em images/09_dropout.png")

"""
Passo 4: caso um pouco mais real, o dataset 'luas' (duas meias-luas entrelaçadas).

O scikit-learn é usado SÓ para gerar os dados e dividir treino/teste.
A rede neural em si é 100% nossa (NumPy).

Também compara diferentes números de neurônios na camada oculta.
Rode da raiz do projeto:  python -m examples.04_caso_real_moons
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from src.mlp import MLP
from src.plots import fronteira_de_decisao

X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

configs = {
    "sem camada oculta": [2, 1],           # equivale a um único neurônio
    "oculta com 4 neurônios": [2, 4, 1],
    "oculta com 16 neurônios": [2, 16, 1],
    "2 ocultas (16 + 8)": [2, 16, 8, 1],
}

fig, eixos = plt.subplots(1, len(configs), figsize=(4.5 * len(configs), 4))
for ax, (nome, arq) in zip(eixos, configs.items()):
    rede = MLP(arq, ativacao_oculta="tanh", seed=0).treinar(X_tr, y_tr, taxa=0.5, epocas=3000)
    acc_tr, acc_te = rede.acuracia(X_tr, y_tr), rede.acuracia(X_te, y_te)
    print(f"{nome:28s} | treino {acc_tr:.1%} | teste {acc_te:.1%}")
    fronteira_de_decisao(rede, X_te, y_te, f"{nome}\nteste: {acc_te:.1%}", ax=ax)

plt.tight_layout()
plt.savefig("images/04_moons.png", dpi=130)
print("Gráfico salvo em images/04_moons.png")

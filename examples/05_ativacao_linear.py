"""
Passo 5: por que a função de ativação precisa ser NÃO LINEAR?

Duas redes idênticas (2-4-1) no XOR, mudando só a ativação da camada oculta:
    - "linear" (sem ativação): falha, mesmo tendo camada oculta
    - "tanh":                  acerta

Depois, provamos algebricamente: uma rede de camadas lineares COLAPSA em
uma única camada.

    Z2 = (X @ W1 + b1) @ W2 + b2
       =  X @ (W1 @ W2) + (b1 @ W2 + b2)      <- é só UMA camada linear!

Rode da raiz do projeto:  python -m examples.05_ativacao_linear
"""
import numpy as np
import matplotlib.pyplot as plt
from src.mlp import MLP
from src.plots import fronteira_de_decisao

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0], dtype=float)

redes = {
    "oculta LINEAR": MLP([2, 4, 1], ativacao_oculta="linear", seed=1),
    "oculta TANH": MLP([2, 4, 1], ativacao_oculta="tanh", seed=1),
}

fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
for ax, (nome, rede) in zip(eixos, redes.items()):
    rede.treinar(X, y, taxa=0.5, epocas=5000)
    acc = rede.acuracia(X, y)
    print(f"XOR | {nome:14s} -> acurácia {acc:.0%}")
    fronteira_de_decisao(rede, X, y, f"{nome} ({acc:.0%})", ax=ax)
plt.tight_layout()
plt.savefig("images/05_ativacao_linear.png", dpi=130)
print("Gráfico salvo em images/05_ativacao_linear.png")

# --- Prova numérica do colapso: 2 camadas lineares == 1 camada linear ----
rede = redes["oculta LINEAR"]
c1, c2 = rede.camadas
z_rede = (X @ c1.W + c1.b) @ c2.W + c2.b            # duas camadas (antes da sigmoide)
W_eq = c1.W @ c2.W                                  # pesos equivalentes
b_eq = c1.b @ c2.W + c2.b
z_unica = X @ W_eq + b_eq                           # uma única camada
print(f"\nDiferença máxima entre 2 camadas lineares e 1 camada equivalente: "
      f"{np.abs(z_rede - z_unica).max():.2e}")

"""
Passo 2: o limite de um neurônio sozinho, o problema do XOR.

XOR = 1 quando as entradas são DIFERENTES. Nenhuma reta separa os 0s dos 1s,
então um único neurônio fica preso em ~50-75% de acurácia, não importa quanto treine.

Rode da raiz do projeto:  python -m examples.02_problema_xor
"""
import numpy as np
import matplotlib.pyplot as plt
from src.neuron import Neuronio
from src.plots import fronteira_de_decisao, curva_de_loss

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0], dtype=float)

n = Neuronio(n_entradas=2).treinar_gradiente(X, y, taxa=1.0, epocas=5000)
acc = np.mean(n.prever(X) == y)
print(f"XOR com 1 neurônio: acurácia = {acc:.0%}  (loss final = {n.historico_loss[-1]:.3f})")

fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
fronteira_de_decisao(n, X, y, titulo=f"1 neurônio no XOR (acurácia {acc:.0%})", ax=eixos[0])
eixos[1].plot(n.historico_loss)
eixos[1].set_title("Loss estagnada: o neurônio não consegue aprender")
eixos[1].set_xlabel("época")
eixos[1].set_ylabel("MSE")
eixos[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/02_xor_falha.png", dpi=130)
print("Gráfico salvo em images/02_xor_falha.png")

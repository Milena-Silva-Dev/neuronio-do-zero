"""
Passo 1: um único neurônio aprendendo as portas lógicas AND e OR.

Ambas são linearmente separáveis: dá para separar os 0s dos 1s com UMA reta.
Rode da raiz do projeto:  python -m examples.01_neuronio_unico
"""
import numpy as np
import matplotlib.pyplot as plt
from src.neuron import Neuronio
from src.plots import fronteira_de_decisao

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
portas = {
    "AND": np.array([0, 0, 0, 1], dtype=float),
    "OR": np.array([0, 1, 1, 1], dtype=float),
}

fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
for ax, (nome, y) in zip(eixos, portas.items()):
    n = Neuronio(n_entradas=2).treinar_perceptron(X, y, taxa=0.1, epocas=50)
    acc = np.mean(n.prever(X) == y)
    print(f"{nome}: pesos={n.w.round(2)}, bias={n.b:.2f}, acurácia={acc:.0%}")
    fronteira_de_decisao(n, X, y, titulo=f"Porta {nome} (acurácia {acc:.0%})", ax=ax)

plt.tight_layout()
plt.savefig("images/01_and_or.png", dpi=130)
print("Gráfico salvo em images/01_and_or.png")

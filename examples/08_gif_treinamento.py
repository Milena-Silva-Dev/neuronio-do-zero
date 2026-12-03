"""
Passo 8: GIF animado mostrando a fronteira de decisão evoluindo durante o treino.

Rode da raiz do projeto:  python -m examples.08_gif_treinamento
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import make_moons
from src.mlp import MLP

X, y = make_moons(n_samples=300, noise=0.2, random_state=1)

# Grade de pontos onde vamos "perguntar" à rede qual é a classe
xx, yy = np.meshgrid(np.linspace(-2, 3, 120), np.linspace(-1.5, 2, 120))
grade = np.c_[xx.ravel(), yy.ravel()]

quadros = []  # (época, mapa de probabilidades, loss)
def capturar(ep, modelo):
    if ep % 10 == 0:
        quadros.append((ep, modelo.prever_proba(grade).reshape(xx.shape),
                        modelo.historico_loss[-1]))

MLP([2, 8, 1], seed=2).treinar(X, y, taxa=0.5, epocas=400, callback=capturar)

fig, ax = plt.subplots(figsize=(5, 4))

def desenhar(i):
    ax.clear()
    ep, zz, loss = quadros[i]
    ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.6, vmin=0, vmax=1)
    ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=18)
    ax.set_title(f"época {ep:3d} | loss {loss:.3f}")
    ax.set_xticks([])
    ax.set_yticks([])

anim = FuncAnimation(fig, desenhar, frames=len(quadros))
anim.save("images/treinamento.gif", writer=PillowWriter(fps=8), dpi=70)
print(f"GIF salvo em images/treinamento.gif ({len(quadros)} quadros)")

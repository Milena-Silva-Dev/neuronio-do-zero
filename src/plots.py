"""Funções auxiliares de visualização (matplotlib)."""
import numpy as np
import matplotlib.pyplot as plt


def fronteira_de_decisao(modelo, X, y, titulo="", ax=None):
    """Pinta o plano 2D com a região que o modelo classifica como 0 ou 1."""
    ax = ax or plt.gca()
    margem = 0.5
    x_min, x_max = X[:, 0].min() - margem, X[:, 0].max() + margem
    y_min, y_max = X[:, 1].min() - margem, X[:, 1].max() + margem
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    grade = np.c_[xx.ravel(), yy.ravel()]
    zz = np.asarray(modelo.prever_proba(grade)).reshape(xx.shape)

    ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.6, vmin=0, vmax=1)
    ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=60)
    ax.set_title(titulo)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def curva_de_loss(historicos, rotulos, titulo="Loss por época", caminho=None):
    plt.figure(figsize=(6, 4))
    for h, r in zip(historicos, rotulos):
        plt.plot(h, label=r)
    plt.xlabel("época")
    plt.ylabel("loss")
    plt.title(titulo)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if caminho:
        plt.savefig(caminho, dpi=130)
    plt.close()

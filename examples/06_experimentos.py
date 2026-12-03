"""
Passo 6: experimentos comparativos (o "laboratório" do projeto).

    (a) taxa de aprendizado: pequena demais, boa, grande demais
    (b) otimizadores: SGD vs Momentum vs Adam (com mini-batch)
    (c) regularização L2: o que acontece com overfitting

Rode da raiz do projeto:  python -m examples.06_experimentos
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from src.mlp import MLP
from src.optimizers import SGD, Momentum, Adam
from src.plots import fronteira_de_decisao

# ====================================================== (a) taxa de aprendizado
X, y = make_moons(n_samples=400, noise=0.25, random_state=0)
plt.figure(figsize=(6.5, 4))
print("(a) Taxa de aprendizado (SGD, 1000 épocas)")
for taxa in [0.01, 0.1, 1.0, 20.0]:
    rede = MLP([2, 8, 1], seed=0).treinar(X, y, taxa=taxa, epocas=1000)
    print(f"    taxa={taxa:<5} | loss final={rede.historico_loss[-1]:.3f} | acurácia={rede.acuracia(X, y):.1%}")
    plt.plot(rede.historico_loss, label=f"taxa = {taxa}")
plt.xlabel("época")
plt.ylabel("loss")
plt.title("Efeito da taxa de aprendizado")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/06a_taxa_aprendizado.png", dpi=130)
plt.close()

# ============================================================ (b) otimizadores
print("\n(b) Otimizadores (mini-batch de 32, 100 épocas)")
otimizadores = {
    "SGD (0.05)": lambda: SGD(0.05),
    "Momentum (0.05)": lambda: Momentum(0.05, 0.9),
    "Adam (0.01)": lambda: Adam(0.01),
}
plt.figure(figsize=(6.5, 4))
for nome, fabrica in otimizadores.items():
    rede = MLP([2, 8, 1], seed=0).treinar(X, y, otimizador=fabrica(), epocas=100, batch_size=32)
    print(f"    {nome:16s} | loss final={rede.historico_loss[-1]:.3f} | acurácia={rede.acuracia(X, y):.1%}")
    plt.plot(rede.historico_loss, label=nome)
plt.xlabel("época")
plt.ylabel("loss")
plt.title("SGD vs Momentum vs Adam")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/06b_otimizadores.png", dpi=130)
plt.close()

# ============================================================ (c) regularização
print("\n(c) Regularização L2 (rede grande, poucos dados e ruído alto)")
Xr, yr = make_moons(n_samples=200, noise=0.4, random_state=3)
X_tr, X_te, y_tr, y_te = train_test_split(Xr, yr, test_size=0.6, random_state=3)

fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
for ax, l2 in zip(eixos, [0.0, 0.05]):
    rede = MLP([2, 64, 64, 1], ativacao_oculta="tanh", seed=0)
    rede.treinar(X_tr, y_tr, otimizador=Adam(0.01), epocas=800, l2=l2)
    a_tr, a_te = rede.acuracia(X_tr, y_tr), rede.acuracia(X_te, y_te)
    print(f"    L2={l2:<5} | treino {a_tr:.1%} | teste {a_te:.1%}")
    fronteira_de_decisao(rede, X_tr, y_tr, f"L2 = {l2}\ntreino {a_tr:.0%} | teste {a_te:.0%}", ax=ax)
plt.tight_layout()
plt.savefig("images/06c_regularizacao.png", dpi=130)
plt.close()
print("\nGráficos salvos em images/06a, 06b e 06c")

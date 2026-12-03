"""
Passo 3: adicionando camadas. Um MLP resolve o XOR.

Compara lado a lado: 1 neurônio (falha) vs. MLP 2-4-1 (acerta).
Também roda o gradient checking para validar o backpropagation.

Rode da raiz do projeto:  python -m examples.03_rede_com_camadas
"""
import numpy as np
import matplotlib.pyplot as plt
from src.neuron import Neuronio
from src.mlp import MLP
from src.plots import fronteira_de_decisao

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0], dtype=float)

# --- Gradient checking: o backprop está certo? -------------------------
rede_teste = MLP([2, 4, 1], seed=1)
erro_rel = rede_teste.checar_gradientes(X, y)
print(f"Gradient checking: maior diferença relativa = {erro_rel:.2e}")
print("  ->", "OK, backprop correto!" if erro_rel < 1e-6 else "ATENÇÃO: algo está errado")

# --- Modelos -----------------------------------------------------------
neuronio = Neuronio(2).treinar_gradiente(X, y, taxa=1.0, epocas=5000)
rede = MLP([2, 4, 1], ativacao_oculta="tanh", seed=1).treinar(X, y, taxa=0.5, epocas=5000)

acc_n = np.mean(neuronio.prever(X) == y)
acc_r = rede.acuracia(X, y)
print(f"XOR | 1 neurônio: {acc_n:.0%}  |  MLP 2-4-1: {acc_r:.0%}")
print("Previsões do MLP:", rede.prever_proba(X).ravel().round(3))

# --- Gráfico comparativo -----------------------------------------------
fig, eixos = plt.subplots(1, 3, figsize=(15, 4))
fronteira_de_decisao(neuronio, X, y, f"1 neurônio ({acc_n:.0%})", ax=eixos[0])
fronteira_de_decisao(rede, X, y, f"MLP 2-4-1 ({acc_r:.0%})", ax=eixos[1])
eixos[2].plot(neuronio.historico_loss, label="1 neurônio (MSE)")
eixos[2].plot(rede.historico_loss, label="MLP (entropia cruzada)")
eixos[2].set_title("Loss por época")
eixos[2].set_xlabel("época")
eixos[2].legend()
eixos[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/03_xor_mlp.png", dpi=130)
print("Gráfico salvo em images/03_xor_mlp.png")

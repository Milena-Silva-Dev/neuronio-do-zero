"""
Passo 7: classificação MULTICLASSE, reconhecendo dígitos escritos à mão (8x8 pixels).

    entrada: 64 pixels  ->  oculta 32 (ReLU)  ->  saída 10 (softmax)

Usa tudo que construímos: ReLU, softmax + entropia cruzada, mini-batch e Adam.
O scikit-learn só fornece os dados e a divisão treino/teste.

Rode da raiz do projeto:  python -m examples.07_digitos_softmax
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from src.mlp import MLP
from src.optimizers import Adam
from src.utils import one_hot

digitos = load_digits()
X = digitos.data / 16.0                       # pixels vão de 0 a 16 -> normaliza para 0..1
y = digitos.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

rede = MLP([64, 32, 10], ativacao_oculta="relu", ativacao_saida="softmax", loss="cce", seed=0)

# Gradient checking também funciona com softmax: confere o backprop num mini-lote
pequena = MLP([64, 8, 10], ativacao_oculta="relu", ativacao_saida="softmax", loss="cce", seed=0)
erro = pequena.checar_gradientes(X_tr[:10], one_hot(y_tr[:10], 10))
print(f"Gradient checking (softmax): diferença relativa máxima = {erro:.2e}")

# Guardamos a acurácia de treino/teste a cada época para plotar depois
acc_treino, acc_teste = [], []
def registrar(ep, modelo):
    acc_treino.append(modelo.acuracia(X_tr, y_tr))
    acc_teste.append(modelo.acuracia(X_te, y_te))

rede.treinar(X_tr, one_hot(y_tr, 10), otimizador=Adam(0.01), epocas=40,
             batch_size=32, callback=registrar)
print(f"Acurácia final | treino {acc_treino[-1]:.1%} | teste {acc_teste[-1]:.1%}")

# ------------------------------------------------------------- gráficos
fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
eixos[0].plot(rede.historico_loss, color="tab:red")
eixos[0].set_title("Loss (entropia cruzada)")
eixos[0].set_xlabel("época")
eixos[0].grid(alpha=0.3)
eixos[1].plot(acc_treino, label="treino")
eixos[1].plot(acc_teste, label="teste")
eixos[1].set_title("Acurácia por época")
eixos[1].set_xlabel("época")
eixos[1].legend()
eixos[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/07_digitos_curvas.png", dpi=130)
plt.close()

previsoes = rede.prever(X_te)
fig, eixos = plt.subplots(2, 8, figsize=(12, 3.6))
for ax, img, real, prev in zip(eixos.ravel(), X_te[:16], y_te[:16], previsoes[:16]):
    ax.imshow(img.reshape(8, 8), cmap="gray_r")
    ax.set_title(f"real {real} | prev {prev}", color="green" if real == prev else "red", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("images/07_digitos_previsoes.png", dpi=130)
plt.close()
print("Gráficos salvos em images/07_digitos_curvas.png e images/07_digitos_previsoes.png")

"""
Funções de perda (loss): medem o quão errada está a previsão.

O treinamento é, no fundo, minimizar a loss ajustando os pesos.
Cada função devolve (valor_da_loss, gradiente_em_relacao_a_saida).
"""
import numpy as np

EPS = 1e-12  # evita log(0)


def mse(y_pred, y_true):
    """Erro quadrático médio: média de (previsto - real)^2.

    dL/dy_pred = 2 * (y_pred - y_true) / N
    """
    n = y_true.shape[0]
    loss = np.mean((y_pred - y_true) ** 2)
    grad = 2.0 * (y_pred - y_true) / n
    return loss, grad


def binary_cross_entropy(y_pred, y_true):
    """Entropia cruzada binária (boa para classificação 0/1 com sigmoide na saída).

    L = -mean( y*log(p) + (1-y)*log(1-p) )
    dL/dp = (p - y) / (p * (1 - p)) / N
    """
    n = y_true.shape[0]
    p = np.clip(y_pred, EPS, 1 - EPS)
    loss = -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))
    grad = (p - y_true) / (p * (1 - p)) / n
    return loss, grad


def categorical_cross_entropy(y_pred, y_true):
    """Entropia cruzada multiclasse (softmax na saída, y_true em one-hot).

    L = -mean( soma_k y_k * log(p_k) )

    ATENÇÃO: diferente das outras losses, aqui o gradiente devolvido é em
    relação a Z (antes da softmax), não a p. A combinação softmax + entropia
    cruzada tem uma derivada belíssima:

        dL/dZ = (p - y) / N

    (a Jacobiana da softmax "se cancela" com a derivada do log).
    """
    n = y_true.shape[0]
    p = np.clip(y_pred, EPS, 1.0)
    loss = -np.mean(np.sum(y_true * np.log(p), axis=1))
    grad_z = (y_pred - y_true) / n
    return loss, grad_z


LOSSES = {
    "mse": mse,
    "bce": binary_cross_entropy,
    "cce": categorical_cross_entropy,
}

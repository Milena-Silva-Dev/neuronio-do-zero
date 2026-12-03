"""
Funções de ativação e suas derivadas.

Por que precisamos delas?
Sem uma função de ativação NÃO-LINEAR, empilhar camadas não serve para nada:
a composição de funções lineares continua sendo linear. É a não-linearidade
que permite à rede aprender fronteiras de decisão curvas (como no XOR).

Convenção usada aqui: cada função de derivada recebe a SAÍDA da ativação
(a = f(z)) e não o z. Isso é conveniente no backprop, pois já guardamos 'a'
durante o forward pass.
"""
import numpy as np


# ---------------------------------------------------------------- degrau
def degrau(z):
    """Função degrau (a do perceptron clássico): 1 se z >= 0, senão 0.
    Não é derivável em z=0 e tem derivada 0 nos demais pontos, por isso
    NÃO serve para o gradiente descendente (usamos a regra do perceptron)."""
    return (z >= 0).astype(float)


# --------------------------------------------------------------- sigmoide
def sigmoid(z):
    """sigmoide(z) = 1 / (1 + e^-z). Comprime qualquer valor em (0, 1)."""
    z = np.clip(z, -500, 500)  # evita overflow no np.exp
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivada(a):
    """Derivada da sigmoide em função da própria saída a = sigmoid(z):

        s'(z) = s(z) * (1 - s(z))

    Dedução rápida: s = (1 + e^-z)^-1  ->  s' = e^-z / (1 + e^-z)^2
    = s * (1 - s). Elegante: não precisa recalcular a exponencial.
    """
    return a * (1.0 - a)


# ------------------------------------------------------------------- tanh
def tanh(z):
    """Tangente hiperbólica: comprime em (-1, 1) e é centrada em zero."""
    return np.tanh(z)


def tanh_derivada(a):
    """tanh'(z) = 1 - tanh(z)^2"""
    return 1.0 - a ** 2


# ------------------------------------------------------------------- ReLU
def relu(z):
    """ReLU(z) = max(0, z). Simples, barata e muito usada em redes profundas."""
    return np.maximum(0.0, z)


def relu_derivada(a):
    """Derivada da ReLU: 1 onde a saída é positiva, 0 caso contrário."""
    return (a > 0).astype(float)


# ---------------------------------------------------------------- linear
def linear(z):
    """Identidade (sem ativação). Útil na saída de problemas de regressão."""
    return z


def linear_derivada(a):
    return np.ones_like(a)


# ---------------------------------------------------------------- softmax
def softmax(z):
    """Transforma cada linha de z em probabilidades que somam 1.

        softmax(z)_i = e^(z_i) / soma_j e^(z_j)

    Usada na saída de problemas MULTICLASSE (ex.: dígitos 0-9).
    Subtraímos o máximo da linha antes do exp para evitar overflow
    (o resultado é matematicamente idêntico).
    """
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# Dicionário para escolher a ativação pelo nome (ex.: "sigmoid").
# A softmax não tem derivada elementwise: sua derivada é uma matriz (Jacobiana).
# Em vez de calculá-la, a loss "cce" já devolve o gradiente em relação a z
# (veja losses.py e layers.py), que fica muito simples: (p - y) / N.
ATIVACOES = {
    "sigmoid": (sigmoid, sigmoid_derivada),
    "tanh": (tanh, tanh_derivada),
    "relu": (relu, relu_derivada),
    "linear": (linear, linear_derivada),
    "softmax": (softmax, None),
}

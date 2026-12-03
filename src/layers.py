"""
Camada densa (fully connected): vários neurônios lado a lado.

Em vez de um vetor de pesos, temos uma MATRIZ W de formato (n_entradas, n_neuronios).
Todas as contas viram multiplicação de matrizes, o que é rápido com NumPy.

Forward:   Z = X @ W + b ;   A = f(Z)
Backward:  recebe dL/dA (gradiente vindo da camada seguinte) e calcula
           dL/dW, dL/db e dL/dX (este último é passado para a camada anterior).
"""
import numpy as np
from .activations import ATIVACOES


class CamadaDensa:
    def __init__(self, n_entradas, n_neuronios, ativacao="sigmoid", rng=None, dropout=0.0):
        rng = rng or np.random.default_rng(0)
        self.rng = rng
        self.dropout = dropout   # fração de neurônios "desligados" a cada passo de treino
        self.mask = None
        self.ativacao_nome = ativacao
        self.f, self.df = ATIVACOES[ativacao]

        # Inicialização: Xavier para sigmoid/tanh, He para ReLU.
        # Serve para os sinais não explodirem nem sumirem entre camadas.
        if ativacao == "relu":
            escala = np.sqrt(2.0 / n_entradas)
        else:
            escala = np.sqrt(1.0 / n_entradas)
        self.W = rng.normal(0, escala, size=(n_entradas, n_neuronios))
        self.b = np.zeros((1, n_neuronios))

        # Guardados no forward para usar no backward
        self.X = None
        self.A = None
        self.dW = None
        self.db = None

    def forward(self, X, treinando=False):
        """
        Dropout (invertido): durante o TREINO, desliga aleatoriamente uma fração
        'dropout' dos neurônios e divide o resto por (1 - dropout). Assim a
        magnitude média da saída não muda, e na hora de PREVER (treinando=False)
        a camada funciona normalmente, sem nenhum ajuste.
        """
        self.X = X
        Z = X @ self.W + self.b
        self.A = self.f(Z)                       # guardamos a ativação SEM dropout
        self.mask = None
        if treinando and self.dropout > 0:
            self.mask = (self.rng.random(self.A.shape) >= self.dropout) / (1.0 - self.dropout)
            return self.A * self.mask            # o que segue pela rede tem dropout
        return self.A

    def backward(self, dA):
        """dA = dL/dA. Devolve dL/dX para a camada anterior."""
        if self.mask is not None:
            dA = dA * self.mask           # neurônios desligados não recebem gradiente
        if self.ativacao_nome == "softmax":
            dZ = dA                       # a loss "cce" já entrega dL/dZ
        else:
            dZ = dA * self.df(self.A)     # regra da cadeia: passa pela ativação
        self.dW = self.X.T @ dZ           # gradiente dos pesos
        self.db = dZ.sum(axis=0, keepdims=True)
        return dZ @ self.W.T              # gradiente para a camada anterior

    def atualizar(self, taxa):
        """Um passo do gradiente descendente."""
        self.W -= taxa * self.dW
        self.b -= taxa * self.db

"""
Neurônio artificial único (perceptron / neurônio sigmoide).

O neurônio faz três coisas:
    1. Soma ponderada:  z = w1*x1 + w2*x2 + ... + b     (produto escalar + bias)
    2. Ativação:        a = f(z)
    3. Aprende:         ajusta w e b para reduzir o erro

Dois jeitos de treinar:
    - "perceptron": regra clássica de Rosenblatt, usa ativação degrau
    - "gradiente":  gradiente descendente com sigmoide (a base do backprop)
"""
import numpy as np
from .activations import degrau, sigmoid


class Neuronio:
    def __init__(self, n_entradas, ativacao="sigmoid", seed=0):
        rng = np.random.default_rng(seed)
        # Pesos pequenos e aleatórios; bias começa em zero
        self.w = rng.normal(0, 0.5, size=n_entradas)
        self.b = 0.0
        self.ativacao = ativacao
        self.historico_loss = []

    # ---------------------------------------------------------- forward
    def somar(self, X):
        """z = X . w + b  (para todas as amostras de uma vez, vetorizado)"""
        return X @ self.w + self.b

    def prever_proba(self, X):
        z = self.somar(X)
        return degrau(z) if self.ativacao == "degrau" else sigmoid(z)

    def prever(self, X):
        """Classe prevista (0 ou 1)."""
        return (self.prever_proba(X) >= 0.5).astype(int)

    # ---------------------------------------------------------- treino
    def treinar_perceptron(self, X, y, taxa=0.1, epocas=50):
        """Regra do perceptron: para cada amostra, corrige só se errou.

            w <- w + taxa * (y - y_pred) * x
            b <- b + taxa * (y - y_pred)

        Converge se (e somente se) os dados forem linearmente separáveis.
        """
        self.ativacao = "degrau"
        self.historico_loss = []
        for _ in range(epocas):
            erros = 0
            for xi, yi in zip(X, y):
                pred = 1.0 if (xi @ self.w + self.b) >= 0 else 0.0
                delta = yi - pred
                if delta != 0:
                    self.w += taxa * delta * xi
                    self.b += taxa * delta
                    erros += 1
            self.historico_loss.append(erros)  # nº de erros na época
        return self

    def treinar_gradiente(self, X, y, taxa=0.5, epocas=2000):
        """Gradiente descendente com sigmoide e MSE.

        Cadeia de derivadas (regra da cadeia):
            L = mean((a - y)^2),   a = sigmoid(z),   z = X.w + b
            dL/dw = mean( 2*(a-y) * a*(1-a) * x )
            dL/db = mean( 2*(a-y) * a*(1-a) )
        """
        self.ativacao = "sigmoid"
        self.historico_loss = []
        n = len(y)
        for _ in range(epocas):
            a = sigmoid(self.somar(X))
            erro = a - y
            self.historico_loss.append(np.mean(erro ** 2))
            delta = 2 * erro * a * (1 - a) / n      # dL/dz por amostra
            self.w -= taxa * (X.T @ delta)          # dL/dw
            self.b -= taxa * delta.sum()            # dL/db
        return self

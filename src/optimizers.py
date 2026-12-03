"""
Otimizadores: decidem COMO usar o gradiente para atualizar os pesos.

O gradiente diz a direção de subida da loss; todos os otimizadores andam no
sentido oposto, mas com estratégias diferentes:

    SGD      -> passo simples proporcional ao gradiente
    Momentum -> acumula uma "velocidade" (como uma bola rolando ladeira abaixo),
                o que suaviza oscilações e acelera em direções consistentes
    Adam     -> Momentum + passo adaptativo por parâmetro (usa a média do
                gradiente e a média do gradiente ao quadrado)
"""
import numpy as np


class _Otimizador:
    """Base: percorre W e b de cada camada e chama _atualizar_param."""

    def __init__(self):
        self.estado = {}  # guarda velocidades/médias por parâmetro
        self.t = 0        # contador de passos (usado pelo Adam)

    def passo(self, camadas):
        self.t += 1
        for i, camada in enumerate(camadas):
            for nome in ("W", "b"):
                param = getattr(camada, nome)
                grad = getattr(camada, "d" + nome)
                self._atualizar_param((i, nome), param, grad)

    def _atualizar_param(self, chave, param, grad):
        raise NotImplementedError


class SGD(_Otimizador):
    """Gradiente descendente puro: w <- w - taxa * grad"""

    def __init__(self, taxa=0.1):
        super().__init__()
        self.taxa = taxa

    def _atualizar_param(self, chave, param, grad):
        param -= self.taxa * grad


class Momentum(_Otimizador):
    """v <- beta * v - taxa * grad ;  w <- w + v"""

    def __init__(self, taxa=0.1, beta=0.9):
        super().__init__()
        self.taxa, self.beta = taxa, beta

    def _atualizar_param(self, chave, param, grad):
        v = self.estado.get(chave, np.zeros_like(param))
        v = self.beta * v - self.taxa * grad
        self.estado[chave] = v
        param += v


class Adam(_Otimizador):
    """
    m <- b1*m + (1-b1)*grad           (média móvel do gradiente)
    v <- b2*v + (1-b2)*grad^2         (média móvel do gradiente ao quadrado)
    m_hat = m / (1 - b1^t),  v_hat = v / (1 - b2^t)   (correção de viés inicial)
    w <- w - taxa * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, taxa=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__()
        self.taxa, self.b1, self.b2, self.eps = taxa, beta1, beta2, eps

    def _atualizar_param(self, chave, param, grad):
        m, v = self.estado.get(chave, (np.zeros_like(param), np.zeros_like(param)))
        m = self.b1 * m + (1 - self.b1) * grad
        v = self.b2 * v + (1 - self.b2) * grad ** 2
        self.estado[chave] = (m, v)
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        param -= self.taxa * m_hat / (np.sqrt(v_hat) + self.eps)

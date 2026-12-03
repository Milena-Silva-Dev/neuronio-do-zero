"""
MLP (Multi-Layer Perceptron): uma pilha de camadas densas.

Exemplo: MLP([2, 4, 1]) -> 2 entradas, 1 camada oculta com 4 neurônios,
1 neurônio de saída.

Fluxo de treinamento (a cada passo):
    1. forward:  X passa por todas as camadas e gera a previsão
    2. loss:     compara previsão com o valor real
    3. backward: o gradiente volta camada por camada (backpropagation)
    4. update:   o otimizador ajusta os pesos

Recursos:
    - mini-batch (batch_size) com embaralhamento a cada época
    - otimizadores SGD / Momentum / Adam
    - regularização L2 e dropout
    - saída binária (sigmoid + "bce") ou multiclasse (softmax + "cce")
"""
import numpy as np
from .layers import CamadaDensa
from .losses import LOSSES
from .optimizers import SGD


class MLP:
    def __init__(self, arquitetura, ativacao_oculta="tanh", ativacao_saida="sigmoid",
                 loss="bce", seed=0, dropout=0.0):
        """dropout: fração de neurônios desligados nas camadas OCULTAS durante o treino."""
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.camadas = []
        for i in range(len(arquitetura) - 1):
            ultima = (i == len(arquitetura) - 2)
            ativ = ativacao_saida if ultima else ativacao_oculta
            self.camadas.append(
                CamadaDensa(arquitetura[i], arquitetura[i + 1], ativ, rng,
                            dropout=0.0 if ultima else dropout)
            )
        self.loss_fn = LOSSES[loss]
        self.historico_loss = []

    # ------------------------------------------------------- forward
    def forward(self, X, treinando=False):
        A = X
        for camada in self.camadas:
            A = camada.forward(A, treinando)
        return A

    # ------------------------------------------------------ backward
    def backward(self, grad):
        for camada in reversed(self.camadas):
            grad = camada.backward(grad)

    # ------------------------------------------------------- treino
    def treinar(self, X, y, taxa=0.5, epocas=5000, verbose=0,
                otimizador=None, batch_size=None, l2=0.0, callback=None):
        """
        taxa       : taxa de aprendizado (ignorada se você passar um 'otimizador')
        otimizador : SGD(), Momentum() ou Adam(); padrão = SGD(taxa)
        batch_size : None = todos os dados de uma vez (batch completo);
                     um número (ex.: 32) = mini-batches embaralhados
        l2         : força da regularização L2 (penaliza pesos grandes)
        callback   : função chamada como callback(epoca, modelo) ao fim de cada época
        """
        y = y.reshape(-1, 1) if y.ndim == 1 else y
        otimizador = otimizador or SGD(taxa)
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        tam = n if batch_size is None else min(batch_size, n)
        self.historico_loss = []

        for ep in range(epocas):
            indices = rng.permutation(n) if tam < n else np.arange(n)
            perdas = []
            for ini in range(0, n, tam):
                idx = indices[ini:ini + tam]
                y_pred = self.forward(X[idx], treinando=True)
                loss, grad = self.loss_fn(y_pred, y[idx])
                self.backward(grad)
                if l2 > 0:
                    # Penalidade L2: loss += 0.5 * l2 * soma(W^2)  ->  dW += l2 * W
                    for c in self.camadas:
                        c.dW += l2 * c.W
                    loss += 0.5 * l2 * sum(np.sum(c.W ** 2) for c in self.camadas)
                otimizador.passo(self.camadas)
                perdas.append(loss)
            self.historico_loss.append(float(np.mean(perdas)))
            if verbose and ep % verbose == 0:
                print(f"época {ep:5d} | loss = {self.historico_loss[-1]:.5f}")
            if callback:
                callback(ep, self)
        return self

    # ----------------------------------------------------- previsão
    def prever_proba(self, X):
        return self.forward(X)

    def prever(self, X):
        """Classe prevista: limiar 0.5 (binário) ou argmax (multiclasse)."""
        P = self.forward(X)
        if P.shape[1] == 1:
            return (P >= 0.5).astype(int).ravel()
        return P.argmax(axis=1)

    def acuracia(self, X, y):
        """y pode ser rótulos inteiros ou one-hot."""
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] > 1:
            y = y.argmax(axis=1)
        return float(np.mean(self.prever(X) == y.ravel()))

    # -------------------------------------------- gradient checking
    def checar_gradientes(self, X, y, epsilon=1e-5):
        """Compara o gradiente do backprop com o gradiente NUMÉRICO:

            dL/dw ≈ ( L(w + eps) - L(w - eps) ) / (2 * eps)

        Se o backprop estiver correto, a diferença relativa fica ~1e-7 ou menos.
        Devolve a maior diferença relativa encontrada.
        """
        y = y.reshape(-1, 1) if y.ndim == 1 else y

        # Gradientes analíticos (do backprop)
        y_pred = self.forward(X)
        _, grad = self.loss_fn(y_pred, y)
        self.backward(grad)

        pior = 0.0
        for camada in self.camadas:
            for param, grad_analitico in ((camada.W, camada.dW), (camada.b, camada.db)):
                it = np.nditer(param, flags=["multi_index"])
                while not it.finished:
                    idx = it.multi_index
                    original = param[idx]

                    param[idx] = original + epsilon
                    loss_mais, _ = self.loss_fn(self.forward(X), y)
                    param[idx] = original - epsilon
                    loss_menos, _ = self.loss_fn(self.forward(X), y)
                    param[idx] = original  # restaura

                    g_num = (loss_mais - loss_menos) / (2 * epsilon)
                    g_ana = grad_analitico[idx]
                    dif = abs(g_num - g_ana) / max(1e-8, abs(g_num) + abs(g_ana))
                    pior = max(pior, dif)
                    it.iternext()
        return pior

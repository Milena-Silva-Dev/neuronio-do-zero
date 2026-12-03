"""Testes do MLP: backprop (gradient checking), treino, otimizadores, L2 e dropout."""
import numpy as np
import pytest
from src.mlp import MLP
from src.optimizers import SGD, Momentum, Adam
from src.utils import one_hot

X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0], dtype=float)


# ------------------------------------------------------ gradient checking
@pytest.mark.parametrize("oculta", ["tanh", "sigmoid", "relu"])
def test_gradient_checking_binario(oculta):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 3))
    y = (rng.random(8) > 0.5).astype(float)
    rede = MLP([3, 5, 4, 1], ativacao_oculta=oculta, seed=1)
    assert rede.checar_gradientes(X, y) < 1e-5


def test_gradient_checking_multiclasse_softmax():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4))
    y = one_hot(rng.integers(0, 3, size=8), 3)
    rede = MLP([4, 6, 3], ativacao_oculta="tanh", ativacao_saida="softmax", loss="cce", seed=1)
    assert rede.checar_gradientes(X, y) < 1e-5


# ------------------------------------------------------------------ treino
def test_mlp_resolve_xor():
    rede = MLP([2, 4, 1], seed=1).treinar(X_XOR, Y_XOR, taxa=0.5, epocas=5000)
    assert rede.acuracia(X_XOR, Y_XOR) == 1.0


def test_ativacao_linear_nao_resolve_xor():
    """Sem não linearidade, camadas não ajudam (colapsam em uma só)."""
    rede = MLP([2, 4, 1], ativacao_oculta="linear", seed=1)
    rede.treinar(X_XOR, Y_XOR, taxa=0.5, epocas=5000)
    assert rede.acuracia(X_XOR, Y_XOR) <= 0.75


def test_loss_diminui_durante_o_treino():
    rede = MLP([2, 4, 1], seed=1).treinar(X_XOR, Y_XOR, taxa=0.5, epocas=500)
    assert rede.historico_loss[-1] < rede.historico_loss[0]


def test_treino_e_reprodutivel_com_mesma_seed():
    a = MLP([2, 4, 1], seed=7).treinar(X_XOR, Y_XOR, taxa=0.5, epocas=200, batch_size=2)
    b = MLP([2, 4, 1], seed=7).treinar(X_XOR, Y_XOR, taxa=0.5, epocas=200, batch_size=2)
    assert np.allclose(a.prever_proba(X_XOR), b.prever_proba(X_XOR))


def test_multiclasse_prever_e_acuracia():
    rng = np.random.default_rng(0)
    centros = np.array([[0, 0], [4, 0], [0, 4]], dtype=float)
    y = np.repeat([0, 1, 2], 30)
    X = centros[y] + rng.normal(scale=0.5, size=(90, 2))
    rede = MLP([2, 8, 3], ativacao_saida="softmax", loss="cce", seed=0)
    rede.treinar(X, one_hot(y, 3), otimizador=Adam(0.05), epocas=100, batch_size=16)
    assert rede.acuracia(X, y) > 0.95
    assert rede.acuracia(X, one_hot(y, 3)) > 0.95      # aceita rótulos one-hot também
    assert np.allclose(rede.prever_proba(X).sum(axis=1), 1.0)


# ------------------------------------------------------------ otimizadores
@pytest.mark.parametrize("otimizador", [SGD(0.5), Momentum(0.1, 0.9), Adam(0.05)])
def test_otimizadores_reduzem_a_loss(otimizador):
    rede = MLP([2, 4, 1], seed=1)
    rede.treinar(X_XOR, Y_XOR, otimizador=otimizador, epocas=300)
    assert rede.historico_loss[-1] < rede.historico_loss[0] * 0.5


def test_sgd_e_o_padrao_quando_nao_passa_otimizador():
    a = MLP([2, 4, 1], seed=3).treinar(X_XOR, Y_XOR, taxa=0.3, epocas=100)
    b = MLP([2, 4, 1], seed=3).treinar(X_XOR, Y_XOR, otimizador=SGD(0.3), epocas=100)
    assert np.allclose(a.prever_proba(X_XOR), b.prever_proba(X_XOR))


# --------------------------------------------------------------------- L2
def test_l2_encolhe_os_pesos():
    def norma(rede):
        return sum(np.sum(c.W ** 2) for c in rede.camadas)
    sem = MLP([2, 16, 1], seed=0).treinar(X_XOR, Y_XOR, otimizador=Adam(0.05), epocas=500)
    com = MLP([2, 16, 1], seed=0).treinar(X_XOR, Y_XOR, otimizador=Adam(0.05), epocas=500, l2=0.1)
    assert norma(com) < norma(sem)


# ---------------------------------------------------------------- dropout
def test_dropout_so_atua_no_treino():
    rede = MLP([2, 32, 1], seed=0, dropout=0.5)
    # Na previsão (treinando=False) o resultado é determinístico
    assert np.allclose(rede.forward(X_XOR), rede.forward(X_XOR))
    # No treino, as máscaras aleatórias mudam a saída entre chamadas
    assert not np.allclose(rede.forward(X_XOR, treinando=True), rede.forward(X_XOR, treinando=True))


def test_dropout_desliga_aproximadamente_a_fracao_pedida():
    rede = MLP([2, 1000, 1], seed=0, dropout=0.3)
    rede.forward(X_XOR, treinando=True)
    mascara = rede.camadas[0].mask
    assert np.mean(mascara == 0) == pytest.approx(0.3, abs=0.05)
    # Dropout "invertido": os neurônios mantidos são escalados por 1/(1-p)
    assert mascara.max() == pytest.approx(1 / 0.7)


def test_dropout_nao_afeta_camada_de_saida():
    rede = MLP([2, 8, 1], dropout=0.5)
    assert rede.camadas[-1].dropout == 0.0


def test_gradient_checking_continua_valido_com_dropout_configurado():
    """O gradient checking roda em modo de avaliação (sem máscara)."""
    rede = MLP([2, 6, 1], seed=1, dropout=0.4)
    assert rede.checar_gradientes(X_XOR, Y_XOR) < 1e-5

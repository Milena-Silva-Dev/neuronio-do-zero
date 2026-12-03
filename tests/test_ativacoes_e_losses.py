"""Testes das ativações, losses e utilidades."""
import numpy as np
import pytest
from src.activations import sigmoid, sigmoid_derivada, tanh, tanh_derivada, relu, relu_derivada, softmax
from src.losses import mse, binary_cross_entropy, categorical_cross_entropy
from src.utils import one_hot


@pytest.mark.parametrize("f, df", [
    (sigmoid, sigmoid_derivada),
    (tanh, tanh_derivada),
    (relu, relu_derivada),
])
def test_derivada_bate_com_derivada_numerica(f, df):
    """A derivada analítica (função da saída a = f(z)) deve bater com a numérica."""
    z = np.array([-2.0, -0.7, 0.3, 1.5, 3.0])  # evita z=0 (ponto de quebra da ReLU)
    eps = 1e-6
    numerica = (f(z + eps) - f(z - eps)) / (2 * eps)
    analitica = df(f(z))
    assert np.allclose(numerica, analitica, atol=1e-6)


def test_sigmoid_derivada_formula():
    s = sigmoid(np.array([0.0]))
    assert s[0] == pytest.approx(0.5)
    assert sigmoid_derivada(s)[0] == pytest.approx(0.25)  # inclinação máxima


def test_sigmoid_nao_estoura_com_valores_extremos():
    r = sigmoid(np.array([-1e4, 1e4]))
    assert np.all(np.isfinite(r))
    assert r[0] == pytest.approx(0.0, abs=1e-12) and r[1] == pytest.approx(1.0)


def test_softmax_soma_um_e_e_estavel():
    z = np.array([[1.0, 2.0, 3.0], [1000.0, 1001.0, 1002.0]])  # 2ª linha causaria overflow
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(np.isfinite(p))
    assert np.allclose(p[0], p[1])  # softmax não muda se somarmos uma constante


def test_one_hot():
    r = one_hot([0, 2, 1], 3)
    assert r.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]


def test_mse_zero_quando_previsao_perfeita():
    y = np.array([[0.0], [1.0]])
    loss, grad = mse(y, y)
    assert loss == 0.0 and np.all(grad == 0.0)


def test_bce_penaliza_mais_o_erro_confiante():
    y = np.array([[1.0]])
    loss_bom, _ = binary_cross_entropy(np.array([[0.9]]), y)
    loss_ruim, _ = binary_cross_entropy(np.array([[0.1]]), y)
    assert loss_ruim > loss_bom


def test_cce_gradiente_e_p_menos_y():
    p = np.array([[0.7, 0.2, 0.1]])
    y = np.array([[1.0, 0.0, 0.0]])
    _, grad = categorical_cross_entropy(p, y)
    assert np.allclose(grad, (p - y) / 1)

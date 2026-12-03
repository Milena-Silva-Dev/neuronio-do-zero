"""Testes do neurônio único: aprende o que é linearmente separável e falha no XOR."""
import numpy as np
from src.neuron import Neuronio

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
AND = np.array([0, 0, 0, 1], dtype=float)
OR = np.array([0, 1, 1, 1], dtype=float)
XOR = np.array([0, 1, 1, 0], dtype=float)


def test_perceptron_aprende_and_e_or():
    for y in (AND, OR):
        n = Neuronio(2).treinar_perceptron(X, y, taxa=0.1, epocas=50)
        assert np.array_equal(n.prever(X), y)


def test_perceptron_converge_para_zero_erros_em_dados_separaveis():
    n = Neuronio(2).treinar_perceptron(X, AND, taxa=0.1, epocas=50)
    assert n.historico_loss[-1] == 0  # nenhuma correção na última época


def test_gradiente_aprende_and():
    n = Neuronio(2).treinar_gradiente(X, AND, taxa=1.0, epocas=3000)
    assert np.array_equal(n.prever(X), AND)


def test_neuronio_unico_nao_resolve_xor():
    n = Neuronio(2).treinar_gradiente(X, XOR, taxa=1.0, epocas=5000)
    acuracia = np.mean(n.prever(X) == XOR)
    assert acuracia <= 0.75  # uma reta acerta no máximo 3 dos 4 pontos

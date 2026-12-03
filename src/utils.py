"""Utilidades pequenas."""
import numpy as np


def one_hot(y, n_classes):
    """Converte rótulos inteiros [0, 2, 1] em vetores one-hot.

        2 (com 3 classes) -> [0, 0, 1]
    """
    y = np.asarray(y, dtype=int)
    saida = np.zeros((len(y), n_classes))
    saida[np.arange(len(y)), y] = 1.0
    return saida

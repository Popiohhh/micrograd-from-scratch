"""Tests de nn.py. Lancer avec : pytest"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import Neuron, Layer, MLP


def test_nombre_de_parametres():
    # 3*4+4  +  4*4+4  +  4*1+1  = 41
    assert len(MLP(3, [4, 4, 1]).parameters()) == 41


def test_sortie_couche():
    out = Layer(2, 3)([1.0, -1.0])
    assert len(out) == 3


def test_zero_grad():
    model = MLP(2, [3, 1])
    model([1.0, 2.0]).backward()
    model.zero_grad()
    assert all(p.grad == 0.0 for p in model.parameters())

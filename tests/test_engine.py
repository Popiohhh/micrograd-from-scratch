"""Compare les gradients de notre Value à ceux de PyTorch. Lancer avec : pytest"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import torch
from engine import Value

TOL = 1e-6


def close(a, b):
    return abs(a - b) < TOL


def test_addition():
    a, b = Value(2.0), Value(-3.0)
    c = a + b
    c.backward()
    assert close(c.data, -1.0)
    assert close(a.grad, 1.0) and close(b.grad, 1.0)


def test_multiplication():
    a, b = Value(2.0), Value(-3.0)
    c = a * b
    c.backward()
    assert close(c.data, -6.0)
    assert close(a.grad, -3.0) and close(b.grad, 2.0)


def test_noeud_reutilise():
    """Le bug du += : a sert deux fois, son gradient doit valoir 2."""
    a = Value(3.0)
    b = a + a
    b.backward()
    assert close(a.grad, 2.0)


def test_puissance():
    a = Value(3.0)
    b = a ** 2
    b.backward()
    assert close(b.data, 9.0)
    assert close(a.grad, 6.0)


def test_tanh():
    a = Value(0.5)
    b = a.tanh()
    b.backward()
    assert close(b.data, math.tanh(0.5))
    assert close(a.grad, 1 - math.tanh(0.5) ** 2)


def test_neurone_video():
    """Le neurone de la vidéo, comparé à PyTorch."""
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    b = Value(6.8813735870195432)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()

    tx1 = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
    tx2 = torch.tensor([0.0], dtype=torch.double, requires_grad=True)
    tw1 = torch.tensor([-3.0], dtype=torch.double, requires_grad=True)
    tw2 = torch.tensor([1.0], dtype=torch.double, requires_grad=True)
    tb = torch.tensor([6.8813735870195432], dtype=torch.double, requires_grad=True)
    to = torch.tanh(tx1 * tw1 + tx2 * tw2 + tb)
    to.backward()

    assert close(o.data, to.item())
    for ours, theirs in [(x1, tx1), (x2, tx2), (w1, tw1), (w2, tw2), (b, tb)]:
        assert close(ours.grad, theirs.grad.item())


def test_expression_complexe():
    """Une expression qui utilise toutes les opérations, comparée à PyTorch."""
    a, b = Value(-4.0), Value(2.0)
    c = a + b
    d = a * b + b ** 3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + (b + a).tanh()
    e = c - d
    f = e ** 2
    g = f / 2.0
    g = g + 10.0 / f
    g.backward()

    ta = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
    tb = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
    tc = ta + tb
    td = ta * tb + tb ** 3
    tc = tc + tc + 1
    tc = tc + 1 + tc + (-ta)
    td = td + td * 2 + torch.tanh(tb + ta)
    te = tc - td
    tf = te ** 2
    tg = tf / 2.0
    tg = tg + 10.0 / tf
    tg.backward()

    assert close(g.data, tg.item())
    assert close(a.grad, ta.grad.item())
    assert close(b.grad, tb.grad.item())

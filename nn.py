"""Réseau de neurones construit sur Value : Neuron, Layer, MLP."""
import random
from engine import Value


class Module:
    """Classe de base : ce que tous les blocs du réseau savent faire."""

    def parameters(self):
        """Liste de tous les poids et biais (redéfinie dans chaque sous-classe)."""
        return []

    def zero_grad(self):
        """Remet tous les gradients à zéro avant une nouvelle rétropropagation."""
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    """Un neurone : sortie = relu(w1*x1 + w2*x2 + ... + b), ou linéaire si nonlin=False."""

    def __init__(self, nin, nonlin=True):
        # nin poids et 1 biais, tirés au hasard entre -1 et 1 (casse la symétrie)
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        self.nonlin = nonlin  # False pour un neurone de sortie purement linéaire

    def __call__(self, x):
        # somme pondérée : zip associe chaque poids à son entrée, on part du biais
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linéaire'}Neuron({len(self.w)})"


class Layer(Module):
    """Une couche : nout neurones qui reçoivent tous les mêmes nin entrées."""

    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer[{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """Perceptron multicouche : des couches enchaînées.

    Exemple : MLP(2, [8, 8, 1]) = 2 entrées -> 8 neurones -> 8 neurones -> 1 sortie.
    """

    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        # toutes les couches ont une activation, sauf la dernière (sortie linéaire) :
        # sinon, avec ReLU, la sortie ne pourrait jamais être négative
        self.layers = [
            Layer(sizes[i], sizes[i + 1], nonlin=(i != len(nouts) - 1))
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)  # la sortie d'une couche devient l'entrée de la suivante
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"

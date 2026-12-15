"""Moteur d'autograd scalaire : une Value = un nombre + son gradient + son historique."""
from math import tanh


class Value:
    """Stocke un nombre (data), son gradient dL/d(self) (grad) et les nœuds dont il vient."""

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None   # règle locale, remplacée par l'opération qui crée le nœud
        self._prev = set(_children)     # parents dans le graphe
        self._op = _op                  # étiquette, pour l'affichage uniquement

    # ------------------------------------------------------------------
    # LE CŒUR : à écrire toi-même, sans regarder la vidéo
    # ------------------------------------------------------------------

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        # TODO 1 : créer le nœud résultat `out` (valeur, parents, étiquette '+')
        out = Value(self.data + other.data, (self,other),'+')
        # TODO 2 : écrire sa fonction _backward (dérivée locale de l'addition)
        def _backward() :
            self.grad += out.grad * 1
            other.grad += out.grad * 1
        out._backward = _backward
        # TODO 3 : ranger la fonction dans out, puis renvoyer out
        return(out)

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        # TODO : même chose pour la multiplication (étiquette '*')
        out = Value(self.data * other.data,(self,other),'*')
        
        def _backward() :
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data
        out._backward = _backward
        return(out)
        

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "seulement des puissances par un nombre fixe"
        # TODO : out = self ** n ; dérivée locale : n * self^(n-1) (étiquette f'**{n}')
        
        out = Value(self.data ** n,(self,),f'**{n}')
        def _backward() :
            self.grad += out.grad * (n*(self.data)**(n-1))
            
        out._backward = _backward
        return(out)
            
        

    def tanh(self):
        # TODO : out = tanh(self) avec tanh (module math) ; dérivée locale : 1 - out²
        out = Value(tanh(self.data),(self,),'tanh')
        
        def _backward() :
            self.grad += out.grad * (1-(out.data)**2)
        
        out._backward = _backward
        return(out)
    
    
    def relu(self) :
        
        out = Value(max(0,self.data),(self,),'ReLu')
        
        def _backward() :
            if out.data > 0 :
                self.grad += out.grad * 1
            if out.data <= 0 :
                self.grad += out.grad * 0
        out._backward = _backward
        return(out)
            
        
        

    def backward(self):

        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:          # si on n'a pas encore traité ce nœud
                visited.add(v)            # on le marque comme vu
                for parent in v._prev:    # on range D'ABORD tous ses parents
                    build_topo(parent)
                topo.append(v)            # PUIS le nœud lui-même

        build_topo(self)

        # 2. Point de départ : dL/dL = 1
        self.grad = 1.0

        # 3. De la sortie vers les entrées, chaque nœud applique sa règle
        for v in reversed(topo):
            v._backward()

    # ------------------------------------------------------------------
    # Opérations « gratuites » : déjà écrites, elles réutilisent le cœur
    # ------------------------------------------------------------------

    def __neg__(self):            # -a
        return self * -1

    def __sub__(self, other):     # a - b
        return self + (-other)

    def __truediv__(self, other): # a / b
        return self * other ** -1

    def __radd__(self, other):    # 2 + a
        return self + other

    def __rsub__(self, other):    # 2 - a
        return other + (-self)

    def __rmul__(self, other):    # 2 * a
        return self * other

    def __rtruediv__(self, other):  # 2 / a
        return other * self ** -1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

# micrograd-from-scratch

Un moteur de **différentiation automatique (autograd)** et un petit **réseau de neurones** codés de zéro en Python pur, sans bibliothèque de deep learning. Les gradients sont validés contre PyTorch (10 tests), et le réseau atteint **100 % de bonnes prédictions** sur le jeu de données `make_moons`.

<p align="center">
  <img src="images/frontiere_decision.png" width="45%" alt="Frontière de décision apprise">
  <img src="images/courbe_apprentissage.png" width="45%" alt="Courbe d'apprentissage">
</p>

## Le problème

`loss.backward()` dans PyTorch calcule en une ligne les gradients de millions de paramètres. Ce projet reconstruit ce mécanisme à petite échelle pour comprendre ce qui se passe à l'intérieur : le graphe de calcul, la rétropropagation (backpropagation) et la descente de gradient (gradient descent).

## Comment ça marche

1. **`Value` (engine.py)** : chaque nombre du calcul est un nœud qui retient sa valeur, son gradient, ses parents, et une fonction `_backward` qui applique la dérivée locale de l'opération qui l'a créé (`+`, `*`, `**`, `tanh`, `relu`).
2. **`backward()`** : trie les nœuds dans l'ordre topologique, initialise le gradient de la sortie à 1, puis parcourt le graphe de la sortie vers les entrées. Chaque nœud multiplie son gradient par la dérivée locale et l'**ajoute** à celui de ses parents (règle de dérivation en chaîne). L'addition (`+=`) est indispensable quand un nœud sert plusieurs fois.
3. **`Neuron`, `Layer`, `MLP` (nn.py)** : un perceptron multicouche construit sur `Value`. Couches cachées en ReLU, couche de sortie linéaire.
4. **Entraînement (demo.ipynb)** : perte quadratique moyenne (MSE), remise à zéro des gradients, rétropropagation, puis mise à jour $w \leftarrow w - \eta \, \partial L / \partial w$.

## Résultats

Réseau 2 → 8 → 8 → 1 (105 paramètres), 100 points du jeu de données `make_moons` de scikit-learn.

| Configuration | Époques | Perte finale (MSE) | Précision |
| --- | --- | --- | --- |
| tanh, $\eta = 0{,}1$ | 100 | 0,015 | 100 % |
| ReLU + sortie linéaire, $\eta = 0{,}1$ | 100 | 0,092 | 100 % |
| $\eta = 0{,}5$ | 500 | 0,0009 | 100 % |
| $\eta = 2$ (pas trop grands) | 100 | 0,47 | 88 % |
| bruit 0,4 (croissants qui se chevauchent) | 300 | 0,35 | 88 % |

Ce que montrent les expériences :
- un **taux d'apprentissage trop grand** fait sauter la descente par-dessus le minimum : la perte stagne haut ;
- avec beaucoup de **bruit**, les deux classes se chevauchent : 100 % ne serait atteignable qu'en apprenant le bruit par cœur (surapprentissage) ;
- avec ReLU, le **dernier neurone doit rester linéaire**, sinon le réseau ne peut jamais prédire de valeur négative.

## Lancer le projet

```bash
pip install -r requirements-dev.txt   # démo + tests
python -m pytest -v                   # 10 tests : gradients comparés à PyTorch
jupyter notebook demo.ipynb
```

## Sécurité et dépendances

Dans certains secteurs (défense, aéronautique, systèmes critiques), chaque bibliothèque externe est un risque : une dépendance compromise ou une mise à jour malveillante peut exécuter du code sur la machine (attaque de la chaîne d'approvisionnement, *supply chain attack*). Le projet applique donc quatre règles.

**1. Le moteur n'a aucune dépendance externe.**
`engine.py` et `nn.py` n'utilisent que la bibliothèque standard de Python :

| Fichier | Import | Utilisation |
| --- | --- | --- |
| `engine.py` | `from math import tanh` | activation tanh |
| `nn.py` | `from random import uniform` | initialisation aléatoire des poids |

C'est la partie qui serait portée sur une cible embarquée : elle ne dépend d'aucun code tiers.

**2. Chaque dépendance externe a un rôle précis et limité.**

| Bibliothèque | Utilisée dans | Rôle | Fonctions importées |
| --- | --- | --- | --- |
| NumPy | démo | grille de points pour tracer la frontière | `array`, `arange`, `meshgrid` |
| Matplotlib | démo | graphiques | `figure`, `scatter`, `title`, `show`, `subplots`, `contourf`, `savefig` |
| scikit-learn | démo | génération du jeu de données | `make_moons` |
| Jupyter (notebook, ipykernel) | démo | exécution du notebook | — |
| pytest | tests | lancement des tests | — |
| PyTorch | tests uniquement | référence pour vérifier les gradients | `tensor`, `double`, `tanh` |

**3. Les imports sont explicites.**
Chaque fichier importe nommément les fonctions qu'il utilise (`from numpy import array, arange, meshgrid`) plutôt qu'un module entier (`import numpy as np`). On voit ainsi d'un coup d'œil, en tête de fichier, tout ce qui vient de l'extérieur, ce qui facilite la relecture et l'audit du code. Limite à connaître : Python charge quand même toute la bibliothèque à l'import ; c'est le nombre de dépendances, pas la forme de l'import, qui réduit la surface d'attaque.

**4. Les versions sont figées et séparées par usage.**
- `requirements.txt` (démo) et `requirements-dev.txt` (démo + tests) fixent chaque version exacte avec `==`. Une nouvelle version, éventuellement compromise, n'est jamais installée sans décision explicite, et les résultats restent reproductibles.
- PyTorch, la dépendance la plus lourde, n'est installé que pour les tests : il n'est pas nécessaire pour utiliser le moteur ou la démo.
- Le projet s'installe dans un environnement virtuel (`.venv`), isolé du reste du système.

**Pistes non mises en place** : vérification des empreintes des paquets (`pip install --require-hashes`) et audit automatique des vulnérabilités connues (`pip-audit`).

## Structure

```
engine.py            classe Value : opérations et rétropropagation
nn.py                Neuron, Layer, MLP
tests/test_engine.py gradients comparés à PyTorch
tests/test_nn.py     nombre de paramètres, couches, zero_grad
demo.ipynb           entraînement sur make_moons et expériences
```

## Ce que j'ai appris

- La différence entre **dérivée locale** et **gradient** : un gradient, c'est la dérivée locale multipliée par le gradient qui arrive d'en haut.
- Pourquoi le **tri topologique** est nécessaire : un nœud ne doit transmettre son gradient qu'une fois qu'il est complet.
- Pourquoi on **accumule** les gradients (`+=`), et donc pourquoi il faut les remettre à zéro à chaque époque.
- Le rôle du **taux d'apprentissage**, et pourquoi une couche de sortie ReLU empêche d'apprendre des cibles négatives.
- Que l'apprentissage ne modifie que les **poids** : les opérations du réseau sont fixées par l'architecture.

## Limites

- Calcul nombre par nombre en Python : environ 0,2 s par époque pour 105 paramètres. PyTorch fait la même chose sur des tableaux entiers (tenseurs), et sur carte graphique.
- La précision est mesurée sur les points d'entraînement uniquement, sans jeu de test séparé.

## Crédits

- Inspiré de [micrograd](https://github.com/karpathy/micrograd) et de la vidéo *The spelled-out intro to neural networks and backpropagation* d'Andrej Karpathy (licence MIT).
- Le cœur d'`engine.py` (opérations et leurs dérivées) a été écrit par moi après la vidéo. `nn.py`, la boucle d'entraînement et les tests ont été écrits avec l'aide d'un assistant IA (Claude), puis relus et compris.

"""Chapitre 12 : dérivés et couverture.

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib scikit-learn
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def call(S, K=100, r=0.05, v=0.2, T=1):
    d1 = (np.log(S / K) + (r + v**2 / 2) * T) / (v * np.sqrt(T))
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - v * np.sqrt(T)), norm.cdf(d1)


def swap_receveur(choc=0.0, fixe=None, nominal=1000):
    """Swap annuel 3 ans (millions) : reçoit le fixe, paie le variable."""
    t = np.array([1, 2, 3])
    P = (1 + np.array([0.04, 0.045, 0.05]) + choc) ** -t
    pair = (1 - P[-1]) / P.sum()
    valeur = 0 if fixe is None else nominal * (fixe * P.sum() - (1 - P[-1]))
    return pair, valeur


def pnl_couverture(S1):
    """Vente de 1000 calls couverte par 1000 * delta actions (variation instantanée)."""
    c0, delta = call(100)
    return 1000 * delta * (S1 - 100) - 1000 * (call(S1)[0] - c0)


def resultats():
    pair = swap_receveur()[0]
    return {"forward": 10000 * np.exp(0.025), "delta": call(100)[1], "pnl_105": pnl_couverture(105),
            "delta_105": call(105)[1], "taux_swap": 100 * pair, "swap_choc": swap_receveur(0.01, pair)[1]}


def graphique(i):
    if i == 0:
        S = np.linspace(85, 115, 31)
        return "cours après variation", "résultat (FCFA)", [(S, pnl_couverture(S), "portefeuille couvert")], "La couverture en delta perd dans les deux sens : le vendeur d'options est exposé au gamma."
    c = np.linspace(-0.02, 0.02, 21)
    pair = swap_receveur()[0]
    return "choc de taux (points de base)", "valeur (millions)", [(10000 * c, [swap_receveur(x, pair)[1] for x in c], "swap receveur")], "Le swap receveur gagne quand les taux baissent, ce qui peut compenser la hausse de valeur des engagements."


def main():
    for nom, v in resultats().items():
        print(f"{nom:12s} {v:.4f}")
    for i in range(2):
        xl, yl, traits, texte = graphique(i)
        plt.figure(figsize=(7, 4))
        for x, y, nom in traits:
            plt.plot(x, y, label=nom)
        plt.xlabel(xl); plt.ylabel(yl); plt.legend()
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
        plt.savefig(f"exercice_{i + 1}.png", dpi=150)
        plt.close()
        print(f"Exercice {i + 1} : {texte}")


if __name__ == "__main__":
    main()

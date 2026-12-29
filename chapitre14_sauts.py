"""Chapitre 14 : volatilité stochastique et sauts.

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib scikit-learn
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from math import factorial

from scipy.optimize import brentq
from scipy.stats import norm


def bs(S, K, r, v, T):
    d1 = (np.log(S / K) + (r + v**2 / 2) * T) / (v * np.sqrt(T))
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - v * np.sqrt(T))


def merton(K, S=100, r=0.05, v=0.2, T=1, lam=0.5, m=-0.1, d=0.15):
    k = np.exp(m + d**2 / 2) - 1
    lp = lam * (1 + k)
    return sum(np.exp(-lp * T) * (lp * T) ** n / factorial(n)
               * bs(S, K, r - lam * k + n * np.log(1 + k) / T, np.sqrt(v**2 + n * d**2 / T), T)
               for n in range(40))


def vol_implicite(K):
    return brentq(lambda v: bs(100, K, 0.05, v, 1) - merton(K), 0.01, 2)


def charges(n=100_000, graine=14):
    """Charge annuelle : Poisson(10) sinistres de coût log-normal (moyenne 5, écart-type 8)."""
    g = np.random.default_rng(graine)
    s2 = np.log(1 + (8 / 5) ** 2)
    N = g.poisson(10, n)
    X = g.lognormal(np.log(5) - s2 / 2, np.sqrt(s2), N.sum())
    return np.bincount(np.repeat(np.arange(n), N), weights=X, minlength=n)


def resultats():
    S = charges()
    return {"call_bs": bs(100, 100, 0.05, 0.2, 1), "call_merton": merton(100), "vi_80": 100 * vol_implicite(80),
            "vi_100": 100 * vol_implicite(100), "vi_120": 100 * vol_implicite(120),
            "p_100": float((S > 100).mean()), "q995": float(np.quantile(S, 0.995))}


def graphique(i):
    if i == 0:
        K = np.arange(70, 131, 5)
        return "prix d'exercice", "volatilité implicite (%)", [(K, [100 * vol_implicite(k) for k in K], "Merton")], "Les sauts à la baisse rendent les options à prix d'exercice bas plus chères : la volatilité implicite n'est pas constante."
    h, b = np.histogram(charges(), bins=40, range=(0, 200), density=True)
    return "charge annuelle (millions)", "densité", [((b[:-1] + b[1:]) / 2, h, "simulation")], "La charge a une longue queue à droite : la moyenne ne suffit pas à fixer le capital."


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

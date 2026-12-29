"""Chapitre 8 : modèle binomial, Black-Scholes et grecques (finance et assurance).

Auteur : KABLAN EZEKIEL   Paramètres fictifs, sans dividende.
Installation : pip install numpy scipy matplotlib
"""
import textwrap
from math import comb

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def binomial(S, K, u, d, r, n, put=False):
    q = (1 + r - d) / (u - d)
    signe = -1 if put else 1
    prix = sum(comb(n, j) * q**j * (1 - q) ** (n - j) * max(signe * (S * u**j * d ** (n - j) - K), 0)
               for j in range(n + 1)) / (1 + r) ** n
    return q, prix


def black_scholes(S, K, r, sigma, T, put=False):
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    s = -1 if put else 1
    prix = s * (S * norm.cdf(s * d1) - K * np.exp(-r * T) * norm.cdf(s * d2))
    return dict(
        prix=prix, d1=d1, d2=d2,
        delta=norm.cdf(d1) - (1 if put else 0),
        gamma=norm.pdf(d1) / (S * sigma * np.sqrt(T)),
        vega=S * norm.pdf(d1) * np.sqrt(T),
        theta=-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - s * r * K * np.exp(-r * T) * norm.cdf(s * d2),
    )


INTERPRETATIONS = [
    "L'arbre recombine : une hausse puis une baisse donnent le même cours. Seul le noeud le plus haut rend le call gagnant.",
    "La garantie ne coûte que dans les scénarios sous 100 ; le scénario de double baisse pèse le plus.",
    "Le prix du call reste au-dessus de sa valeur à l'échéance ici : l'écart est la valeur temps.",
    "La valeur de la garantie augmente quand le fonds baisse : l'assureur est exposé aux marchés défavorables.",
    "Le delta du call monte de 0 à 1 : la couverture doit être ajustée quand le cours varie.",
    "Le delta de la garantie est négatif : la couverture consiste à vendre le fonds, surtout quand il baisse.",
]
S_GRILLE = np.linspace(50, 150, 51)


def series(i):
    """Retourne (axe x, axe y, liste de (x, y, style)) pour l'exercice i."""
    if i < 2:
        traits = [([n, n + 1], [100 * 1.2**j * 0.8 ** (n - j), 100 * 1.2 ** (j + h) * 0.8 ** (n - j + 1 - h)], "arbre")
                  for n in range(2) for j in range(n + 1) for h in (0, 1)]
        return "période", "cours", traits
    if i == 2:
        return "cours", "valeur", [(S_GRILLE, black_scholes(S_GRILLE, 100, 0.05, 0.2, 1)["prix"], "modele"),
                                   (S_GRILLE, np.maximum(S_GRILLE - 100, 0), "echeance")]
    if i == 3:
        return "valeur du fonds", "garantie", [
            (S_GRILLE, black_scholes(S_GRILLE, 100, 0.05, 0.15, 5, True)["prix"], "modele"),
            (S_GRILLE, np.maximum(100 - S_GRILLE, 0), "echeance")]
    args = (100, 0.05, 0.2, 1, False) if i == 4 else (100, 0.05, 0.15, 5, True)
    return "cours", "delta", [(S_GRILLE, black_scholes(S_GRILLE, *args)["delta"], "modele")]


def main():
    print("Binomial call :", binomial(100, 100, 1.2, 0.8, 0.05, 2))
    print("Binomial put  :", binomial(100, 100, 1.2, 0.8, 0.05, 2, True))
    for nom, args in (("Call", (100, 100, 0.05, 0.2, 1)), ("Garantie", (100, 100, 0.05, 0.15, 5, True))):
        print(nom, {k: round(float(v), 4) for k, v in black_scholes(*args).items()})
    for i, texte in enumerate(INTERPRETATIONS):
        x_nom, y_nom, traits = series(i)
        plt.figure(figsize=(7, 4))
        for x, y, style in traits:
            plt.plot(x, y, "o-" if style == "arbre" else ("--" if style == "echeance" else "-"), color="navy")
        plt.xlabel(x_nom); plt.ylabel(y_nom); plt.title(f"Exercice {i + 1}")
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
        plt.savefig(f"exercice_{i + 1}.png", dpi=150)
        plt.close()
        print(f"Exercice {i + 1} : {texte}")


if __name__ == "__main__":
    main()

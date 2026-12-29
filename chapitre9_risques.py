"""Chapitre 9 : mesures de risque (finance et assurance).

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

PERTES = [12, 15, 18, 20, 22, 25, 27, 30, 32, 35, 38, 40, 45, 50, 55, 60, 70, 85, 120, 200]
VALEURS = [100, 110, 105, 95, 120, 108, 125]
RESERVES = [500, 540, 480, 430, 470, 600, 560]
FONDS = [3, -1, 4, -2, 5, 1, -3, 6, 2, 0, 4, -1]
PRUDENT = [0.8, 0.2, 0.9, 0.3, 1.0, 0.6]
DYNAMIQUE = [3, -2, 4, -1, 3, -1]
RF = 0.4  # taux sans risque mensuel, en %


def var_es_normale(valeur, sigma, niveau=0.99):
    z = norm.ppf(niveau)
    return valeur * sigma * z, valeur * sigma * norm.pdf(z) / (1 - niveau)


def var_es_empirique(pertes, niveau=0.9):
    s = np.sort(pertes)
    k = int(np.ceil(round(niveau * len(s), 8)))
    return float(s[k - 1]), float(s[k:].mean())


def drawdown(v):
    v = np.array(v, float)
    return 100 * (v / np.maximum.accumulate(v) - 1)


def sharpe_sortino(r, rf=RF):
    x = np.array(r, float) - rf
    sharpe = x.mean() / np.std(r, ddof=1)
    baisse = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    return float(sharpe), float(x.mean() / baisse)


def resultats():
    v, e = var_es_normale(100, 0.015)
    ve, ee = var_es_empirique(PERTES)
    out = {"var99": v, "es99": e, "var90": ve, "es90": ee,
           "mdd_fonds": drawdown(VALEURS).min(), "mdd_reserve": drawdown(RESERVES).min()}
    for nom, r in (("fonds", FONDS), ("prudent", PRUDENT), ("dynamique", DYNAMIQUE)):
        out["sharpe_" + nom], out["sortino_" + nom] = sharpe_sortino(r)
    return out


def graphique(i):
    if i == 0:
        x = np.linspace(-6, 6, 121)
        v = var_es_normale(100, 0.015)[0]
        return "perte (millions FCFA)", "densité", [(x, norm.pdf(x, 0, 1.5), "ligne"), ([v, v], [0, 0.1], "tirets")], "La VaR est un seuil ; l'ES est la perte moyenne dans la queue située à droite du trait."
    if i == 1:
        return "rang", "perte (millions FCFA)", [(np.arange(1, 21), PERTES, "barre")], "Deux pertes extrêmes dominent la queue : l'ES est bien plus élevée que la VaR."
    if i in (2, 3):
        d = drawdown(VALEURS if i == 2 else RESERVES)
        texte = "Le pire recul part d'un sommet : une nouvelle hausse remet le drawdown à zéro." if i == 2 else "Les réserves ont reculé d'environ un cinquième avant de se reconstituer."
        return "période", "drawdown (%)", [(np.arange(len(d)), d, "ligne")], texte
    if i == 4:
        return "mois", "rendement (%)", [(np.arange(1, 13), FONDS, "barre"), ([1, 12], [RF, RF], "tirets")], "Le Sortino dépasse le Sharpe : les hausses comptent dans la volatilité mais pas dans le risque de baisse."
    return "mois", "rendement (%)", [(np.arange(1, 7), PRUDENT, "ligne"), (np.arange(1, 7), DYNAMIQUE, "ligne")], "Le portefeuille régulier a un meilleur ratio malgré une moyenne plus faible ."


def main():
    for nom, v in resultats().items():
        print(f"{nom:14s} {v:.4f}")
    for i in range(6):
        xl, yl, traits, texte = graphique(i)
        plt.figure(figsize=(7, 4))
        for x, y, genre in traits:
            if genre == "barre":
                plt.bar(x, y, color="steelblue")
            else:
                plt.plot(x, y, {"ligne": "-", "tirets": "--", "points": "o"}[genre])
        plt.xlabel(xl); plt.ylabel(yl); plt.title(f"Exercice {i + 1}")
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
        plt.savefig(f"exercice_{i + 1}.png", dpi=150)
        plt.close()
        print(f"Exercice {i + 1} : {texte}")


if __name__ == "__main__":
    main()

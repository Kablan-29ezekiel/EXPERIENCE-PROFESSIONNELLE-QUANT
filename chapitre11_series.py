"""Chapitre 11 : séries temporelles (finance et assurance).

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

SERIE = [1, 3, 2, 4, 3, 5]
SINISTRES = [10, 12, 14, 13, 11, 10, 9, 11]


def acf(y, k):
    x = np.array(y, float) - np.mean(y)
    return float((x[k:] * x[:-k]).sum() / (x**2).sum())


def prevision_ar(c, phi, dernier, h):
    out = []
    for _ in range(h):
        dernier = c + phi * dernier
        out.append(dernier)
    return out


def variances_garch(w, a, b, s2, eps, h):
    premiere = w + a * eps**2 + b * s2
    longue = w / (1 - a - b)
    return [longue + (a + b) ** k * (premiere - longue) for k in range(h)]


def resultats():
    d = prevision_ar(2, 0.5, 6, 2)
    g1 = variances_garch(0.05, 0.1, 0.85, 1, -3, 10)
    g2 = variances_garch(0.2, 0.15, 0.75, 2, 4, 10)
    return {"r1_prix": acf(SERIE, 1), "r1_sin": acf(SINISTRES, 1), "r2_sin": acf(SINISTRES, 2),
            "ar_h1": prevision_ar(0.2, 0.3, 2, 2)[0], "ar_h2": prevision_ar(0.2, 0.3, 2, 2)[1],
            "indice_h1": 200 + d[0], "indice_h2": 200 + sum(d),
            "g1_h1": g1[0], "g1_h5": g1[4], "g2_h1": g2[0], "vol2": np.sqrt(g2[0]),
            "var99": norm.ppf(0.99) * np.sqrt(g2[0])}


def graphique(i):
    if i < 2:
        y = SERIE if i == 0 else SINISTRES
        lags = [1, 2, 3]
        texte = ("Six points donnent une autocorrélation très imprécise : on ne peut pas conclure." if i == 0
                 else "L'autocorrélation au premier retard est positive : des mois élevés tendent à se suivre, mais l'échantillon est très court.")
        return "retard", "autocorrélation", [(lags, [acf(y, k) for k in lags], "barre")], texte
    h = np.arange(1, 11)
    if i == 2:
        return "horizon", "rendement prévu (%)", [(h, prevision_ar(0.2, 0.3, 2, 10), "ligne"), ([1, 10], [2 / 7] * 2, "tirets")], "La prévision AR(1) revient vite vers la moyenne de long terme."
    if i == 3:
        y = 200 + np.cumsum(prevision_ar(2, 0.5, 6, 10))
        return "horizon", "indice prévu", [(h, y, "ligne")], "La série différenciée se stabilise, mais le niveau de l'indice continue de monter."
    args, longue = ((0.05, 0.1, 0.85, 1, -3), 1) if i == 4 else ((0.2, 0.15, 0.75, 2, 4), 2)
    texte = "Après un choc, la variance décroît lentement : la volatilité est persistante." if i == 4 else "Le choc fait monter la variance, qui revient ensuite vers son niveau de long terme."
    return "horizon (périodes)", "variance prévue", [(h, variances_garch(*args, 10), "ligne"), ([1, 10], [longue] * 2, "tirets")], texte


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

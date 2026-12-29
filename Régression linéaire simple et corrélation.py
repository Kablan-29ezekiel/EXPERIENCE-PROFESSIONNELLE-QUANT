"""Chapitre 5 : régression linéaire simple, finance (bêta) et assurance.

Auteur : KABLAN EZEKIEL
Installation : pip install matplotlib scipy
"""
import textwrap
from math import sqrt
from statistics import mean

import matplotlib.pyplot as plt
from scipy.stats import t

# Données fictives
DONNEES = {
    "finance": ([-4, -2, -1, 0, 1, 2, 3, 5], [-5, -2, -2, 1, 1, 3, 3, 7]),
    "assurance": ([5, 8, 10, 12, 15, 18, 20, 24], [120, 150, 210, 230, 290, 310, 380, 430]),
}


def regression(x, y):
    n, mx, my = len(x), mean(x), mean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    syy = sum((v - my) ** 2 for v in y)
    sxy = sum((u - mx) * (v - my) for u, v in zip(x, y))
    b = sxy / sxx
    a = my - b * mx
    res = [v - (a + b * u) for u, v in zip(x, y)]
    scr = sum(e**2 for e in res)
    s = sqrt(scr / (n - 2))
    return dict(n=n, mx=mx, my=my, sxx=sxx, syy=syy, sxy=sxy, a=a, b=b, res=res,
                r=sxy / sqrt(sxx * syy), r2=1 - scr / syy, scr=scr, sce=syy - scr,
                s=s, seb=s / sqrt(sxx), crit=t.ppf(0.975, n - 2))


def prevision(m, x0):
    """Prévision et intervalle à 95 % pour une nouvelle observation."""
    y0 = m["a"] + m["b"] * x0
    e = m["crit"] * m["s"] * sqrt(1 + 1 / m["n"] + (x0 - m["mx"]) ** 2 / m["sxx"])
    return y0, y0 - e, y0 + e


def interpretations(nom):
    m = regression(*DONNEES[nom])
    fin = nom == "finance"
    return {
        "correlation": f"Le nuage monte presque en ligne droite (r = {m['r']:.3f}). La corrélation ne prouve pas une causalité.",
        "droite": (f"Quand le marché gagne 1 point, l'action varie en moyenne de {m['b']:.3f} point : elle amplifie le marché." if fin
                   else f"Un million FCFA de valeur assurée en plus est associé à {m['b']:.2f} milliers FCFA de coût en plus."),
        "residus": "Les résidus entourent zéro sans tendance nette ; huit points ne suffisent pas à valider les hypothèses.",
        "prevision": "La bande s'élargit loin de la moyenne de x. Elle mesure l'incertitude sur une nouvelle observation, point par point.",
    }


def main():
    for nom, (x, y) in DONNEES.items():
        m = regression(x, y)
        print(f"\n{nom.upper()} : y = {m['a']:.4f} + {m['b']:.4f} x")
        print(f"r={m['r']:.4f}  R²={m['r2']:.4f}  s={m['s']:.4f}  SE(b)={m['seb']:.4f}")
        b0 = 1 if nom == "finance" else 0
        stat = (m["b"] - b0) / m["seb"]
        print(f"H0 b={b0} : t={stat:.3f}  p={2 * t.sf(abs(stat), m['n'] - 2):.4f}")
        x0 = 4 if nom == "finance" else 22
        print("Prévision et IC 95 % : {:.2f} [{:.2f} ; {:.2f}]".format(*prevision(m, x0)))
        textes = interpretations(nom)
        droite = [m["a"] + m["b"] * u for u in x]
        for type_, texte in textes.items():
            plt.figure(figsize=(7, 4))
            if type_ == "residus":
                plt.scatter(x, m["res"])
                plt.axhline(0, color="orange")
                plt.ylabel("résidu")
            else:
                plt.scatter(x, y)
                plt.ylabel("y")
                if type_ != "correlation":
                    plt.plot(x, droite, color="orange")
                if type_ == "prevision":
                    p = [prevision(m, u) for u in x]
                    plt.fill_between(x, [v[1] for v in p], [v[2] for v in p], color="orange", alpha=0.2)
            plt.title(f"{nom} : {type_}")
            plt.xlabel("x")
            plt.tight_layout(rect=(0, 0.14, 1, 1))
            plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
            plt.savefig(f"{nom}_{type_}.png", dpi=150)
            plt.close()
            print(f"  {type_} : {texte}")


if __name__ == "__main__":
    main()

"""Chapitre 13 : structure par terme des taux.

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib scikit-learn
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np


def nelson_siegel(t, b0=6, b1=-2, b2=1, lam=2):
    x = np.asarray(t, float) / lam
    f = (1 - np.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))


def vasicek_zc(T, r=0.05, a=0.5, b=0.04, s=0.01):
    B = (1 - np.exp(-a * T)) / a
    A = np.exp((b - s**2 / (2 * a**2)) * (B - T) - s**2 * B**2 / (4 * a))
    return A * np.exp(-B * r)


def resultats():
    return {"y2": float(nelson_siegel(2)), "y10": float(nelson_siegel(10)),
            "B5": (1 - np.exp(-2.5)) / 0.5, "P5": vasicek_zc(5), "VP": 1000 * vasicek_zc(5),
            "VP_choc": 1000 * vasicek_zc(5, r=0.04)}


def graphique(i):
    t = np.linspace(0.25, 15, 60)
    if i == 0:
        return "maturité (années)", "taux (%)", [(t, nelson_siegel(t), "Nelson-Siegel")], "La courbe est croissante : le taux court part près de 4 % et monte vers le niveau de long terme de 6 %."
    return "maturité (années)", "prix du zéro-coupon", [(t, vasicek_zc(t), "r0 = 5 %"), (t, vasicek_zc(t, r=0.04), "r0 = 4 %")], "Quand le taux court baisse, la valeur actuelle d'un engagement augmente."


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

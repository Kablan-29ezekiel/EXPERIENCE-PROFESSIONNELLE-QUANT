"""Chapitre 10 : gestion de portefeuille (finance et assurance).

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

def portefeuille(w, m1, s1, m2, s2, rho):
    w = np.asarray(w)
    esperance = w * m1 + (1 - w) * m2
    variance = w**2 * s1**2 + (1 - w) ** 2 * s2**2 + 2 * w * (1 - w) * rho * s1 * s2
    return esperance, np.sqrt(variance)


def variance_minimale(s1, s2, rho):
    c = rho * s1 * s2
    return (s2**2 - c) / (s1**2 + s2**2 - 2 * c)


def part_max_actions(cible=6, so=4, sa=18, rho=0.1):
    c = rho * so * sa
    racines = np.roots([so**2 + sa**2 - 2 * c, 2 * (c - so**2), so**2 - cible**2])
    return float(max(racines.real))


def tangent(m=(8, 14), s=(15, 25), rho=0.2, rf=5):
    cov = np.array([[s[0] ** 2, rho * s[0] * s[1]], [rho * s[0] * s[1], s[1] ** 2]])
    z = np.linalg.solve(cov, np.array(m) - rf)
    return z / z.sum()


def mutualisation(n, sigma=100, rho=0.05):
    return sigma * np.sqrt(1 / n + (1 - 1 / n) * rho)


def resultats():
    w = variance_minimale(15, 25, 0.2)
    e, s = portefeuille(w, 8, 15, 14, 25, 0.2)
    wa = part_max_actions()
    ea, sa = portefeuille(1 - wa, 6, 4, 12, 18, 0.1)
    wt = tangent()[0]
    et, st = portefeuille(wt, 8, 15, 14, 25, 0.2)
    return {"w_min": w, "e_min": e, "s_min": s, "part_actions": wa, "e_assureur": ea,
            "w_tangent": wt, "e_tangent": et, "s_tangent": st, "sharpe": (et - 5) / st,
            "mut_1": mutualisation(1), "mut_100": mutualisation(100), "mut_10000": mutualisation(10000),
            "mut_limite": 100 * np.sqrt(0.05)}


def graphique(i):
    w = np.linspace(0, 1, 51)
    if i in (0, 4):
        e, s = portefeuille(w, 8, 15, 14, 25, 0.2)
        traits = [(s, e, "ligne")]
        r = resultats()
        if i == 0:
            traits.append(([r["s_min"]], [r["e_min"]], "points"))
            return "volatilité (%)", "rendement (%)", traits, "Le point marqué a le risque minimal ; la partie de la courbe située au-dessus est efficiente."
        x = np.array([0, 25])
        traits.append((x, 5 + r["sharpe"] * x, "tirets"))
        return "volatilité (%)", "rendement (%)", traits, "La droite partant du taux sans risque touche la frontière au portefeuille tangent, de Sharpe maximal."
    if i == 1:
        e, s = portefeuille(w, 12, 18, 6, 4, 0.1)
        return "volatilité (%)", "rendement (%)", [(s, e, "ligne"), ([6, 6], [6, 12], "tirets")], "La limite de risque (trait) borne la part d'actions, donc le rendement attendu."
    if i in (2, 3):
        b = np.linspace(0, 2, 21)
        prime, beta, obs = (6, 1.3, 14) if i == 2 else (6, 0.8, 9.8)
        texte = "Le point est au-dessus de la droite : alpha positif selon le MEDAF." if i == 2 else "Le point est sur la droite : c'est le rendement exigé, pas un rendement garanti."
        return "bêta", "rendement (%)", [(b, 5 + prime * b, "ligne"), ([beta], [obs], "points")], texte
    n = np.arange(1, 501)
    return "nombre de contrats", "écart-type moyen (milliers)", [(n, mutualisation(n), "ligne"), ([1, 500], [100 * np.sqrt(0.05)] * 2, "tirets")], "La mutualisation réduit le risque, mais la corrélation laisse un plancher impossible à éliminer."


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

"""Chapitre 7 : brownien, lemme d'Itô et processus d'Itô (finance et assurance).

Auteur : KABLAN EZEKIEL   Paramètres fictifs.
Installation : pip install numpy scipy matplotlib
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def brownien_derive(x0, mu, sigma):
    return (lambda t: x0 + mu * t), (lambda t: sigma * np.sqrt(t))


def geometrique(s0, mu, sigma):
    moyenne = lambda t: s0 * np.exp(mu * t)
    return moyenne, (lambda t: moyenne(t) * np.sqrt(np.exp(sigma**2 * t) - 1))


def retour_moyenne(x0, a, b, sigma):
    return (lambda t: b + (x0 - b) * np.exp(-a * t)), (
        lambda t: sigma * np.sqrt((1 - np.exp(-2 * a * t)) / (2 * a)))


# (type, paramètres, horizon, unité, interprétation)
CAS = [
    ("abm", (0, 0.05, 0.2), 4, "rendement logarithmique",
     "La dérive fait monter la moyenne, tandis que l'incertitude croît comme la racine du temps."),
    ("abm", (100, 10, 30), 4, "surplus (millions)",
     "Le surplus moyen augmente, mais la bande s'élargit : certaines trajectoires peuvent beaucoup s'en écarter."),
    ("gbm", (10_000, 0.08, 0.2), 1, "prix (FCFA)",
     "Le prix reste positif et sa dispersion est proportionnelle à son niveau."),
    ("gbm", (100, 0.05, 0.1), 3, "indice des coûts",
     "L'indice des coûts a une tendance haussière ; un provisionnement au seul niveau actuel serait insuffisant."),
    ("ou", (5, 0.5, 4, 1), 2, "taux (%)",
     "Le taux est rappelé vers 4 % : sa dispersion se stabilise au lieu de croître sans limite."),
    ("ou", (90, 1, 70, 10), 1, "ratio sinistres/primes (%)",
     "Le ratio dégradé revient progressivement vers sa moyenne de long terme de 70 %."),
]


def courbes(i, pas=60, graine=7):
    """Moyenne, bande moyenne ± 2 écarts-types et trois trajectoires."""
    genre, p, T, *_ = CAS[i]
    t = np.linspace(0, T, pas + 1)
    dt = T / pas
    g = np.random.default_rng(graine + i)
    moyenne, ecart = {"abm": brownien_derive, "gbm": geometrique, "ou": retour_moyenne}[genre](*p)
    chemins = []
    for _ in range(3):
        x = np.zeros(pas + 1)
        x[0] = moyenne(0)
        for k, z in enumerate(g.standard_normal(pas)):
            if genre == "abm":
                x[k + 1] = x[k] + p[1] * dt + p[2] * np.sqrt(dt) * z
            elif genre == "gbm":
                x[k + 1] = x[k] * np.exp((p[1] - p[2] ** 2 / 2) * dt + p[2] * np.sqrt(dt) * z)
            else:
                a, b, s = p[1], p[2], p[3]
                x[k + 1] = b + (x[k] - b) * np.exp(-a * dt) + s * np.sqrt((1 - np.exp(-2 * a * dt)) / (2 * a)) * z
        chemins.append(x)
    m, e = moyenne(t), ecart(t)
    return t, m, m - 2 * e, m + 2 * e, chemins


def resultats():
    m3, e5, e6 = retour_moyenne(5, 0.5, 4, 1), None, retour_moyenne(90, 1, 70, 10)
    return {
        "p_rendement": norm.cdf(0, 0.2, 0.4),
        "p_surplus": norm.cdf(0, 140, 60),
        "e_prix": 10_000 * np.exp(0.08), "me_prix": 10_000 * np.exp(0.06),
        "e_indice": 100 * np.exp(0.15), "me_indice": 100 * np.exp(0.135),
        "p_indice": norm.sf((np.log(1.3) - 0.135) / (0.1 * np.sqrt(3))),
        "m_taux": m3[0](2), "s_taux": m3[1](2),
        "m_ratio": e6[0](1), "s_ratio": e6[1](1), "p_ratio": norm.sf(85, e6[0](1), e6[1](1)),
    }


def main():
    for nom, v in resultats().items():
        print(f"{nom:12s} {v:.4f}")
    for i, (genre, p, T, unite, texte) in enumerate(CAS):
        t, m, bas, haut, chemins = courbes(i)
        plt.figure(figsize=(7, 4))
        plt.fill_between(t, bas, haut, alpha=0.2, color="orange")
        plt.plot(t, m, color="black")
        for c in chemins:
            plt.plot(t, c, lw=0.8)
        plt.xlabel("temps (années)"); plt.ylabel(unite); plt.title(f"Exercice {i + 1}")
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
        plt.savefig(f"exercice_{i + 1}.png", dpi=150)
        plt.close()
        print(f"Exercice {i + 1} : {texte}")


if __name__ == "__main__":
    main()

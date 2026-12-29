"""Chapitre 15 : machine learning en finance.

Auteur : KABLAN EZEKIEL   Données fictives.
Installation : pip install numpy scipy matplotlib scikit-learn
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

LAMBDAS = np.logspace(-2, 3, 20)
ARBRES = [10, 25, 50, 100, 200]


def cv_ridge():
    """Rendements simulés : 120 dates, 30 variables dont 3 utiles."""
    g = np.random.default_rng(15)
    X = g.standard_normal((120, 30))
    y = X[:, :3] @ np.array([0.5, -0.3, 0.2]) + g.standard_normal(120)
    decoupe = TimeSeriesSplit(5)
    return [-cross_val_score(Ridge(alpha=a), X, y, cv=decoupe, scoring="neg_mean_squared_error").mean() for a in LAMBDAS]


def cv_arbres():
    """Coûts simulés : âge et puissance, avec effet non linéaire."""
    g = np.random.default_rng(16)
    X = np.column_stack([g.uniform(18, 70, 400), g.uniform(4, 12, 400)])
    y = 100 + 20 * X[:, 1] + 80 * (X[:, 0] < 25) + g.normal(0, 30, 400)
    decoupe = KFold(5, shuffle=True, random_state=0)
    out = {}
    for nom, modele in (("boosting", GradientBoostingRegressor), ("forêt", RandomForestRegressor)):
        out[nom] = [-cross_val_score(modele(n_estimators=n, random_state=0), X, y, cv=decoupe,
                                     scoring="neg_mean_squared_error").mean() for n in ARBRES]
    return out


def resultats():
    e, a = cv_ridge(), cv_arbres()
    return {"b_mco": 0.8, "b_ridge": 8 / 12, "b_lasso": 0.7, "lambda_cv": float(LAMBDAS[np.argmin(e)]),
            "eqm_ridge": min(e), "eqm_boost": min(a["boosting"]), "eqm_foret": min(a["forêt"])}


def graphique(i):
    if i == 0:
        return "log10(lambda)", "erreur de validation", [(np.log10(LAMBDAS), cv_ridge(), "ridge")], "La pénalité choisie minimise l'erreur sur des périodes postérieures à l'apprentissage."
    a = cv_arbres()
    return "nombre d'arbres", "erreur quadratique moyenne", [(ARBRES, v, k) for k, v in a.items()], "L'erreur du boosting est minimale vers 25 arbres puis remonte (surapprentissage) ; celle de la forêt se stabilise."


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

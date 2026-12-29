"""Chapitre 11 bis : cointégration, ECM, VECM et causalité.

Auteur : KABLAN EZEKIEL   Données simulées (fictives).
Installation : pip install numpy pandas matplotlib statsmodels

Démarche suivie pour chaque application (finance, assurance) :
  1. ordre d'intégration (ADF en niveaux puis en différences) ;
  2. Engle-Granger (relation de long terme puis test sur les résidus) ;
  3. modèle à correction d'erreur (ECM) ;
  4. Johansen et VECM ;
  5. causalité de Toda-Yamamoto.
"""
import textwrap
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

warnings.filterwarnings("ignore")  # avertissements techniques de statsmodels


def simuler(graine, a, b, rho, n=200):
    """x_t : marche aléatoire, donc I(1).
    y_t = a + b x_t + z_t, avec z_t = rho z_(t-1) + bruit, donc stationnaire.
    Les deux séries sont cointégrées PAR CONSTRUCTION : on connaît la vérité.
    """
    g = np.random.default_rng(graine)
    x = 50 + np.cumsum(g.normal(0, 1, n))
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = rho * z[t - 1] + g.normal(0, 1)
    return pd.DataFrame({"x": x, "y": a + b * x + z})


# finance : deux prix liés ; assurance : primes (x) et sinistres (y)
DONNEES = {"finance": simuler(11, 2, 0.8, 0.6), "assurance": simuler(21, 5, 1.25, 0.7)}


def charger(nom):
    """Lit le CSV s'il existe (séparateur , ou ; détecté), sinon simule."""
    fichier = Path(f"donnees_{nom}.csv")
    if fichier.exists():
        d = pd.read_csv(fichier, sep=None, engine="python")
        assert list(d.columns) == ["x", "y"] and not d.isna().any().any(), "colonnes x et y attendues"
        return d
    d = DONNEES[nom]
    d.to_csv(fichier, index=False)
    return d


VRAI_B = {"finance": 0.8, "assurance": 1.25}


def regressions_fallacieuses(n=100, repetitions=2000, graine=1):
    """Granger-Newbold : on régresse deux marches aléatoires INDÉPENDANTES.
    Un test correct rejetterait environ 5 % du temps.
    """
    g = np.random.default_rng(graine)
    t = []
    for _ in range(repetitions):
        u, v = np.cumsum(g.standard_normal(n)), np.cumsum(g.standard_normal(n))
        t.append(sm.OLS(u, sm.add_constant(v)).fit().tvalues[1])
    return np.array(t)


def toda_yamamoto(df, cause, effet, p, dmax=1):
    """VAR(p + dmax) en niveaux ; Wald sur les p PREMIERS retards seulement."""
    res = VAR(df[[effet, cause]]).fit(p + dmax)
    noms = list(res.params.index)
    ols = sm.OLS(df[effet].iloc[p + dmax:].to_numpy(), res.endog_lagged).fit()
    R = np.zeros((p, len(noms)))
    for i in range(p):
        R[i, noms.index(f"L{i + 1}.{cause}")] = 1
    w = ols.wald_test(R, use_f=False, scalar=True)
    return float(w.statistic), float(w.pvalue)


def analyse(nom):
    df = DONNEES[nom]
    x, y = df["x"], df["y"]

    # 1. Ordre d'intégration
    adf = {"x": adfuller(x)[0], "Δx": adfuller(x.diff().dropna())[0],
           "y": adfuller(y)[0], "Δy": adfuller(y.diff().dropna())[0]}

    # 2. Engle-Granger : valeurs critiques de MacKinnon (et non de Dickey-Fuller)
    etape1 = sm.OLS(y, sm.add_constant(x)).fit()
    z = etape1.resid
    eg_stat, eg_p, eg_crit = coint(y, x, trend="c", autolag="bic")
    eg_aic, eg_aic_p, _ = coint(y, x, trend="c", autolag="aic")  # sensibilité aux retards

    # 3. ECM : Δy_t = c + lambda z_(t-1) + gamma Δx_t + erreur
    X = sm.add_constant(pd.DataFrame({"z_retard": z.shift(1), "dx": x.diff()})).iloc[1:]
    ecm = sm.OLS(y.diff().iloc[1:], X).fit()

    # 4. Johansen et VECM (au moins un retard en différences)
    p = max(VAR(df).select_order(6).aic, 1)
    k = max(p - 1, 1)
    joh = coint_johansen(df, 0, k)
    vecm = VECM(df, k_ar_diff=k, coint_rank=1, deterministic="co").fit()
    beta = vecm.beta[:, 0]                  # ordre des variables : (x, y)
    b_vecm = -beta[0] / beta[1]             # relation y = b x
    charges = vecm.alpha[:, 0] * beta[1]    # forces de rappel sur z = y - b x

    return dict(
        eg_aic=eg_aic, eg_aic_p=eg_aic_p, adf=adf, z=z, a=etape1.params.iloc[0], b=etape1.params.iloc[1], r2=etape1.rsquared,
        eg=eg_stat, eg_p=eg_p, eg_crit=eg_crit[1],
        lam=ecm.params["z_retard"], t_lam=ecm.tvalues["z_retard"], gamma=ecm.params["dx"],
        p=p, trace=joh.lr1, crit_trace=joh.cvt[:, 1], vmax=joh.lr2, crit_vmax=joh.cvm[:, 1],
        b_vecm=b_vecm, lam_x=charges[0], lam_y=charges[1],
        p_xy=toda_yamamoto(df, "x", "y", p)[1], p_yx=toda_yamamoto(df, "y", "x", p)[1],
    )


def interpreter(nom, r):
    """Les phrases s'adaptent aux résultats obtenus."""
    eg = ("Engle-Granger rejette l'absence de cointégration à 5 %."
          if r["eg"] < r["eg_crit"] else
          f"Engle-Granger ne rejette pas à 5 % (p = {r['eg_p']:.3f}).")
    if (r["eg_aic"] < r["eg_crit"]) != (r["eg"] < r["eg_crit"]):
        eg += f" Avec les retards choisis par AIC, la conclusion change ({r['eg_aic']:.2f})."
    phi = 1 + r["lam_y"] - r["b_vecm"] * r["lam_x"]   # persistance de l'écart
    demi_vie = np.log(0.5) / np.log(phi) if 0 < phi < 1 else np.nan
    return {
        "series": f"Les deux séries errent, mais restent liées ; l'écart revient vers zéro. R² = {r['r2']:.3f} : à lui seul, il ne prouve rien.",
        "differences": "Les niveaux n'ont pas de point d'ancrage, les différences oscillent autour de zéro : profil d'une série I(1).",
        "tests": "Une statistique ADF plus négative que le seuil rejette la racine unitaire. " + eg,
        "ecm": f"lambda = {r['lam']:.3f} (t = {r['t_lam']:.2f}) : après un écart positif, y tend à baisser. C'est la force de rappel.",
        "ajustement": f"Selon le VECM, la moitié d'un choc sur l'écart disparaît en {demi_vie:.1f} période(s).",
        "johansen": ("La trace rejette r = 0 mais pas r <= 1 : une relation de cointégration."
                     if r["trace"][0] > r["crit_trace"][0] and r["trace"][1] < r["crit_trace"][1]
                     else "La trace ne conclut pas à exactement une relation : à examiner."),
        "causalite": "; ".join(
            f"{c} {'aide' if p < 0.05 else 'n’aide pas'} à prévoir {e} (p = {p:.3f})"
            for c, e, p in (("x", "y", r["p_xy"]), ("y", "x", r["p_yx"]))) + ". Causalité prédictive seulement.",
    }, phi


def finir(nom, titre, texte):
    """Titre, interprétation sous la figure, enregistrement."""
    fig = plt.gcf()
    fig.suptitle(titre)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    fig.text(0.02, 0.02, textwrap.fill(texte, 95), fontsize=9)
    fig.savefig(f"{nom}.png", dpi=150)
    plt.close(fig)
    print(f"  [{nom}] {texte}")


def graphiques(nom, df, r):
    textes, phi = interpreter(nom, r)

    fig, ax = plt.subplots(2, 1, figsize=(7, 6))
    ax[0].plot(df["x"], label="x"); ax[0].plot(df["y"], label="y"); ax[0].legend()
    ax[1].plot(r["z"]); ax[1].axhline(0, color="orange"); ax[1].set_ylabel("écart z")
    finir(f"{nom}_1_series", "Séries et écart à l'équilibre", textes["series"])

    fig, ax = plt.subplots(2, 1, figsize=(7, 6))
    ax[0].plot(df["y"]); ax[0].set_ylabel("y")
    ax[1].plot(df["y"].diff()); ax[1].set_ylabel("Δy")
    finir(f"{nom}_2_differences", "Niveau et différence première", textes["differences"])

    plt.figure(figsize=(7, 4.5))
    noms = list(r["adf"]) + ["résidus (EG)"]
    plt.bar(noms, list(r["adf"].values()) + [r["eg"]])
    plt.axhline(-2.88, color="orange", label="seuil ADF 5 %")
    plt.axhline(r["eg_crit"], color="red", ls="--", label="seuil MacKinnon 5 %")
    plt.legend()
    finir(f"{nom}_3_tests", "Tests de racine unitaire", textes["tests"])

    plt.figure(figsize=(7, 4.5))
    plt.scatter(r["z"].shift(1), df["y"].diff(), s=10)
    plt.axhline(0, color="grey")
    plt.xlabel("écart à la date t-1"); plt.ylabel("Δy à la date t")
    finir(f"{nom}_4_ecm", "Correction d'erreur", textes["ecm"])

    plt.figure(figsize=(7, 4.5))
    plt.plot(range(13), phi ** np.arange(13), "o-")
    plt.axhline(0.5, color="orange", ls="--")
    plt.xlabel("périodes après le choc"); plt.ylabel("part de l'écart restante")
    finir(f"{nom}_5_ajustement", "Retour à l'équilibre", textes["ajustement"])

    plt.figure(figsize=(7, 4.5))
    pos = np.arange(2)
    plt.bar(pos - 0.2, r["trace"], 0.4, label="trace")
    plt.bar(pos + 0.2, r["crit_trace"], 0.4, label="seuil 5 %")
    plt.xticks(pos, ["r = 0", "r <= 1"]); plt.legend()
    finir(f"{nom}_6_johansen", "Test de la trace de Johansen", textes["johansen"])

    plt.figure(figsize=(7, 4.5))
    plt.bar(["x → y", "y → x"], [r["p_xy"], r["p_yx"]])
    plt.axhline(0.05, color="orange", label="5 %"); plt.ylabel("p-value"); plt.legend()
    finir(f"{nom}_7_causalite", "Causalité de Toda-Yamamoto", textes["causalite"])


def main():
    for nom in DONNEES:
        DONNEES[nom] = df = charger(nom)
        r = analyse(nom)
        print(f"\n=== {nom.upper()} ===")
        print(f"  ADF : " + ", ".join(f"{k} = {v:.2f}" for k, v in r["adf"].items()))
        print(f"  Long terme : y = {r['a']:.3f} + {r['b']:.3f} x (vrai b = {VRAI_B[nom]})")
        print(f"  Engle-Granger : {r['eg']:.3f} (seuil {r['eg_crit']:.3f}, p = {r['eg_p']:.4f})")
        print(f"  ECM : lambda = {r['lam']:.3f}, gamma = {r['gamma']:.3f}")
        print(f"  VECM : b = {r['b_vecm']:.3f}, lambda_y = {r['lam_y']:.3f}, lambda_x = {r['lam_x']:.3f}")
        for i, h in enumerate(("r = 0", "r <= 1")):
            print(f"  Johansen {h} : trace {r['trace'][i]:.2f} (seuil {r['crit_trace'][i]:.2f}), "
                  f"valeur propre max {r['vmax'][i]:.2f} (seuil {r['crit_vmax'][i]:.2f})")
        graphiques(nom, df, r)

    t = regressions_fallacieuses()
    taux = np.mean(np.abs(t) > 1.96)
    plt.figure(figsize=(7, 4.5))
    plt.hist(t, bins=60, density=True)
    for s in (-1.96, 1.96):
        plt.axvline(s, color="orange")
    plt.xlabel("statistique t de la pente")
    finir("regressions_fallacieuses", "Régressions fallacieuses (Granger-Newbold)",
          f"Sans aucun lien réel, la pente paraît significative dans {taux:.0%} des cas au lieu d'environ 5 %.")


if __name__ == "__main__":
    main()

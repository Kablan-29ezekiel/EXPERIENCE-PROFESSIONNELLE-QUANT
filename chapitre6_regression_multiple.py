"""Chapitre 6 : régression multiple (Fama-French et coût des sinistres).

Auteur : KABLAN EZEKIEL   Données simulées (fictives), reproductibles.
Installation : pip install numpy scipy matplotlib
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f, jarque_bera, t


def simuler():
    g = np.random.default_rng(2026)
    n = 60
    mkt, smb, hml = g.normal(0.8, 4, n), g.normal(0.2, 2.5, n), g.normal(0.3, 2.5, n)
    y1 = 0.2 + 1.1 * mkt + 0.5 * smb - 0.3 * hml + g.normal(0, 1.8, n)
    indice = mkt + g.normal(0, 1.2, n)  # second indice, proche du marché
    age, puissance = g.uniform(0, 15, n), g.uniform(4, 12, n)
    conducteur = g.uniform(20, 65, n)
    valeur = 2 * puissance + g.normal(0, 1.5, n)  # liée à la puissance
    y2 = 200 - 6 * age + 25 * puissance - 1.2 * conducteur + g.normal(0, 40, n)
    return {
        "finance": (["MKT", "SMB", "HML"], np.column_stack([mkt, smb, hml]), y1, ("Indice 2", indice)),
        "assurance": (["Âge véhicule", "Puissance", "Âge conducteur"],
                      np.column_stack([age, puissance, conducteur]), y2, ("Valeur", valeur)),
    }


def mco(X, y):
    n, k = X.shape
    Z = np.column_stack([np.ones(n), X])
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    ajuste = Z @ b
    e = y - ajuste
    scr, sct = float(e @ e), float(((y - y.mean()) ** 2).sum())
    r2 = 1 - scr / sct
    se = np.sqrt(np.diag(np.linalg.inv(Z.T @ Z)) * scr / (n - k - 1))
    F = ((sct - scr) / k) / (scr / (n - k - 1))
    return dict(n=n, k=k, b=b, se=se, p=2 * t.sf(abs(b / se), n - k - 1), e=e,
                ajuste=ajuste, scr=scr, sct=sct, r2=r2,
                r2a=1 - (1 - r2) * (n - 1) / (n - k - 1), F=F, pF=f.sf(F, k, n - k - 1),
                crit=t.ppf(0.975, n - k - 1))


def vif(X):
    return [1 / (1 - mco(np.delete(X, j, axis=1), X[:, j])["r2"]) for j in range(X.shape[1])]


def diagnostics(m, X):
    e = m["e"]
    dw = float((np.diff(e) ** 2).sum() / (e @ e))
    bp = m["n"] * mco(X, e**2)["r2"]
    from scipy.stats import chi2
    return dw, bp, float(chi2.sf(bp, m["k"])), float(jarque_bera(e).pvalue)


def analyse(nom):
    noms, X, y, (nom_sup, sup) = simuler()[nom]
    m = mco(X, y)
    Xs = np.column_stack([X, sup])
    v = vif(Xs)
    dw, bp, pbp, pjb = diagnostics(m, X)
    signif = [v_ for v_, p in zip(noms, m["p"][1:]) if p < 0.05]
    forts = [v_ for v_, x in zip(noms + [nom_sup], v) if x > 5]
    textes = {
        "estimation": f"Plus les points sont proches de la diagonale, meilleur est l'ajustement. Ici R² = {m['r2']:.3f}.",
        "tests": "Une barre d'erreur qui ne coupe pas zéro signale un coefficient significatif à 5 % : " + (", ".join(signif) or "aucun") + ".",
        "vif": ("VIF supérieur à 5 pour : " + ", ".join(forts) + ". Ces variables apportent une information redondante.") if forts else "Aucun VIF ne dépasse 5 : pas de redondance forte.",
        "diagnostic": f"On cherche un nuage sans forme autour de zéro. DW = {dw:.2f} ; p de Breusch-Pagan = {pbp:.3f} ; p de Jarque-Bera {'< 0,001' if pjb < 0.001 else f'= {pjb:.3f}'}.",
    }
    return dict(noms=noms, noms_vif=noms + [nom_sup], m=m, vif=v, dw=dw, bp=bp, pbp=pbp, pjb=pjb, textes=textes)


def finir(nom, texte):
    plt.tight_layout(rect=(0, 0.14, 1, 1))
    plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
    plt.savefig(nom + ".png", dpi=150)
    plt.close()


def main():
    for nom in ("finance", "assurance"):
        a = analyse(nom)
        m = a["m"]
        print(f"\n{nom.upper()}  n={m['n']}  R²={m['r2']:.4f}  R² ajusté={m['r2a']:.4f}  F={m['F']:.2f}")
        for v_, b, se, p in zip(["Constante"] + a["noms"], m["b"], m["se"], m["p"]):
            print(f"  {v_:15s} b={b:9.4f}  se={se:.4f}  p={p:.4g}")
        print("  VIF :", {v_: round(float(x), 2) for v_, x in zip(a["noms_vif"], a["vif"])})
        for type_, texte in a["textes"].items():
            print("  " + texte)
            plt.figure(figsize=(7, 4))
            if type_ == "estimation":
                y = m["ajuste"] + m["e"]
                plt.scatter(m["ajuste"], y)
                plt.plot([y.min(), y.max()], [y.min(), y.max()], color="orange")
                plt.xlabel("valeur ajustée"); plt.ylabel("valeur observée")
            elif type_ == "tests":
                plt.errorbar(range(m["k"]), m["b"][1:], yerr=m["crit"] * m["se"][1:], fmt="o")
                plt.axhline(0, color="orange"); plt.xticks(range(m["k"]), a["noms"])
            elif type_ == "vif":
                plt.bar(a["noms_vif"], a["vif"]); plt.axhline(5, color="orange")
            else:
                plt.scatter(m["ajuste"], m["e"]); plt.axhline(0, color="orange")
                plt.xlabel("valeur ajustée"); plt.ylabel("résidu")
            plt.title(f"{nom} : {type_}")
            finir(f"{nom}_{type_}", texte)


if __name__ == "__main__":
    main()

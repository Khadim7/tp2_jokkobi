import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", layout_file="layouts/tp2_jokkobi.slides.json")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.cluster.hierarchy import dendrogram, linkage
    from sklearn.cluster import AgglomerativeClustering, DBSCAN
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    def tableau(d):
        def f(v):
            if isinstance(v, str):
                return v
            v = float(v)
            texte = f"{v:,.0f}" if v.is_integer() else f"{v:,.1f}"
            return texte.replace(",", " ").replace(".", ",")

        entete = "| " + " | ".join(map(str, d.columns)) + " |"
        corps = [
            "| " + " | ".join(f(v) for v in ligne) + " |"
            for ligne in d.itertuples(index=False)
        ]
        return mo.md("\n".join([entete, "|" + "---:|" * len(d.columns), *corps]))

    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
    )
    return (
        AgglomerativeClustering,
        DBSCAN,
        NearestNeighbors,
        Path,
        SimpleImputer,
        StandardScaler,
        dendrogram,
        linkage,
        mo,
        np,
        pd,
        plt,
        tableau,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Segmentation de la clientèle Jokkobi

    ### Clustering hiérarchique (Ward) et DBSCAN

    TP2, apprentissage non supervisé

    **Question posée :** comment regrouper les clients selon leurs comportements d'achat,
    et que valent les groupes obtenus ?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Trois variables, trois dimensions du comportement

    | Variable | Dimension | Ce qu'elle distingue |
    |---|---|---|
    | `panier_moyen_fcfa` | Valeur | petites et grosses dépenses par commande |
    | `commandes_par_mois` | Fréquence | acheteurs réguliers et occasionnels |
    | `jours_depuis_dernier_achat` | Récence | clients actifs et clients qui décrochent |

    C'est la logique RFM (récence, fréquence, montant), classique en segmentation client.
    La ville, le canal et la satisfaction restent hors du calcul des distances.
    """)
    return


@app.cell
def _(Path, mo, pd, tableau):
    _chemins = [
        Path("../donnees/jokkobi_clients_bruts.csv"),
        Path("jokkobi_clients_bruts.csv"),
    ]
    _dossier = mo.notebook_dir()
    _fichier = next(p for p in (_dossier / c for c in _chemins) if p.exists())
    brut = pd.read_csv(_fichier)
    df = brut.drop_duplicates().reset_index(drop=True)
    variables = [
        "panier_moyen_fcfa",
        "commandes_par_mois",
        "jours_depuis_dernier_achat",
    ]
    X = df[variables].apply(pd.to_numeric, errors="coerce")
    _negatives = (X < 0).sum()
    X = X.mask(X < 0)

    mo.vstack(
        [
            mo.md(
                f"## Chargement et nettoyage\n\n**{len(brut)}** lignes, "
                f"**{len(brut) - len(df)}** doublons exacts supprimés, **{len(df)}** clients retenus."
            ),
            tableau(
                pd.DataFrame(
                    {
                        "variable": variables,
                        "valeurs négatives": _negatives.values,
                        "manquantes après nettoyage": X.isna().sum().values,
                        "médiane": X.median().values,
                        "maximum": X.max().values,
                    }
                )
            ),
            mo.md(
                "Une valeur négative est impossible pour un montant, un nombre de commandes ou un délai : "
                "elle devient manquante. Les zéros sont conservés, ils ont un sens (achat le jour même). "
                "La ligne est gardée, car ses autres variables restent informatives."
            ),
        ]
    )
    return X, df, variables


@app.cell
def _(X, mo, np, plt, variables):
    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3))
    _titres = [
        "Panier moyen (FCFA, échelle log)",
        "Commandes par mois",
        "Jours depuis le dernier achat",
    ]
    for _ax, _v, _t in zip(_axes, variables, _titres):
        _s = X[_v].dropna()
        if _v == variables[0]:
            _ax.hist(_s, bins=np.geomspace(_s.min(), _s.max(), 35), color="#2b6c8f")
            _ax.set_xscale("log")
        else:
            _ax.hist(_s, bins=30, color="#2b6c8f")
        _ax.set_title(_t)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md("## Ce que disent les distributions"),
            _fig,
            mo.md(
                "- Le panier moyen a **deux modes** (autour de 7 000 et 37 000 FCFA) : une première structure est visible.\n"
                "- La récence est très asymétrique : la plupart des clients sont actifs, une minorité s'est éloignée.\n"
                "- Un panier de **350 000 FCFA**, six fois le deuxième plus élevé, est isolé à droite. "
                "Positif, il respecte les règles du TP : il est conservé et son influence est mesurée plus loin."
            ),
        ]
    )
    return


@app.cell
def _(SimpleImputer, StandardScaler, X, mo):
    imputeur = SimpleImputer(strategy="median")
    Xs = StandardScaler().fit_transform(imputeur.fit_transform(X))

    mo.vstack(
        [
            mo.md("## Imputation et standardisation"),
            mo.md(
                f"`Xs.shape = {Xs.shape}` : {Xs.shape[0]} clients, {Xs.shape[1]} variables, aucune valeur manquante."
            ),
            mo.md(
                "- **Médiane** plutôt que moyenne : elle résiste aux valeurs extrêmes. "
                "Le panier moyen vaut 18 942 FCFA en moyenne contre 13 482 en médiane.\n"
                "- **Standardisation** : chaque variable est centrée et réduite, $z = (x - \\mu) / \\sigma$. "
                "Sans elle, les FCFA (milliers) écraseraient les commandes (unités) dans la distance euclidienne."
            ),
        ]
    )
    return (Xs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clustering hiérarchique agglomératif

    1. Chaque client forme d'abord son propre groupe.
    2. À chaque étape, les deux groupes les plus proches fusionnent.
    3. On s'arrête quand il ne reste qu'un groupe : on obtient une hiérarchie complète.

    Le critère de **Ward** choisit la fusion qui augmente le moins l'inertie intra-groupe :

    $$\Delta(A,B) = \frac{n_A\, n_B}{n_A + n_B}\,\lVert \mu_A - \mu_B \rVert^2$$

    Il favorise des groupes compacts et reste sensible à l'échelle et aux valeurs extrêmes.
    """)
    return


@app.cell
def _(Xs, dendrogram, linkage, mo, plt):
    tree = linkage(Xs, method="ward")
    _fig, _ax = plt.subplots(figsize=(10, 4))
    dendrogram(tree, truncate_mode="lastp", p=20, show_leaf_counts=True, ax=_ax)
    _ax.set_title("20 dernières fusions (Ward)")
    _ax.set_ylabel("Hauteur de fusion")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md("## Dendrogramme"),
            _fig,
            mo.md(
                "La dernière fusion (**38,4**) sépare gros et petits paniers : c'est la coupure la plus nette. "
                "Le client à 350 000 FCFA (feuille **55**) ne rejoint les petits paniers que très tard (24,2). "
                "Les hauteurs 20,3, 21,7 et 24,2 sont proches : **le dendrogramme n'impose pas trois groupes**. "
                "Ce choix vient de la consigne."
            ),
        ]
    )
    return


@app.cell
def _(AgglomerativeClustering, Xs, df, mo, np, tableau, variables):
    labh = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs)
    effectifs = np.bincount(labh)
    _propre = df[variables].where(df[variables] >= 0)
    profil_ward = _propre.groupby(labh).median().round(1)
    profil_ward.insert(0, "effectif", effectifs)
    profil_ward["part (%)"] = (100 * effectifs / len(df)).round(1)
    profil_ward["satisfaction (hors calcul)"] = df.groupby(labh)[
        "satisfaction_sur_5"
    ].median()

    mo.vstack(
        [
            mo.md(
                f"## Trois groupes avec Ward\n\nEffectifs : `{effectifs.tolist()}`, "
                f"soit {effectifs.sum()} étiquettes pour {len(df)} clients."
            ),
            tableau(profil_ward.rename_axis("groupe").reset_index()),
            mo.md(
                "- **Groupe 1, réguliers à petit panier** : environ 9 000 FCFA, 10 commandes par mois, achat récent.\n"
                "- **Groupe 0, occasionnels à gros panier** : environ 36 000 FCFA, 3 commandes, moins satisfaits.\n"
                "- **Groupe 2** : le seul client à 350 000 FCFA. Ce n'est pas un segment, c'est une anomalie à vérifier."
            ),
        ]
    )
    return (labh,)


@app.cell
def _(NearestNeighbors, Xs, mo, np, plt):
    _voisins = NearestNeighbors(n_neighbors=5).fit(Xs)
    _distances, _ = _voisins.kneighbors(Xs)
    d5 = np.sort(_distances[:, 4])
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(11, 3.4))
    for _ax in (_a, _b):
        _ax.plot(d5, color="#2b6c8f")
        for _e in (0.35, 0.5, 0.7, 1.0):
            _ax.axhline(_e, ls=":", lw=0.9, color="grey")
        _ax.set_ylabel("Distance")
        _ax.set_xlabel("Clients triés")
    _a.set_title("Distances triées au 5e voisin")
    _b.set_title("Zoom sous 1,5")
    _b.set_ylim(0, 1.5)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md("## Choisir eps : distances au 5e voisin"),
            _fig,
            mo.md(
                "Une petite distance signale une zone dense. La courbe reste basse (90 % des clients sous 0,45) "
                "puis se redresse entre **0,5 et 1**. Ce coude donne une plage à tester, pas une valeur optimale. "
                "Le point lui-même compte parmi les 5 voisins, comme dans `min_samples=5`."
            ),
        ]
    )
    return


@app.cell
def _(DBSCAN, Xs, mo, np, pd, tableau):
    etiquettes = {
        e: DBSCAN(eps=e, min_samples=5).fit_predict(Xs) for e in (0.35, 0.5, 0.7, 1.0)
    }
    _lignes, _textes = [], []
    for _e, _lab in etiquettes.items():
        _n = len(set(_lab) - {-1})
        _bruit = np.mean(_lab == -1)
        _textes.append(f"eps={_e}: {_n} groupes, {100 * _bruit:.1f}% de bruit")
        _lignes.append(
            {
                "eps": str(_e).replace(".", ","),
                "groupes": _n,
                "bruit (%)": round(100 * _bruit, 1),
                "tailles": str(np.bincount(_lab[_lab >= 0]).tolist()),
            }
        )

    mo.vstack(
        [
            mo.md("## DBSCAN : effet de eps"),
            mo.md(
                "`eps` est le rayon du voisinage ; un point est *central* s'il y trouve au moins 5 points, lui compris."
            ),
            mo.plain_text("\n".join(_textes)),
            tableau(pd.DataFrame(_lignes)),
            mo.md(
                "Quand eps augmente, le bruit diminue (12,2 % à 0,8 %) et les zones denses finissent par se rejoindre. "
                "**Peu de bruit ne signifie pas meilleur résultat** : à 1,0, tout le monde est dans un seul groupe."
            ),
        ]
    )
    return (etiquettes,)


@app.cell
def _(df, etiquettes, mo, tableau, variables):
    resultat = df.copy()
    resultat["cluster_dbscan"] = etiquettes[0.7]
    _propre = resultat[variables].where(resultat[variables] >= 0)
    profil_dbscan = _propre.groupby(resultat["cluster_dbscan"]).median().round(1)
    profil_dbscan.insert(
        0, "effectif", resultat["cluster_dbscan"].value_counts().sort_index()
    )

    mo.vstack(
        [
            mo.md("## Configuration imposée : eps = 0,7"),
            tableau(profil_dbscan.reset_index()),
            mo.md(
                "- **Groupe 0 (630 clients)** : la quasi-totalité de la base. Sa médiane mélange des comportements très différents.\n"
                "- **Groupe 1 (6 clients)** : gros panier, rares commandes, dernier achat à plus de 3 mois.\n"
                "- **Bruit (-1, 14 clients)** : surtout des clients éloignés depuis deux mois, dont le panier de 350 000 FCFA. "
                "Atypique ne veut pas dire erroné."
            ),
        ]
    )
    return


@app.cell
def _(df, etiquettes, mo, tableau, variables):
    _propre = df[variables].where(df[variables] >= 0)
    _profil = _propre.groupby(etiquettes[0.35]).median().round(1)
    _profil.insert(0, "effectif", df.groupby(etiquettes[0.35]).size())

    mo.vstack(
        [
            mo.md("## Une lecture plus fine : eps = 0,35"),
            tableau(_profil.rename_axis("groupe").reset_index()),
            mo.md(
                "En resserrant le voisinage, DBSCAN retrouve **les deux profils principaux de Ward** : "
                "réguliers à petit panier (427) et occasionnels à gros panier (144). "
                "Le prix à payer est 12 % de clients non classés. "
                "À 0,7, quelques points intermédiaires suffisent à relier les deux masses."
            ),
        ]
    )
    return


@app.cell
def _(df, etiquettes, labh, mo, plt, variables):
    _propre = df[variables].where(df[variables] >= 0)
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    _cas = [
        ("Ward, 3 groupes", labh),
        ("DBSCAN, eps=0,7", etiquettes[0.7]),
        ("DBSCAN, eps=0,35", etiquettes[0.35]),
    ]
    _couleurs = {-1: "#bbbbbb", 0: "#2b6c8f", 1: "#e08a1e", 2: "#b3263e"}
    for _ax, (_titre, _lab) in zip(_axes, _cas):
        for _k in sorted(set(_lab)):
            _m = _lab == _k
            _ax.scatter(
                _propre.loc[_m, variables[1]],
                _propre.loc[_m, variables[0]],
                s=12,
                alpha=0.6,
                color=_couleurs[_k],
                label="bruit" if _k == -1 else f"groupe {_k}",
            )
        _ax.set_title(_titre)
        _ax.set_xlabel("Commandes par mois")
        _ax.set_yscale("log")
        _ax.legend(frameon=False, fontsize=8)
    _axes[0].set_ylabel("Panier moyen (FCFA, log)")
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md("## Comparaison visuelle"),
            _fig,
            mo.md(
                "Projection sur deux des trois variables. Ward partitionne tous les clients ; "
                "DBSCAN suit la densité et peut s'abstenir. La récence, absente ici, explique les points qui semblent mal placés."
            ),
        ]
    )
    return


@app.cell
def _(
    AgglomerativeClustering,
    SimpleImputer,
    StandardScaler,
    df,
    mo,
    pd,
    tableau,
    variables,
):
    _base = df[variables].where(df[variables] >= 0)
    _base = _base[~(_base[variables[0]] > 100_000)]
    _Z = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(_base)
    )
    _lab = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(_Z)
    _profil = _base.groupby(_lab).median().round(1)
    _profil.insert(0, "effectif", pd.Series(_lab).value_counts().sort_index())

    mo.vstack(
        [
            mo.md("## Test de sensibilité : Ward sans le client atypique"),
            tableau(_profil.rename_axis("groupe").reset_index()),
            mo.md(
                "Retirer **une seule ligne sur 650** fait apparaître trois segments exploitables :\n\n"
                "- 457 réguliers à petit panier ;\n"
                "- 174 occasionnels à gros panier, encore actifs ;\n"
                "- 18 clients à gros panier, inactifs depuis environ 3 mois.\n\n"
                "Ce test complète la consigne sans la remplacer."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ward ou DBSCAN ?

    | | Ward | DBSCAN |
    |---|---|---|
    | Principe | fusions successives, variance minimale | régions denses connectées |
    | Nombre de groupes | fixé (ici 3) | déduit de `eps` et `min_samples` |
    | Clients atypiques | affectés à un groupe, ou isolés dans le leur | étiquetés bruit |
    | Point faible ici | un extrême occupe un groupe entier | très sensible à `eps` |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions et actions proposées

    | Segment | Piste commerciale à tester |
    |---|---|
    | Réguliers, petit panier | fidélisation, offres groupées pour élever le panier |
    | Occasionnels, gros panier | relances pour augmenter la fréquence, enquête de satisfaction |
    | Gros panier, inactifs | campagne de réactivation ciblée |
    | Panier de 350 000 FCFA | vérifier la saisie ou le type de client |

    **Limites :** trois variables seulement, un instantané sans historique, des valeurs imputées,
    et des groupes qui dépendent des paramètres. Ces segments sont des hypothèses à valider sur le terrain.
    """)
    return


if __name__ == "__main__":
    app.run()

# Segmentation de la clientèle Jokkobi : rapport d'analyse

## Synthèse

Deux comportements dominent la base : des clients réguliers à petit panier (environ deux tiers) et des clients occasionnels à gros panier (environ un tiers). Un petit sous-ensemble de gros paniers inactifs apparaît quand on neutralise une valeur extrême. Les trois groupes demandés avec Ward sont, sur les données telles quelles, deux segments et un client isolé.

## 1. Données et préparation

Le fichier contient 652 lignes et 7 colonnes. Nous retenons le montant moyen par commande, la fréquence mensuelle et la récence, soit les trois dimensions classiques d'une analyse RFM.

| Traitement | Résultat |
|---|---|
| Suppression des doublons exacts | 2 lignes, 650 clients restants |
| Valeurs négatives rendues manquantes | 1 panier, 1 nombre de commandes |
| Manquants après conversion | 21 paniers, 21 nombres de commandes, 0 récence |
| Imputation | médiane (13 482 FCFA ; 8 commandes) |
| Standardisation | matrice de dimensions (650, 3) |

**Doublons.** Une ligne répétée donne un poids double à un client et augmente artificiellement la densité locale. Deux lignes identiques sont la même saisie répétée ; deux lignes d'un même client peuvent différer (dates, mises à jour) et demanderaient une règle d'agrégation. Ici, il y a 650 identifiants pour 650 lignes après nettoyage.

**Manquants.** Supprimer toute ligne incomplète ferait perdre 42 clients (6,5 %) alors que deux de leurs variables sur trois sont connues.

**Valeurs invalides.** `errors="coerce"` remplace par `NaN` toute valeur non convertible en nombre. Un montant, un effectif ou un délai négatif n'a pas de sens ; pour une autre variable (un solde, par exemple), il pourrait être légitime. La règle découle donc du métier.

**Imputation et échelle.** Les algorithmes ne calculent pas de distance avec des valeurs manquantes. La médiane résiste aux extrêmes (moyenne du panier : 18 942 FCFA). La standardisation ramène chaque variable à une moyenne nulle et un écart type de 1 ; sans elle, les montants en FCFA domineraient les distances. `Xs.shape = (650, 3)` signifie 650 observations et 3 variables.

## 2. Clustering hiérarchique (Ward)

Chaque client part seul, ce qui ne présuppose aucun regroupement. Les deux groupes les plus proches fusionnent à chaque étape jusqu'à n'en former qu'un. Ward choisit la fusion qui augmente le moins l'inertie intra-groupe.

### Dendrogramme

Une fusion réunit deux groupes ; sa hauteur mesure leur dissemblance, ici le coût en inertie. Un saut important signale que l'on réunit des ensembles bien distincts. L'affichage `lastp` ne montre que les 20 dernières branches, les fusions antérieures étant résumées par des effectifs.

La dernière fusion (38,4) sépare nettement les gros paniers des petits. Les hauteurs suivantes (24,2 ; 21,7 ; 20,3) sont proches. Le client extrême (feuille 55) reste seul jusqu'à 24,2. Le dendrogramme suggère d'abord deux groupes et **ne démontre pas que trois soit le meilleur choix** ; il faut le compléter par l'examen des profils, la stabilité et l'utilité métier.

### Partition en trois groupes

Le nombre trois est fixé par la consigne. Les numéros 0, 1 et 2 sont arbitraires et les effectifs seuls ne disent rien des comportements.

| Groupe | Effectif | Panier médian (FCFA) | Commandes / mois | Jours depuis l'achat | Satisfaction médiane |
|---|---:|---:|---:|---:|---:|
| 1 | 429 (66,0 %) | 8 949 | 10 | 5 | 4,2 |
| 0 | 220 (33,8 %) | 36 107 | 3 | 23 | 3,6 |
| 2 | 1 (0,2 %) | 350 000 | 8 | 1 | 4,4 |

Le groupe 2 est le client JB-00056. Il s'agit d'une valeur à vérifier (erreur de saisie, client professionnel ?), pas d'un segment.

## 3. DBSCAN

### Distances au cinquième voisin

Cette distance est le rayon nécessaire pour réunir 5 points (le client compris) : petite en zone dense, grande en zone isolée. La courbe reste basse (90 % des valeurs sous 0,45) puis se redresse entre 0,5 et 1. Un changement de pente marque le passage vers les points isolés, mais il est progressif et dépend de la lecture : il ne fournit pas de valeur optimale.

### Sensibilité à eps (min_samples = 5)

`eps` est le rayon du voisinage. `min_samples=5` exige 5 points, lui compris, pour qu'un point soit central.

| eps | Groupes | Tailles | Bruit |
|---:|---:|---|---:|
| 0,35 | 2 | 427 ; 144 | 12,2 % |
| 0,5 | 1 | 617 | 5,1 % |
| 0,7 | 2 | 630 ; 6 | 2,2 % |
| 1,0 | 1 | 645 | 0,8 % |

En augmentant `eps`, les voisinages s'élargissent : le bruit recule et des régions auparavant séparées se rejoignent par des points intermédiaires. Le nombre de groupes n'évolue pas de façon monotone (2, 1, 2, 1). Un bruit faible n'indique pas une meilleure segmentation.

### Profils avec eps = 0,7 (configuration imposée)

| Étiquette | Effectif | Panier médian (FCFA) | Commandes / mois | Jours depuis l'achat |
|---:|---:|---:|---:|---:|
| -1 | 14 | 28 266 | 7 | 63 |
| 0 | 630 | 13 276 | 8 | 8 |
| 1 | 6 | 38 205 | 2 | 94,5 |

Cette configuration isole des cas particuliers mais ne segmente pas la clientèle. Le groupe 1 réunit des gros paniers inactifs ; le groupe 0 mélange tout le reste.

### Configuration la plus informative : eps = 0,35

| Étiquette | Effectif | Panier médian (FCFA) | Commandes / mois | Jours depuis l'achat |
|---:|---:|---:|---:|---:|
| -1 | 79 | 34 195 | 4 | 39 |
| 0 | 427 | 8 439 | 10 | 5 |
| 1 | 144 | 36 347,5 | 3 | 14 |

Les deux profils principaux de Ward réapparaissent avec une méthode différente, ce qui renforce leur crédibilité. La contrepartie est un bruit de 12,2 %, composé surtout de gros paniers moins récents.

**Lecture des profils.** Les médianes sont calculées sur les variables d'origine, qui seules gardent des unités interprétables, et résistent aux extrêmes. Les achats fréquents se lisent sur une médiane élevée de commandes, le décrochage sur une récence élevée. L'étiquette -1 désigne le bruit : des clients atypiques, pas nécessairement des erreurs.

## 4. Comparaison des méthodes

Ward construit une hiérarchie et impose ici trois groupes ; chaque client est affecté. DBSCAN relie des régions denses, déduit le nombre de groupes de ses paramètres et peut déclarer des observations comme bruit. Leurs critères diffèrent (compacité contre continuité de densité), d'où des partitions différentes. Un numéro de groupe n'a aucun sens commercial avant examen de ses caractéristiques.

## 5. Test de sensibilité

Sans le client à 350 000 FCFA, Ward à trois groupes donne :

| Segment | Effectif | Panier médian (FCFA) | Commandes / mois | Jours depuis l'achat |
|---|---:|---:|---:|---:|
| Réguliers, petit panier | 457 | 8 426 | 10 | 6 |
| Occasionnels, gros panier | 174 | 36 780,5 | 3 | 17 |
| Gros panier, inactifs | 18 | 38 836 | 3 | 92 |

Une seule observation suffit à modifier la partition. Ce résultat plaide pour vérifier les valeurs extrêmes avant tout usage opérationnel.

## 6. Recommandations

1. Vérifier le panier du client JB-00056.
2. Réguliers : tester des offres groupées pour augmenter le panier.
3. Gros paniers occasionnels : travailler la fréquence et comprendre leur satisfaction plus faible.
4. Gros paniers inactifs : lancer une campagne de réactivation et mesurer le retour face à un groupe témoin.

## 7. Limites et précautions

- Trois variables seulement, observées à un instant donné, sans historique ni marge.
- L'imputation par la médiane concerne 42 clients et peut rapprocher artificiellement certains du centre.
- Les zéros commande par mois (10 clients) restent à définir avec le métier.
- Les résultats dépendent de la standardisation, de `eps`, de `min_samples` (non exploré) et des valeurs extrêmes.
- La différence de satisfaction est descriptive ; elle n'établit aucune causalité.

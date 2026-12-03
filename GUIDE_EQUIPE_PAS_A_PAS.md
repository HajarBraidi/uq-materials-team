---
title: "Guide pas à pas — travail d'équipe sur matbench_expt_gap"
subtitle: "Projet G8 · 4 modèles, une incertitude commune, puis la virtualisation"
date: "Décembre 2026"
---

# 0. L'idée en une minute

Chaque membre entraîne **un modèle qui prédit le gap et son incertitude** (μ et σ). Pour pouvoir rassembler les 4 modèles, tout le monde doit utiliser exactement :

1. **les mêmes données** : `data/expt_gap_magpie.csv` (4 604 matériaux, 132 descripteurs Magpie, cible `gap_expt` en eV) ;
2. **les mêmes découpages** train/val/test : `data/splits.json` (seeds 0, 1, 2, 3) ;
3. **le même format de sortie** : un fichier `outputs/<modele>/pred_<modele>_seed<k>.csv` par seed, avec les colonnes `row_index, subset, y_true, mu, sigma`.

Ensuite, un seul script (`merge_and_evaluate.py`) compare les 4 modèles et construit **l'ensemble de l'équipe**. La partie virtualisation (Docker, exécution séquentielle et parallèle, mesures CPU/RAM/temps) réutilise les mêmes données et les mêmes découpages. Elle est déjà prête dans le prototype `uq-infra`.

| Membre | Modèle | Type d'incertitude |
|---|---|---|
| Hajar | Random Forest (référence) | écart entre les 200 arbres |
| Membre 2 | Ensemble bootstrap de Gradient Boosting | Monte Carlo par rééchantillonnage |
| Membre 3 | Deep ensemble de MLP | désaccord entre 5 réseaux |
| Membre 4 | Réseau avec MC dropout | Monte Carlo sur le dropout |

*(Répartition suggérée : changez-la si l'équipe a déjà décidé autre chose.)*

# 1. Où travailler (rien à installer sur Windows 10)

| Outil | À quoi il sert | Pourquoi |
|---|---|---|
| **Google Colab** (colab.research.google.com) | exécuter les notebooks | gratuit, tourne dans le navigateur, aucun stockage sur ton PC |
| **GitHub** (github.com), un dépôt partagé | ranger le code, les données et les résultats de chacun | gratuit, historique de toutes les versions, Colab ouvre les notebooks directement depuis GitHub |
| *(alternative)* un dossier Google Drive partagé | si l'équipe ne veut pas de GitHub | plus simple, mais sans historique ni vérification |

Il vous faut seulement un compte Google (pour Colab) et un compte GitHub par personne.

# 2. Créer l'espace de l'équipe (une seule personne, 10 minutes)

1. Sur github.com : **New repository**, nom `uq-materials-team`, coche *Add a README*, puis **Create**. Un dépôt privé convient aussi : il faudra alors un jeton d'accès pour le cloner dans Colab, donc commencez en public si les données ne posent pas de problème (elles sont publiques).
2. Ajoute les 3 autres membres : *Settings → Collaborators → Add people*.
3. Dépose le kit : *Add file → Upload files*, puis glisse **tout le contenu** du dossier `team_kit/` :
   * `data/expt_gap_magpie.csv` et `data/splits.json` (mets-les dans un dossier `data/` : tape `data/` devant le nom, ou dépose le dossier entier) ;
   * `uq_common.py`, `merge_and_evaluate.py` ;
   * `01_random_forest_Hajar.ipynb`, `02_modele_equipe_TEMPLATE.ipynb`, `03_rassembler_les_modeles.ipynb` ;
   * ce guide.
4. Clique sur **Commit changes**.

# 3. Ta partie : le Random Forest, étape par étape

1. Va sur colab.research.google.com, puis *Fichier → Ouvrir un notebook → onglet GitHub*. Colle l'adresse du dépôt et choisis `01_random_forest_Hajar.ipynb`.
   *(Sans GitHub : onglet **Importer**, puis choisis le fichier `.ipynb`.)*
2. Dans la 1re cellule de code, remplace `REPO_URL` par l'adresse de votre dépôt, par exemple `https://github.com/ton-pseudo/uq-materials-team.git`.
3. Clique sur *Exécution → Tout exécuter*. Le tout prend environ 1 à 3 minutes sur Colab gratuit.
4. Lis les résultats à chaque étape :
   * **Étape 2** : 53 % des matériaux ont un gap de 0 eV (les métaux). Un modèle naïf fait une MAE de 1,14 eV.
   * **Étape 3** : la précision de la Random Forest. Lors de notre essai, la MAE sur le test était d'environ 0,47 eV.
   * **Étape 4** : la qualité de l'incertitude, avec σ brut et σ recalibré, et deux graphiques.
   * **Étape 5** : les 4 seeds, la moyenne ± écart-type, et les fichiers de sortie.
5. **Étape 6** : un zip est téléchargé. Sur GitHub, fais *Add file → Upload files* et dépose les 5 fichiers de `outputs/random_forest/` dans `outputs/random_forest/`, puis *Commit*.
6. Pour ton rapport, note les chiffres de l'étape 5 et garde les deux figures de l'étape 4 (clic droit, puis *Enregistrer l'image*).

**Si Colab affiche une erreur :**

| Message | Solution |
|---|---|
| `fatal: repository not found` | l'adresse `REPO_URL` est fausse, ou le dépôt est privé |
| `FileNotFoundError: data/expt_gap_magpie.csv` | le CSV n'est pas dans le dossier `data/` du dépôt |
| `... rows do not match splits.json` | tu n'as pas utilisé `splits[seed]` : ne modifie pas le découpage |
| La session se déconnecte | *Exécution → Tout exécuter* à nouveau (Colab efface tout après une longue inactivité) |

# 4. Ce que font les 3 autres membres

Chacun ouvre `02_modele_equipe_TEMPLATE.ipynb` dans Colab, puis :

1. change `REPO_URL` ;
2. à l'étape 3, garde l'exemple de sa méthode (A = Gradient Boosting bootstrap, B = deep ensemble MLP, C = MC dropout), et adapte `MODEL_NAME` et son prénom à l'étape 5 ;
3. fait *Tout exécuter*, puis dépose `outputs/<son_modele>/` sur GitHub.

**Règle d'or :** ne jamais modifier `splits.json`, le CSV ou `uq_common.py`. On peut changer les hyperparamètres du modèle, mais la fonction doit toujours renvoyer μ et σ > 0 en eV.

# 5. Rassembler le travail et calculer l'incertitude commune

Quand les 4 dossiers sont dans `outputs/` sur GitHub, n'importe qui ouvre `03_rassembler_les_modeles.ipynb` dans Colab, change `REPO_URL`, puis fait *Tout exécuter*. Le script :

1. **vérifie** chaque fichier (bonnes colonnes, bons découpages, σ > 0) et rejette ceux qui ne respectent pas le format ;
2. **compare** les modèles avec deux tableaux séparés, comme le demande le sujet : la **précision** (MAE, RMSE, R²) et la **qualité de l'incertitude** (NLL, calibration, couverture 68 %/95 %, σ brut et σ recalibré) ;
3. construit **l'ensemble de l'équipe**, c'est-à-dire la moyenne des 4 modèles :
   * μ_équipe = moyenne des μ ;
   * σ²_équipe = moyenne des σ² (incertitude de chaque modèle) + variance des μ (désaccord entre les modèles) ;
4. écrit `team_results/` : `summary_mean_sd.csv`, `metrics_per_seed.csv` et `calibration_team.png`, à mettre dans le rapport.

*Variante locale :* `python merge_and_evaluate.py --outputs outputs --data data --out team_results`.

# 6. Ensuite : la partie virtualisation

Le prototype `uq-infra` (Docker) exécute les 3 premiers modèles (Random Forest, Gradient Boosting bootstrap, deep ensemble MLP) sur **les mêmes découpages** :

* en séquentiel et en parallèle (1, 2 ou 4 conteneurs) ;
* avec deux configurations : petite (1 vCPU / 2 Go) et grande (2 vCPU / 4 Go) ;
* en mesurant le temps total et par expérience, le CPU, la RAM et le débit (expériences par minute).

Docker Desktop sous Windows 10 demande beaucoup d'espace disque (environ 5 à 10 Go). Comme ton stockage est limité, ne l'installe pas : les mesures ont été faites sur une machine virtuelle Linux, et le guide technique explique comment les reproduire. Pour la vidéo de démonstration, un membre qui a assez d'espace, ou une VM cloud gratuite, peut faire la partie Docker.

Comme les découpages sont identiques, les résultats de votre ensemble d'équipe et ceux des conteneurs sont directement comparables.

# 7. Planning conseillé

| Étape | Qui | Durée |
|---|---|---|
| Créer le dépôt et déposer le kit | 1 personne | 10 min |
| Exécuter son notebook et déposer ses sorties | chacun | 30 min à 1 h |
| Lancer `03_rassembler_les_modeles` | 1 personne | 5 min |
| Rédiger sa section du rapport (méthode, résultats, limites de son modèle) | chacun | — |
| Partie virtualisation et vidéo | toute l'équipe | — |

# uq-materials-team

Dépôt de l'équipe du projet **G8 : infrastructure virtualisée pour la quantification d'incertitude (UQ) en découverte de matériaux**.

**Objectif.** Prédire le **gap électronique expérimental** (en eV) de 4 604 matériaux à partir de leur composition chimique (jeu Matbench `matbench_expt_gap`). Chaque membre **choisit et entraîne un modèle** qui donne une prédiction ET une incertitude. Ensuite, on rassemble les 4 modèles en un « ensemble d'équipe ».

Tout se fait dans **Google Colab** : rien à installer sur votre ordinateur, il suffit d'un compte Google.

---

## 1. Contenu du dépôt

| Fichier / dossier | À quoi il sert | Faut-il le modifier ? |
|---|---|---|
| `data/expt_gap_magpie.csv` | Les données : 4 604 matériaux, 132 descripteurs Magpie, et la colonne cible `gap_expt` (eV). | Non |
| `data/splits.json` | Les découpages train / validation / test **communs** (4 découpages, seeds 0 à 3). Tout le monde utilise les mêmes, sinon on ne peut pas comparer ni rassembler les modèles. | Non |
| `uq_common.py` | Les fonctions communes : chargement des données, enregistrement des résultats au bon format, calcul des métriques. | Non |
| `01_random_forest_Hajar.ipynb` | Le modèle 1 (Random Forest), déjà fait par Hajar. Il sert d'exemple complet. | Non |
| `02_modele_equipe_TEMPLATE.ipynb` | **Le modèle de notebook pour les 3 autres membres**, avec 3 exemples prêts et la place pour votre propre modèle. | Oui, une copie chacun |
| `03_rassembler_les_modeles.ipynb` | Rassemble les 4 modèles et calcule l'incertitude de l'équipe. | Non |
| `merge_and_evaluate.py` | Le script utilisé par le notebook 03. | Non |
| `random_forest_outputs/` | Les résultats de Hajar (4 fichiers CSV et 1 JSON). | Non |

---

## 2. Choisir son modèle

**Chaque membre choisit librement le modèle qu'il applique aux données.** La seule condition : le modèle doit donner, pour chaque matériau, une prédiction **μ** et une incertitude **σ** (voir section 4).

**Idées de modèles :**

| Modèle | Comment il estime l'incertitude | Difficulté | Prêt dans le notebook 02 ? |
|---|---|---|---|
| Random Forest | dispersion entre les arbres | facile | déjà pris par Hajar (notebook 01) |
| Ensemble bootstrap de Gradient Boosting | dispersion entre des modèles entraînés sur des tirages bootstrap | facile | oui, exemple A |
| Deep ensemble de réseaux MLP | dispersion entre plusieurs réseaux | moyen | oui, exemple B |
| Réseau avec MC dropout (Monte Carlo) | dispersion de 100 prédictions avec dropout actif | moyen | oui, exemple C |
| Processus gaussien (`GaussianProcessRegressor`) | variance a posteriori du modèle | moyen | non, à écrire |
| Gradient Boosting quantile (quantiles 16 % et 84 %) | σ ≈ (q84 − q16) / 2 | moyen | non, à écrire |
| NGBoost (`pip install ngboost`) | prédit directement une loi normale (μ, σ) | moyen | non, à écrire |
| kNN | dispersion des gaps des k voisins les plus proches | facile | non, à écrire |

**Pour éviter les doublons**, annoncez votre choix à l'équipe et notez-le ici :

| Membre | Modèle choisi | `MODEL_NAME` | Dossier déposé |
|---|---|---|---|
| Hajar | Random Forest | `random_forest` | `random_forest_outputs/` ✅ |
| ________ | ________ | ________ | |
| ________ | ________ | ________ | |
| ________ | ________ | ________ | |

Le `MODEL_NAME` doit être **unique**, en minuscules, sans espaces ni accents (ex. `gaussian_process`). Il donne son nom à vos fichiers et à votre dossier.

Avoir des méthodes différentes rend l'ensemble de l'équipe plus intéressant, car les erreurs des différents modèles se compensent mieux.

---

## 3. Pas à pas pour les membres 2, 3 et 4

**Temps estimé : 20 à 30 minutes.** Le calcul lui-même prend quelques minutes au plus : sur notre machine de test (4 cœurs), il faut 4 à 12 s par découpage selon le modèle, et Colab gratuit peut être 2 à 3 fois plus lent.

### Étape 1 : ouvrir le notebook dans Colab
1. Allez sur <https://colab.research.google.com> et connectez-vous avec votre compte Google.
2. *Fichier → Ouvrir un notebook → onglet **GitHub***.
3. Collez l'adresse du dépôt : `https://github.com/HajarBraidi/uq-materials-team`, puis appuyez sur Entrée.
4. Cliquez sur **`02_modele_equipe_TEMPLATE.ipynb`**.
5. Tout de suite : *Fichier → **Enregistrer une copie dans Drive***. Renommez la copie, par exemple `02_<votre_modele>_Prenom.ipynb`. Travaillez **uniquement dans cette copie**.

### Étape 2 : récupérer le kit
Exécutez la première cellule de code (▶ ou Maj+Entrée). Elle télécharge le dépôt dans Colab (`/content/equipe`) et affiche `Dossier de travail : /content/equipe`.
Si Colab affiche « Avertissement : ce notebook n'a pas été créé par Google », cliquez sur *Exécuter quand même*.

### Étape 3 : mettre votre modèle (seule cellule à modifier)
Dans la cellule « Étape 3 — Votre modèle » :
* **Bootstrap GBM** : ne changez rien, l'exemple A est déjà actif.
* **Deep ensemble ou MC dropout** : décommentez l'exemple B ou C. Sélectionnez ses lignes, puis faites `Ctrl + /`. Gardez la ligne `np.clip(..., -5, 5)`, qui empêche le réseau de prédire des valeurs absurdes pour quelques matériaux aux descripteurs extrêmes.
* **Votre propre modèle** : remplacez l'exemple A par votre code, en gardant la même forme :

```python
MODEL_NAME = "gaussian_process"          # unique, minuscules, sans espaces
PARAMS = dict()                          # vos hyperparamètres (notés dans les résultats)

def fit_predict(X_train, y_train, X_eval_list, seed):
    model = ...                          # entraîner UNIQUEMENT sur X_train, y_train
    out = []
    for Xe in X_eval_list:               # X_eval_list = [X_val, X_test]
        mu, sigma = ...                  # prédiction et incertitude (eV), une valeur par ligne
        out.append((mu, np.maximum(sigma, 0.01 * np.std(y_train))))   # σ toujours > 0
    return out, model
```

Le reste du notebook (boucle sur les 4 découpages, métriques, enregistrement, zip) fonctionne alors tout seul.

### Étape 4 : tout exécuter
*Exécution → **Tout exécuter***. Le notebook entraîne votre modèle sur les 4 découpages (seeds 0 à 3), affiche la précision (MAE en eV) et la qualité de l'incertitude, puis enregistre les résultats dans `outputs/<MODEL_NAME>/`.
Dans la cellule de l'étape 5, remplacez `"VOTRE PRÉNOM"` par votre prénom.

### Étape 5 : déposer vos résultats sur GitHub
1. La dernière cellule télécharge un fichier `<MODEL_NAME>_outputs.zip` (moins de 1 Mo).
2. Sur votre ordinateur : clic droit sur le zip → **Extraire tout**. Vous obtenez un dossier `<MODEL_NAME>_outputs` qui contient 4 CSV et 1 JSON.
3. Sur la page du dépôt GitHub : **Add file → Upload files**, puis glissez **le dossier entier** dans la zone de dépôt.
4. En bas de la page, écrivez un message (par exemple « Résultats <votre modèle> »), puis cliquez sur **Commit changes**.
5. Vérifiez que votre dossier apparaît à la racine, à côté de `random_forest_outputs/`.

Pour déposer, il faut être **collaborateur** du dépôt. Envoyez votre nom d'utilisateur GitHub à Hajar. Elle vous ajoute via *Settings → Collaborators → Add people*, puis vous acceptez l'invitation reçue par e-mail. Sans compte GitHub, envoyez simplement le zip à Hajar, qui le déposera pour vous.

### Étape 6 (pour le rapport)
Notez les chiffres affichés par votre notebook (MAE, couverture à 68 % et 95 %, NLL) et le temps de calcul. Écrivez 5 à 10 lignes sur votre méthode : comment elle estime l'incertitude, ses avantages et ses limites.

---

## 4. Règles communes (indispensables)

Le modèle est libre, mais ces règles sont obligatoires pour que la fusion marche, **quel que soit le modèle** :

1. Utiliser **uniquement** `data/expt_gap_magpie.csv` et `data/splits.json`. Ne refaites pas votre propre découpage.
2. La fonction `fit_predict` renvoie, pour chaque matériau, une prédiction **μ** et une incertitude **σ > 0**, en eV.
3. Enregistrer avec `save_predictions`, qui vérifie le format automatiquement. Chaque fichier `pred_<modele>_seed<k>.csv` contient les colonnes `row_index, subset, y_true, mu, sigma`.
4. Fournir les **4 découpages** (seeds 0 à 3). Le notebook le fait automatiquement.
5. Un `MODEL_NAME` unique et un dossier `<MODEL_NAME>_outputs/` par personne, à la racine du dépôt. Ne modifiez pas les fichiers des autres.

---

## 5. Rassembler les 4 modèles (quand tout le monde a déposé)

N'importe quel membre peut le faire :
1. Dans Colab, ouvrez `03_rassembler_les_modeles.ipynb` depuis GitHub, comme à l'étape 1.
2. *Exécution → Tout exécuter*.

Le notebook :
* vérifie que chaque dossier respecte le format et les découpages communs ;
* compare les modèles : précision d'un côté, qualité de l'incertitude de l'autre ;
* construit l'**ensemble de l'équipe**, quels que soient les modèles choisis : μ = moyenne des μ, et σ² = moyenne des σ² + variance des μ (le désaccord entre modèles compte comme incertitude) ;
* produit le dossier `team_results/` (tableau `summary_mean_sd.csv` et figure `calibration_team.png`) pour le rapport.

Il fonctionne aussi avec 2 ou 3 modèles seulement : vous pouvez le tester avant que tout le monde ait fini.

**Ensuite :** l'étape « virtualisation » (conteneurs Docker, exécutions séquentielles et parallèles, mesures de CPU, mémoire et temps) utilise les mêmes modèles et les mêmes découpages. Elle est décrite dans le guide technique du projet.

---

## 6. Problèmes fréquents

| Problème | Solution |
|---|---|
| `FileNotFoundError: data/expt_gap_magpie.csv` | *Exécution → Redémarrer la session*, puis relancez la première cellule. Elle re-télécharge le dépôt. |
| « Le clonage a échoué » | Vérifiez que `REPO_URL` vaut `https://github.com/HajarBraidi/uq-materials-team.git`. |
| `REJECTED ... rows do not match splits.json` | Vous n'avez pas utilisé les découpages communs. Relancez le notebook sans modifier la partie chargement des données. |
| `sigma must be strictly positive` | Ajoutez un plancher : `np.maximum(sigma, 0.01 * np.std(y_train))`. |
| Le calcul est très long | Vérifiez que vous n'avez pas fortement augmenté `members`, `epochs` ou `passes`. Pour un essai rapide, réduisez-les, puis remettez les valeurs d'origine pour le résultat final. |
| Colab se déconnecte | Les fichiers de Colab sont effacés. Relancez *Tout exécuter* et téléchargez le zip dès la fin. |

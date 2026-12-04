# Exploration des embeddings DINOv3

Ce pipeline extrait le token CLS de DINOv3 pour les images du split `train`,
conserve l'alignement exact entre chaque vecteur et sa taxonomie jusqu'au genre,
puis crée une projection 2D interactive dans FiftyOne.

## Données attendues

Chaque image doit être directement placée dans un dossier nommé :

```text
phylum_class_order_family_genus_species/
```

Le dernier composant est nécessaire pour lire les dossiers existants, mais
l'expérience s'arrête au genre : l'espèce n'est pas exportée dans les
métadonnées et n'est pas utilisée comme label.

Le dataset actuel validé est :

```text
datasets/CLASSIFICATION/AQUA-IA_dataset_mars2026_splited/train
```

Attention : le dossier présent sur disque utilise `splited`, avec un seul `t`.

## 1. Validation sans DINOv3

Cette commande ne charge pas le modèle et n'écrit aucun résultat :

```bash
python classification/DINOv3/embedding_exploration/extract_embeddings.py --dry-run
```

## 2. Extraction

Le modèle par défaut est le même que celui du pipeline de classification :
`facebook/dinov3-vits16-pretrain-lvd1689m`. Il produit des CLS de dimension 384.

```bash
export HF_TOKEN="..."
python classification/DINOv3/embedding_exploration/extract_embeddings.py
```

Le batch par défaut est 64. En cas de mémoire GPU insuffisante :

```bash
python classification/DINOv3/embedding_exploration/extract_embeddings.py --batch-size 32
```

Une extraction interrompue peut être reprise sans casser l'alignement :

```bash
python classification/DINOv3/embedding_exploration/extract_embeddings.py --resume
```

Les résultats sont écrits dans :

```text
results/classification/dinov3_embeddings_mars2026_train/
├── embeddings.npy
├── metadata.csv
├── progress.json
└── run_config.json
```

`metadata.csv` contient `row_index`, les chemins d'image et les cinq niveaux
taxonomiques de `phylum` à `genus`. La ligne `i` correspond strictement à
`embeddings[i]`. Le champ `genus_label` contient le chemin hiérarchique complet
jusqu'au genre afin de distinguer les valeurs génériques comme `Genus` présentes
dans plusieurs familles.

## 3. FiftyOne

Après la fin de l'extraction :

```bash
python classification/DINOv3/embedding_exploration/visualize_fiftyone.py
```

Le script :

1. vérifie l'alignement entre `metadata.csv` et `embeddings.npy` ;
2. crée un dataset FiftyOne persistant ;
3. calcule une projection UMAP 2D ;
4. lance l'application FiftyOne.

Dans le panneau Embeddings, les points peuvent être colorés par `order`,
`family` ou `genus`. Une projection PCA ou t-SNE peut être créée via `--method
pca` ou `--method tsne`.

## 4. Exploration hiérarchique ciblée

Après la création du dataset FiftyOne principal, cette commande sélectionne les
deux ordres les plus représentés et recalcule des UMAP locales à chaque niveau :

```bash
python classification/DINOv3/embedding_exploration/visualize_hierarchy_fiftyone.py
```

Le script crée des vues sauvegardées `hierarchy_*` pour :

1. les deux principaux ordres, à colorer par `order` ;
2. chaque ordre séparément, à colorer par `family` ;
3. les deux familles multi-genres les plus représentées de chaque ordre, à
   colorer par `genus` ;
4. chacune de ces familles séparément pour inspecter finement ses genres.

Les embeddings DINOv3 existants sont réutilisés. Seules les projections UMAP
sont recalculées sur les sous-ensembles.

## 5. Baseline genre : DINOv3 gelé + tête linéaire + CE

La baseline minimale utilise le CLS DINOv3 gelé et entraîne uniquement une
tête linéaire avec une cross-entropy non pondérée. Il faut d'abord extraire les
embeddings des splits de validation et de test avec le même modèle :

```bash
.venv/bin/python -u classification/DINOv3/embedding_exploration/extract_embeddings.py \
  --train-dir datasets/CLASSIFICATION/AQUA-IA_dataset_mars2026_splited/val \
  --output-dir results/classification/dinov3_embeddings_mars2026_val \
  --batch-size 64

.venv/bin/python -u classification/DINOv3/embedding_exploration/extract_embeddings.py \
  --train-dir datasets/CLASSIFICATION/AQUA-IA_dataset_mars2026_splited/test \
  --output-dir results/classification/dinov3_embeddings_mars2026_test \
  --batch-size 64
```

Puis entraîner et évaluer la tête :

```bash
.venv/bin/python -u \
  classification/DINOv3/embedding_exploration/train_genus_linear_baseline.py
```

La sélection du meilleur checkpoint utilise le macro-F1 genre sur le split de
validation. Le split de test n'est évalué qu'après cette sélection. Les sorties
comprennent :

- accuracy, macro-F1 et balanced accuracy au niveau genre ;
- accuracy reconstruite à chaque niveau taxonomique ;
- proportion des erreurs restant dans la bonne famille, le bon ordre, etc. ;
- distance taxonomique moyenne des prédictions ;
- prédictions détaillées, matrice de confusion et figures pour la présentation.

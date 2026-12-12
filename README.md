# Dépistage automatique du paludisme sur cellules sanguines

Comparaison de CNN pré-entraînés (DenseNet121, EfficientNet-B0) et d'un CNN personnalisé léger
(convolutions séparables, connexions résiduelles, Squeeze-and-Excitation, Global Average Pooling)
sur la classification de cellules saines / infectées.

## Structure

```
malaria-detection/
├── README.md
├── requirements.txt
├── run_all.sh              # lance toutes les expériences (reprise automatique)
├── data/                   # raw/ (images) + splits/ (train/val/test.csv)
├── src/
│   ├── data.py             # Dataset, augmentations, splits par patient, déséquilibre
│   ├── models.py           # DenseNet121, EfficientNet-B0 (timm)
│   ├── custom_cnn.py       # CNN personnalisé (volet 2)
│   ├── train.py            # entraînement (--model X --regime Y --seed N)
│   ├── evaluate.py         # métriques, calibration, robustesse, OOD, coût, McNemar
│   └── gradcam.py          # Grad-CAM : galeries TP/FN/FP/TN + test de suppression
├── notebooks/              # exploration et analyse des résultats
├── outputs/                # checkpoints, prédictions, métriques, figures, logs
└── report/
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Nécessite `torch >= 2.3`. Un GPU est fortement recommandé pour les modèles pré-entraînés.

## Données

Jeu NIH « Cell Images for Detecting Malaria » (≈ 27 500 cellules, classes équilibrées) :

```
data/raw/
├── Parasitized/*.png
└── Uninfected/*.png
```

Création des splits (70 / 15 / 15), **une seule fois** :

```bash
python src/data.py --root data/raw --out data/splits
```

Le découpage se fait **par patient** (identifiant extrait du nom de fichier, partie avant `_IMG`)
pour éviter toute fuite de données. Si votre jeu de données nomme ses fichiers autrement,
adaptez `_patient_id()` dans `src/data.py`.

Test hors distribution (optionnel) : fournir un CSV `path,label` issu d'un autre jeu
(par ex. cellules recadrées depuis BBBC041) et le passer via `--ood_csv`.

## Test rapide avant de tout lancer

```bash
python src/train.py --model custom --seed 0 --epochs 2
python src/evaluate.py --run custom_scratch_seed0 --n_boot 50 --skip_robustness
python src/gradcam.py --run custom_scratch_seed0 --n 3 --n_deletion 10
```

## Lancer une expérience

```bash
# volet 1 : modèles pré-entraînés
python src/train.py --model densenet121     --regime frozen   --seed 0
python src/train.py --model efficientnet_b0 --regime finetune --seed 0

# volet 2 : CNN personnalisé
python src/train.py --model custom --seed 0
python src/train.py --model custom --seed 0 --no_se --tag no_se          # ablation
python src/train.py --model custom --seed 0 --train_pos_ratio 0.05 \
                    --loss focal --tag imb_focal                          # déséquilibre

# évaluation, interprétabilité, significativité
python src/evaluate.py --run custom_scratch_seed0
python src/gradcam.py  --run custom_scratch_seed0
python src/evaluate.py --compare custom_scratch_seed0 densenet121_finetune_seed0
```

Nom d'un run : `{modèle}_{régime}_seed{N}[_{tag}]`, par exemple `efficientnet_b0_finetune_seed2`.

## Tout lancer

```bash
bash run_all.sh
SEEDS="0 1 2" ABL_SEEDS="0" NW=8 OOD_CSV=data/splits/ood.csv bash run_all.sh   # variante
```

Contenu : 3 modèles × régimes × 5 graines, évaluation complète (robustesse, OOD, coût) et sur test
déséquilibré (5 % d'infectées), ablations du CNN personnalisé (SE, résiduelles, taille d'entrée,
gestion du déséquilibre), effet de la résolution 128 vs 224 sur les pré-entraînés, Grad-CAM et tests
de McNemar. Un run déjà terminé est sauté, on peut donc relancer après une interruption.

## Protocole commun

| Élément | Valeur |
|---|---|
| Split | 70 / 15 / 15 par patient, fixé dans `data/splits/` |
| Optimiseur | AdamW, weight decay 1e-4, warmup 1 epoch puis cosine |
| Époques | 30 max (10 en régime gelé), early stopping patience 7 sur AUC-PR de validation |
| Entrée | 224 (pré-entraînés), 96 (CNN perso) |
| LR | backbone 1e-4 / tête 1e-3 (pré-entraînés), 1e-3 (CNN perso) |
| Graines | 5 (moyenne ± écart-type) |
| Seuil de décision | réglé sur la validation pour une sensibilité cible de 95 % |

Métriques : sensibilité, spécificité, précision, F1, MCC, AUC-ROC, AUC-PR, ECE, Brier, IC95 % par
bootstrap, coût (paramètres, GFLOPs, latence CPU/GPU), chute sous dégradations (flou, bruit, JPEG,
décalage de couleur) et hors distribution.

## Sorties

```
outputs/checkpoints/{run}.pt
outputs/metrics/{run}_history.json            # courbes d'entraînement
outputs/metrics/{run}_eval.json               # résultats du test
outputs/metrics/{run}_eval_test_pos0.05.json  # test déséquilibré
outputs/metrics/{run}_gradcam.json            # test de suppression
outputs/metrics/mcnemar_{A}_vs_{B}.json
outputs/predictions/{run}_test.npz            # probabilités, labels, seuils
outputs/figures/gradcam_{run}_{TP|FN|FP|TN}.png
outputs/logs/
```

## Limites connues / à faire

- La **normalisation de coloration** (Macenko / Reinhard) n'est pas implémentée : seules des
  augmentations de couleur sont utilisées. L'ablation « avec / sans normalisation » reste à ajouter
  (`torchstain` dans `src/data.py`).
- La chaîne complète sur **frottis entiers** (segmentation des cellules, taux de parasitémie) n'est
  pas incluse.
- Pas de vérité terrain spatiale sur NIH : l'interprétabilité est évaluée par galeries et test de
  suppression, pas par IoU.
- Les notebooks d'exploration et d'analyse des résultats sont à écrire.
- Le code a été vérifié (syntaxe, fonctions de métriques sur données synthétiques, génération des
  commandes de `run_all.sh`) mais pas exécuté de bout en bout avec PyTorch et les vraies données :
  faire le test rapide ci-dessus en premier.
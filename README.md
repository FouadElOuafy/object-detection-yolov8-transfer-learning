# 🎯 Détection d'objets par Transfer Learning avec YOLOv8n

**Étude sur COCO128 — Sujet 2** · Module *Vision par ordinateur et apprentissage profond*
**Auteur :** Fouad El Ouafy

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.11-red) ![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-purple) ![Dataset](https://img.shields.io/badge/Dataset-COCO128-green)

---

## 📌 Sommaire
1. [Objectif](#-objectif)
2. [Qu'est-ce que la détection d'objets ?](#-quest-ce-que-la-détection-dobjets-)
3. [Dataset COCO128](#-dataset-coco128)
4. [Découpage train / validation / test](#-découpage-train--validation--test)
5. [YOLOv8n et Transfer Learning](#-yolov8n-et-transfer-learning)
6. [Configuration d'entraînement](#-configuration-dentraînement)
7. [Résultats de l'entraînement](#-résultats-de-lentraînement)
8. [Évaluation sur le test indépendant](#-évaluation-sur-le-test-indépendant)
9. [Prédictions visuelles](#-prédictions-visuelles)
10. [Analyse et limites](#-analyse-et-limites)
11. [Structure du dépôt](#-structure-du-dépôt)
12. [Exécution](#️-exécution)
13. [Références](#-références)

---

## 🎯 Objectif
Adapter (**fine-tuning**) un modèle **YOLOv8n préentraîné sur COCO** à la détection d'objets sur **COCO128**, puis évaluer ses performances (Precision, Recall, mAP@50, mAP@50-95), comparer le modèle **avant et après** fine-tuning, et visualiser ses prédictions.

> ⚠️ **YOLOv8n n'est pas entraîné depuis zéro** : il part des poids préentraînés `yolov8n.pt` (COCO).
> ⚠️ **COCO128 est un mini-dataset** (128 images) extrait de COCO, que les poids préentraînés ont déjà vu : l'évaluation est **exploratoire** et ne mesure pas une vraie généralisation.

## 🔍 Qu'est-ce que la détection d'objets ?
Trouver **quels objets** sont dans une image **et où** : chaque objet est décrit par une **boîte englobante** (bounding box), une **classe** et un **score de confiance**.

| Classification | Détection |
|---|---|
| *Qu'y a-t-il dans l'image ?* | *Quels objets, et où ?* |
| 1 étiquette pour toute l'image | N objets : boîte + classe + confiance |

## 🖼️ Dataset COCO128
128 images de COCO annotées pour **80 classes**. Annotations au **format YOLO** (un fichier `.txt` par image) :
```
class_id  x_center  y_center  width  height     # valeurs normalisées entre 0 et 1
```
- 128 images, 126 fichiers d'annotations (2 images sans objet annoté), **929 objets** au total.

![Images originales](images/01_images_originales.png)
![Ground truth](images/02_ground_truth.png)
![Statistiques du dataset](images/03_statistiques_dataset.png)

## ✂️ Découpage train / validation / test
Découpage **reproductible au niveau des images** (graine = 42), **sans aucune image commune** entre les ensembles (vérifié par le code) :

| Ensemble | Images | Fichiers labels | Objets annotés |
|---|---|---|---|
| Entraînement (≈70 %) | 89 | 87 | 738 |
| Validation (≈15 %) | 19 | 19 | 85 |
| Test (≈15 %) | 20 | 20 | 106 |

## 🧠 YOLOv8n et Transfer Learning
**YOLO = You Only Look Once** : détecteur *single-stage* qui prédit boîtes, classes et confiances en **un seul passage** dans le réseau.

![Architecture YOLO](images/04_architecture_yolo.png)

- **Backbone** : extrait les caractéristiques de l'image.
- **Neck** : fusionne plusieurs échelles (petits et grands objets).
- **Detection Head** : prédit boîte, classe et confiance (tête découplée, *anchor-free*).
- **NMS** (Non-Maximum Suppression) : supprime les boîtes en double.

**Transfer Learning :** on part des poids COCO de `yolov8n.pt` (≈3,15 M de paramètres, 72 couches, 8,7 GFLOPs après fusion) et on **fine-tune** sur notre découpage de COCO128.

![Exemple multi-objets](images/05_exemple_multi_objets.png)
![YOLOv8n préentraîné](images/06_yolov8n_preentraine_exemple.png)

## ⚙️ Configuration d'entraînement
| Paramètre | Valeur |
|---|---|
| Modèle | `yolov8n.pt` (préentraîné COCO) |
| Taille d'image | 640 |
| Batch | 8 |
| Époques maximales | 20 |
| EarlyStopping | patience = 10 |
| Précision mixte (AMP) | Oui |
| Graine | 42 |
| Matériel | Kaggle — Tesla T4 (≈15 Go) |
| Logiciels | Python 3.13, PyTorch 2.11 (CUDA 13.0), Ultralytics 8.4.235 |

## 📉 Résultats de l'entraînement
L'entraînement s'est **arrêté automatiquement après 11 époques** (≈0,54 min) : **aucune amélioration** sur la validation pendant 10 époques. Le **meilleur modèle (`best.pt`) correspond à l'époque 1**.

| Époque | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| **1 (meilleure)** | 0.631 | 0.729 | **0.763** | **0.607** |
| 2 | 0.633 | 0.729 | 0.761 | 0.587 |
| 3 | 0.520 | 0.738 | 0.739 | 0.567 |
| 4 | 0.521 | 0.748 | 0.742 | 0.565 |
| 5 | 0.629 | 0.633 | 0.745 | 0.575 |
| 6 | 0.552 | 0.665 | 0.743 | 0.572 |
| 7 | 0.628 | 0.614 | 0.711 | 0.545 |
| 8 | 0.514 | 0.654 | 0.705 | 0.544 |
| 9 | 0.579 | 0.650 | 0.697 | 0.536 |
| 10 | 0.575 | 0.621 | 0.692 | 0.529 |
| 11 | 0.583 | 0.621 | 0.700 | 0.530 |

![Courbes d'entraînement](images/07_courbes_entrainement.png)

Les pertes d'entraînement (box, classification, DFL) restent élevées et irrégulières, tandis que les pertes de **validation augmentent légèrement** au fil des époques et que mAP@50 / mAP@50-95 **diminuent** : continuer à entraîner sur seulement 89 images ne **améliore pas** le modèle préentraîné.

Courbes générées par Ultralytics :
![Résultats Ultralytics](images/08_ultralytics_results.png)
![Matrice de confusion normalisée](images/09_matrice_confusion_normalisee.png)

## 🏆 Évaluation sur le test indépendant
**IoU (Intersection over Union)** = aire d'intersection / aire d'union entre la boîte prédite et la boîte réelle. Une détection est comptée correcte à **IoU ≥ 0,5** (mAP@50) ; **mAP@50-95** moyenne les seuils de 0,5 à 0,95 (plus strict).

![Illustration IoU](images/10_illustration_iou.png)

**Test : 20 images, 106 objets** (jamais utilisés pour l'entraînement ni la validation).

| Modèle | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| YOLOv8n préentraîné (avant fine-tuning) | 0.5897 | **0.7149** | 0.7598 | 0.6086 |
| **YOLOv8n fine-tuné (`best.pt`)** | **0.6423** | 0.6690 | **0.7620** | **0.6168** |
| *Variation* | +0.0526 | −0.0459 | +0.0022 | +0.0082 |

Vitesse d'inférence mesurée sur Tesla T4 : ≈12,7 ms/image (fine-tuné) et ≈9,3 ms/image (préentraîné).

![Métriques avant/après](images/11_metriques_test_avant_apres.png)

### Performance par classe (AP@50, split test)
Seules 34 classes sont présentes dans le test ; **la plupart n'ont que 1 à 3 exemples**, donc ces valeurs sont **très instables**. Détail complet : [`results/per_class_test_metrics.csv`](results/per_class_test_metrics.csv).

| Classe | Objets test | AP@50 |
|---|---|---|
| elephant | 7 | 1.000 |
| knife | 5 | 0.967 |
| bird | 8 | 0.848 |
| person | 27 | 0.703 |
| bottle | 3 | 0.543 |
| book | 16 | 0.419 |
| car | 4 | 0.397 |
| skateboard | 3 | 0.337 |
| sports ball | 1 | 0.000 |
| mouse | 1 | 0.000 |

![AP50 par classe](images/12_ap50_par_classe.png)

## 👁️ Prédictions visuelles
Comparaison **Ground Truth (vert)** vs **Prédiction (rouge, avec classe et confiance)** sur des images du test, au seuil de confiance 0,25 et IoU ≥ 0,5.

**Bilan global sur le test :** 59 détections correctes (TP), 21 fausses alarmes (FP), 47 objets manqués (FN) → précision 0,738 et rappel 0,557 *à ce seuil de confiance* (ces valeurs diffèrent des métriques Ultralytics, qui sont calculées sur toute la courbe de confiance). Détail par image : [`results/test_tp_fp_fn_per_image.csv`](results/test_tp_fp_fn_per_image.csv).

### ✅ Détections réussies
![Prédictions réussies](images/13_predictions_reussies.png)

### ⚠️ Erreurs (objets manqués / fausses alarmes)
![Prédictions avec erreurs](images/14_predictions_erreurs.png)

### 🔬 Test sur une image
![Prédiction sur une image](images/15_prediction_nouvelle_image.png)

## 🧾 Analyse et limites
- **Le fine-tuning n'apporte qu'un gain négligeable.** Sur le test, mAP@50 passe de 0,7598 à 0,7620 (+0,0022) et mAP@50-95 de 0,6086 à 0,6168 (+0,0082) : des écarts aussi faibles, mesurés sur seulement 20 images, ne sont **pas significatifs**. La précision augmente (0,59 → 0,64) mais le rappel diminue (0,71 → 0,67).
- **Le meilleur modèle est celui de l'époque 1.** Ensuite, mAP@50 et mAP@50-95 de validation baissent et l'EarlyStopping interrompt l'entraînement à l'époque 11 : le modèle préentraîné était déjà très bon sur ces classes, et plusieurs époques sur 89 images ne l'améliorent pas.
- **Les scores sont optimistes.** COCO128 est un sous-ensemble de COCO, que `yolov8n.pt` a déjà vu pendant son préentraînement : ces résultats ne prouvent donc pas une généralisation à des images inédites.
- **Classes bien détectées :** objets distincts et fréquents ou visuellement nets (elephant, bus, motorcycle, knife…). **Classes difficiles :** objets petits ou rares (sports ball, mouse, banana ; book et car avec un AP@50 inférieur à 0,45).
- **Erreurs :** les images les plus difficiles sont celles avec beaucoup d'objets (ex. `000000000643.jpg` : 20 objets réels, 4 détectés ; `000000000641.jpg` : 12 objets réels, 3 détections), et une image avec beaucoup de fausses alarmes (`000000000142.jpg` : 4 objets réels, 9 détections).
- **Pistes d'amélioration :** dataset plus grand et indépendant du préentraînement, comparaison de plusieurs graines et de plusieurs tailles de modèle (YOLOv8s/m), augmentation de données, réglage du taux d'apprentissage ou gel partiel du backbone, plus d'images de test.

## 📁 Structure du dépôt
```
.
├── Object_Detection_YOLOv8n_COCO128.ipynb   # notebook exécuté (code + résultats)
├── requirements.txt
├── images/                                   # figures extraites du notebook (15 PNG)
├── results/
│   ├── test_metrics_comparison.csv           # avant / après fine-tuning
│   ├── validation_par_epoque.csv             # métriques de validation par époque
│   ├── per_class_test_metrics.csv            # AP par classe
│   └── test_tp_fp_fn_per_image.csv           # TP / FP / FN par image
├── models/                                   # y placer best.pt (≈6,5 Mo), voir ci-dessous
└── README.md
```
> Le fichier `best.pt` (≈6,5 Mo) est généré par le notebook (`outputs_yolo/best.pt` dans la sortie Kaggle) ; il peut être placé dans `models/` si vous souhaitez le versionner.

## ▶️ Exécution
### Sur Kaggle (recommandé)
1. File → Import Notebook → choisir le notebook.
2. *Session options* : **GPU T4 x2**, **Internet : On**.
3. (Optionnel) *Add Input* → dataset **ultralytics/coco128**, sinon téléchargement automatique.
4. **Run All**, puis *Save Version* pour récupérer les sorties (`best.pt`, figures, CSV).

### En local (VS Code)
```bash
python -m venv venv
venv\Scripts\activate          # Windows (Mac/Linux : source venv/bin/activate)
pip install -r requirements.txt
```
Ouvrir le notebook, choisir le kernel `venv`, puis **Run All** (un GPU est fortement recommandé).

## 📚 Références
1. Redmon, Divvala, Girshick & Farhadi (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR. arXiv:1506.02640
2. Jocher, Chaurasia & Qiu (2023). *Ultralytics YOLOv8.* https://github.com/ultralytics/ultralytics
3. Lin et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV. arXiv:1405.0312
4. COCO128 : https://docs.ultralytics.com/datasets/detect/coco128/ · https://www.kaggle.com/datasets/ultralytics/coco128

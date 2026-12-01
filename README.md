# 🩺 Classification de lésions cutanées : bénin ou malin

Projet de **Deep Learning** qui classe des images dermoscopiques de lésions de la peau en **bénignes** ou **malignes**, en comparant un CNN construit *from scratch*, deux modèles en *transfer learning* (**ResNet50**, **EfficientNetB0**) et un **ensemble pondéré**.

📓 **Notebook :** [`skin_lesion_classification.ipynb`](skin_lesion_classification.ipynb)

---

## 📊 Résultats (jeu de test : 660 images)

| Modèle | Accuracy | AUC | Rappel (malin) |
|---|---|---|---|
| CNN from scratch | 0,55 | 0,80 | 0,00 |
| **ResNet50** | **0,88** | 0,95 | **0,88** |
| EfficientNetB0 | 0,83 | 0,93 | 0,73 |
| **Ensemble pondéré** | 0,87 | **0,95** | 0,86 |

➡️ Le **transfer learning** surpasse nettement le CNN from scratch sur ce petit jeu de données. L'ensemble obtient la meilleure AUC (0,951).

---

## 🔧 Démarche

1. **Données :** [*Skin Cancer: Malignant vs. Benign*](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) (archive ISIC) : 2 637 images d'entraînement et 660 de test.
2. **Déséquilibre des classes :** poids de classe calculés automatiquement (`compute_class_weight`).
3. **Augmentation des données :** rotations, décalages, retournements, zoom, cisaillement, luminosité.
4. **Modèles :**
   - CNN from scratch (3 blocs convolutifs, Batch Normalization, Dropout, L2) ;
   - ResNet50 et EfficientNetB0 pré-entraînés sur ImageNet, entraînés en deux phases : *feature extraction* puis *fine-tuning* des 30 dernières couches.
5. **Régularisation :** Dropout, L2, *label smoothing*, EarlyStopping, ReduceLROnPlateau.
6. **Évaluation :** matrices de confusion, rapports de classification, courbes ROC / AUC.
7. **Ensemble :** *soft voting* pondéré par l'AUC de chaque modèle, avec ajustement du seuil de décision.

---

## ⚠️ Limites et pistes d'amélioration

- **CNN from scratch :** son AUC (0,80) montre qu'il sait ordonner les images, mais toutes ses probabilités restent sous 0,5 : il prédit toujours « bénin ». L'arrêt anticipé a gardé les poids de l'époque 2, avant convergence.
  *Pistes :* taux d'apprentissage plus élevé, plus de patience, régularisation allégée.
- **Fine-tuning :** le dégel des couches n'a pas apporté de gain mesurable par rapport à la phase de *feature extraction*.
- **Seuil de l'ensemble :** il a été choisi sur le jeu de test. Il faudrait le choisir sur la validation pour une évaluation sans biais.
- Projet d'apprentissage : il **ne remplace pas un diagnostic médical**.

---

## 🛠️ Technologies

Python · TensorFlow / Keras · scikit-learn · NumPy · Matplotlib · Seaborn — exécuté sur **Kaggle** (GPU Tesla T4).

## ▶️ Reproduire

1. Ouvrir le notebook sur [Kaggle](https://www.kaggle.com/) avec un GPU activé.
2. Ajouter le jeu de données *Skin Cancer: Malignant vs. Benign* (fanconic).
3. Exécuter toutes les cellules.

En local : `pip install -r requirements.txt`, puis adapter `BASE_DIR` dans la cellule « Jeu de données ».

---

👩‍💻 **Karima Chiha** — Élève ingénieure en Génie Informatique, spécialité IA & Data Science · [LinkedIn](https://linkedin.com/in/karima-chiha-815b43412)

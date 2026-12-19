# 🤟 Reconnaissance de la Langue des Signes Américaine (ASL) — MediaPipe Tasks & Deep Learning

Ce projet implémente un pipeline complet de reconnaissance automatique de gestes en **Langue des Signes Américaine (ASL)** sur **15 expressions courantes** à partir de séquences vidéo.  
Il combine l'extraction de points clés 3D via la nouvelle API **MediaPipe Tasks** et un réseau de neurones hybride spatio-temporel **Conv1D + Bi-LSTM** entraîné avec TensorFlow/Keras.

---

## 🎯 Objectifs & Vocabulaire

L'objectif est de traduire automatiquement un geste en temps réel en se concentrant uniquement sur la **dynamique squelettique et faciale** (buste, deux mains, expressions du visage), ce qui rend le système robuste aux variations d'arrière-plan et d'éclairage.

**15 classes reconnues :**
`drink`, `eat`, `goodbye`, `help`, `house`, `no`, `open`, `please`, `sit`, `sorry`, `thank you`, `want`, `what`, `who`, `yes`

---

## 🧠 Architecture du Pipeline

### 1. Extraction de caractéristiques (`MediaPipe Tasks API`)
Chaque vidéo est échantillonnée sur **30 frames consécutives**. Pour chaque frame, **74 points clés en 3D $(x, y, z)$** sont extraits :
- **Main gauche (`HandLandmarker`)** : 21 points (63 valeurs)
- **Main droite (`HandLandmarker`)** : 21 points (63 valeurs)
- **Visage (`FaceLandmarker`)** : 24 points ciblés (sourcils, yeux, lèvres — 72 valeurs)
- **Buste / Bras (`PoseLandmarker`)** : 8 points du haut du corps (épaules, coudes, poignets — 24 valeurs)

> **Total :** $74 \times 3 = \mathbf{222}$ coordonnées normalisées par frame.  
> En ajoutant les dérivées temporelles (vitesses entre $t$ et $t-1$), le vecteur d'entrée atteint **444 caractéristiques par frame** → format d'entrée `(30, 444)`.

### 2. Modèle Deep Learning (`Conv1D + Bi-LSTM`)
L'architecture exploite la complémentarité des couches convolutives et récurrentes :
1. **Conv1D + BatchNormalization + MaxPooling1D** : détecte les micro-mouvements locaux et lisse le bruit d'extraction de MediaPipe.
2. **Bi-LSTM (Bidirectional LSTM)** : analyse la séquence dans les deux sens temporels (*forward* et *backward*) afin de saisir la trajectoire globale du signe.
3. **Dense + Dropout** : combine les représentations apprises et réduit le surapprentissage (*overfitting*).
4. **Couche de sortie Softmax (15 neurones)** : génère les probabilités pour chaque classe.

### 3. Stratégie d'entraînement
- **Dataset** : 145 vidéos nettoyées (`df_clean`), découpées de manière stratifiée (80 % entraînement / 20 % test).
- **Data Augmentation** : multiplication par 8 du jeu d'entraînement → **928 séquences** `(928, 30, 444)`.
- **Callbacks** :
  - `ModelCheckpoint` : sauvegarde automatique du meilleur modèle (`best_asl_model_face.keras`).
  - `ReduceLROnPlateau` : réduction progressive du taux d'apprentissage lors des plateaux.
  - `EarlyStopping` : arrêt automatique à l'époque 36 avec restauration des poids optimaux de l'**époque 18**.

---

## 📊 Performances & Résultats

Évaluation réalisée sur les **29 vidéos de test** (données jamais vues pendant l'entraînement) :

| Métrique | Score | Interprétation |
| :--- | :---: | :--- |
| **Top-1 Accuracy** | **62,07 %** | 18/29 prédictions exactes en 1er choix |
| **Top-3 Accuracy** | **82,76 %** | 24/29 bonnes réponses présentes dans le trio de tête |
| **Macro Avg F1-score** | **0,48** | Moyenne simple sur les 15 classes |
| **Weighted Avg F1-score** | **0,57** | Moyenne pondérée par le support |

### Analyse des erreurs
- Les signes les plus représentés et visuellement distincts (`help`, `goodbye`, `sit`, `drink`, `what`) atteignent un **recall de 100 %**.
- L'écart de **+20,7 points** entre le Top-1 et le Top-3 montre que les erreurs concernent principalement des paires de signes anatomiquement proches (ex. `eat`/`drink` près de la bouche, `please`/`sorry` sur la poitrine).

---

## ⚙️ Installation & Utilisation

### Prérequis
- Python 3.9 ou supérieur (ou **Google Colab** avec GPU recommandé)
- Bibliothèques principales : `tensorflow`, `mediapipe`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

### 1. Cloner le dépôt
```bash
git clone [https://github.com/](https://github.com/)BOUACHRA-Salma/asl-gesture-recognition.git
cd asl-gesture-recognition


import pandas as pd
import numpy as np
import time
import joblib  # Pour la sauvegarde du modèle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, cohen_kappa_score)

# 1. Chargement des données
print("Chargement des données locales...")
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2. Nettoyage et préparation (identique à la logique Spark)
df = df.dropna()
# Transformation de la cible en numérique (0 et 1)
df['Churn_label'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# 3. Sélection des colonnes stratégiques
categorical_cols = ["Contract", "PaymentMethod", "InternetService"]
numerical_cols = ["tenure", "MonthlyCharges"]

X = df[categorical_cols + numerical_cols]
y = df['Churn_label']

# 4. Pipeline de prétraitement (Remplace VectorAssembler et StringIndexer)
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numerical_cols)
    ])

# 5. Définition du modèle (Gradient Boosting - même algo que Spark GBT)
model_simple = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', GradientBoostingClassifier(n_estimators=20, random_state=42))
])

# 6. Division Train/Test (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Entraînement et Chronométrage
print("\n>>> DÉBUT DE L'ENTRAÎNEMENT (Mode Local Scikit-Learn)...")
start_time = time.time()
model_simple.fit(X_train, y_train)
training_duration = time.time() - start_time

# 8. Prédictions et calcul des probabilités pour la fiabilité
y_pred = model_simple.predict(X_test)

# 9. Calcul de TOUTES les métriques de performance
accuracy = accuracy_score(y_test, y_pred)
precision_w = precision_score(y_test, y_pred, average='weighted')
recall_w = recall_score(y_test, y_pred, average='weighted')
f1_w = f1_score(y_test, y_pred, average='weighted')
kappa = cohen_kappa_score(y_test, y_pred)

# Fiabilité basée sur l'écart-type de l'erreur (comme fait dans Spark)
errors = np.abs(y_test - y_pred)
std_error = np.std(errors)
reliability = 1 - std_error

# 10. Affichage des résultats
print("\n" + "="*50)
print("      RAPPORT DE PERFORMANCE DU MODÈLE SIMPLE")
print("="*50)
print(f"Temps d'entraînement      : {training_duration:.4f} secondes")
print(f"Nombre de lignes traitées : {len(df)}")
print("-" * 50)
print(f"Précision (Accuracy)      : {accuracy:.4f}")
print(f"Précision Pondérée        : {precision_w:.4f}")
print(f"Rappel Pondéré (Recall)   : {recall_w:.4f}")
print(f"Score F1 Pondéré          : {f1_w:.4f}")
print(f"Indice Kappa              : {kappa:.4f}")
print(f"Fiabilité (Score global)  : {reliability:.4f}")
print(f"Fiabilité (Écart-type)    : {std_error:.4f}")
print("="*50)

# 11. Sauvegarde du modèle sur le disque
model_path = "model_churn_simple.joblib"
joblib.dump(model_simple, model_path)
print(f"\n[SUCCÈS] Modèle sauvegardé localement : {model_path}")
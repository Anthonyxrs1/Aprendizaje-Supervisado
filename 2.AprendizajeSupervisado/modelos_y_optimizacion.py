import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Herramientas de Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve, 
                             confusion_matrix, ConfusionMatrixDisplay)

# 1. Cargar el dataset (asegúrate de que dataset_empleados.csv esté en la misma carpeta)
df = pd.read_csv("dataset_empleados.csv")
X = df.drop("renuncia", axis=1)
y = df["renuncia"]

# --- FASE 3: MODELADO ---

# 5. Dividir el dataset (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# 6. Estandarizar features numéricas (Ajustar SOLO sobre train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test) 

# Inicializar los 3 modelos
modelos = {
    "Regresión Logística": LogisticRegression(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

resultados = {}
metricas_lista = []

print("Entrenando modelos base...")
for nombre, modelo in modelos.items():
    # 7. Entrenar el modelo
    modelo.fit(X_train_scaled, y_train)
    
    # Predecir
    y_pred = modelo.predict(X_test_scaled)
    y_proba = modelo.predict_proba(X_test_scaled)[:, 1]
    
    # 8. Calcular métricas
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    resultados[nombre] = {"modelo": modelo, "y_pred": y_pred, "y_proba": y_proba}
    metricas_lista.append({"Modelo": nombre, "Accuracy": acc, "Precisión": prec, "Recall": rec, "F1-Score": f1, "AUC-ROC": auc})

# Mostrar la tabla comparativa en consola
df_metricas = pd.DataFrame(metricas_lista).set_index("Modelo")
print("\n--- TABLA COMPARATIVA DE MÉTRICAS (MODELOS BASE) ---")
print(df_metricas.round(4).to_string())

# 9. Graficar la curva ROC de los 3 modelos
plt.figure(figsize=(8, 6))
for nombre, datos in resultados.items():
    fpr, tpr, _ = roc_curve(y_test, datos["y_proba"])
    plt.plot(fpr, tpr, label=f"{nombre} (AUC = {roc_auc_score(y_test, datos['y_proba']):.3f})")
plt.plot([0, 1], [0, 1], 'k--', label='Aleatorio')
plt.xlabel('Tasa de Falsos Positivos (FPR)')
plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
plt.title('Curva ROC Comparativa')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.show()

# 10. Graficar matrices de confusión
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (nombre, datos) in enumerate(resultados.items()):
    cm = confusion_matrix(y_test, datos["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Se quedó", "Renunció"])
    disp.plot(ax=axes[i], cmap='Blues', colorbar=False)
    axes[i].set_title(f'Matriz: {nombre}')
plt.tight_layout()
plt.show()

# 11. Graficar Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(ax=axes[0], x=resultados["Random Forest"]["modelo"].feature_importances_, y=X.columns, palette="viridis")
axes[0].set_title("Importancia de Variables - Random Forest")
sns.barplot(ax=axes[1], x=resultados["Gradient Boosting"]["modelo"].feature_importances_, y=X.columns, palette="magma")
axes[1].set_title("Importancia de Variables - Gradient Boosting")
plt.tight_layout()
plt.show()


# --- FASE 4: OPTIMIZACIÓN (Usando Random Forest como el mejor modelo general) ---
print("\n--- INICIANDO OPTIMIZACIÓN CON RANDOM FOREST ---")
rf_base = RandomForestClassifier(random_state=42)

# 12. Cross-Validation (k=5)
cv_scores = cross_val_score(rf_base, X_train_scaled, y_train, cv=5, scoring='f1')
print(f"Resultados de k-fold Cross-Validation (k=5) para el F1-Score:")
print(f"Media: {cv_scores.mean():.4f} | Desviación Estándar: {cv_scores.std():.4f}")

# 13. Optimización con GridSearchCV (Optimizando 3 hiperparámetros)
param_grid = {
    'n_estimators': [50, 100, 200],       # Número de árboles
    'max_depth': [None, 10, 20],          # Profundidad máxima
    'min_samples_split': [2, 5, 10]       # Mínimo de muestras para dividir un nodo
}

grid_search = GridSearchCV(estimator=rf_base, param_grid=param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

mejor_rf = grid_search.best_estimator_
print(f"\nMejores hiperparámetros encontrados: {grid_search.best_params_}")

# 14. Comparar modelo base vs optimizado
y_pred_opt = mejor_rf.predict(X_test_scaled)
metricas_opt = {
    "Modelo": "Random Forest (Optimizado)",
    "Accuracy": accuracy_score(y_test, y_pred_opt),
    "Precisión": precision_score(y_test, y_pred_opt, zero_division=0),
    "Recall": recall_score(y_test, y_pred_opt),
    "F1-Score": f1_score(y_test, y_pred_opt),
    "AUC-ROC": roc_auc_score(y_test, mejor_rf.predict_proba(X_test_scaled)[:, 1])
}

# Tabla final de comparación
df_comparacion = pd.DataFrame([metricas_lista[1], metricas_opt]).set_index("Modelo")
print("\n--- TABLA COMPARATIVA: BASE VS OPTIMIZADO ---")
print(df_comparacion.round(4).to_markdown())
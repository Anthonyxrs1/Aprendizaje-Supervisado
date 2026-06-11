import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar los datos generados
df = pd.read_csv("dataset_empleados.csv")

# 1. Estadísticas Descriptivas Completas
print("--- ESTADÍSTICAS DESCRIPTIVAS ---")
print(df.describe().T)

# 2. Heatmap de Correlación
plt.figure(figsize=(10, 8))
# Calculamos la correlación de Pearson
matriz_corr = df.corr()
sns.heatmap(matriz_corr, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
plt.title("Heatmap de Correlación Lineal")
plt.tight_layout()
plt.show()

# Extraer las 3 correlaciones más fuertes con la variable objetivo
corr_con_renuncia = matriz_corr["renuncia"].drop("renuncia").abs().nlargest(3)
print("\n--- LAS 3 CORRELACIONES MÁS FUERTES CON 'RENUNCIA' ---")
print(corr_con_renuncia)

# 3. Distribución de la variable objetivo (Balance del Dataset)
plt.figure(figsize=(6, 4))
sns.countplot(x="renuncia", data=df, palette="Set2")
plt.title("Distribución de la Variable Objetivo (Renuncia)")
plt.xlabel("Renuncia (0 = Se quedó, 1 = Renunció)")
plt.ylabel("Cantidad de Empleados")
plt.show()

# 4. Boxplots Requeridos
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Boxplot Salario Mensual
sns.boxplot(
    ax=axes[0],
    x="renuncia",
    y="salario_mensual",
    data=df,
    palette="Pastel1",
)
axes[0].set_title("Distribución de Salario Mensual por Estado de Renuncia")
axes[0].set_xlabel("Renuncia")
axes[0].set_ylabel("Salario Mensual ($)")

# Boxplot Satisfacción Laboral
sns.boxplot(
    ax=axes[1],
    x="renuncia",
    y="satisfaccion_laboral",
    data=df,
    palette="Pastel2",
)
axes[1].set_title("Satisfacción Laboral por Estado de Renuncia")
axes[1].set_xlabel("Renuncia")
axes[1].set_ylabel("Escala de Satisfacción (1-5)")

plt.tight_layout()
plt.show()
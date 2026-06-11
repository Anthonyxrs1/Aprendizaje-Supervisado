import numpy as np
import pandas as pd

# 1. Configurar la semilla para reproducibilidad (requisito de orden y control)
np.random.seed(42)
num_registros = 350  # Generamos un poco más del mínimo (300) para mayor robustez

# 2. Generación de variables independientes (Features)
edad = np.random.randint(22, 61, size=num_registros)

# El tiempo en la empresa debe ser coherente con la edad (ej. un joven de 22 no puede tener 20 años trabajando)
anos_en_empresa = np.array(
    [
        np.random.randint(0, min(21, e - 21 + 1))  # Máximo edad - 21
        for e in edad
    ]
)

# Salario mensual simulado con base en la edad y experiencia
salario_mensual = 450.0 + (anos_en_empresa * 120.0) + (edad * 15.0)
# Añadimos un ruido controlado para que no sea una fórmula matemática exacta
salario_mensual += np.random.normal(0, 150, size=num_registros)
salario_mensual = np.clip(salario_mensual, 460, 4500).astype(int)  # Ajustado a salarios verosímiles

horas_extra_semana = np.random.randint(0, 21, size=num_registros)
satisfaccion_laboral = np.random.choice(
    [1, 2, 3, 4, 5], size=num_registros, p=[0.15, 0.20, 0.30, 0.20, 0.15]
)
num_proyectos_ano = np.random.randint(1, 11, size=num_registros)
distancia_casa_trabajo_km = np.random.randint(1, 81, size=num_registros)
ultima_evaluacion_desempeno = np.round(
    np.random.uniform(0.4, 1.0, size=num_registros), 2
)
capacitaciones_recibidas = np.random.randint(0, 6, size=num_registros)
tiene_ascenso_ultimos_2_anos = np.random.choice(
    [0, 1], size=num_registros, p=[0.85, 0.15]
)

# Crear DataFrame inicial
df = pd.DataFrame(
    {
        "edad": edad,
        "anos_en_empresa": anos_en_empresa,
        "salario_mensual": salario_mensual,
        "horas_extra_semana": horas_extra_semana,
        "satisfaccion_laboral": satisfaccion_laboral,
        "num_proyectos_ano": num_proyectos_ano,
        "distancia_casa_trabajo_km": distancia_casa_trabajo_km,
        "ultima_evaluacion_desempeno": ultima_evaluacion_desempeno,
        "capacitaciones_recibidas": capacitaciones_recibidas,
        "tiene_ascenso_ultimos_2_anos": tiene_ascenso_ultimos_2_anos,
    }
)

# 3. Lógica de Coherencia Obligatoria (Cálculo de Probabilidad de Renuncia)
# Creamos una combinación lineal de factores que inciden en el descontento laboral
log_odds = (
    0.3 * (df["horas_extra_semana"] / 20)  # Más horas extra -> Más riesgo
    - 0.5 * (df["satisfaccion_laboral"] / 5)  # Más satisfacción -> Menos riesgo
    - 0.4 * (df["salario_mensual"] / 4500)  # Más salario -> Menos riesgo
    + 0.2 * (df["distancia_casa_trabajo_km"] / 80)  # Más distancia -> Más riesgo
    - 0.3 * df["tiene_ascenso_ultimos_2_anos"]  # Ascenso reciente -> Menos riesgo
)

# Transformamos los "odds" en una probabilidad real entre 0 y 1 usando la función sigmoide
probabilidad_renuncia = 1 / (1 + np.exp(-log_odds * 5))

# Asignamos el valor binario final (1 o 0) basado en la probabilidad calculada
df["renuncia"] = np.where(
    probabilidad_renuncia > np.random.uniform(0, 1, size=num_registros), 1, 0
)

# Guardar el dataset resultante para usar en las siguientes fases
df.to_csv("dataset_empleados.csv", index=False)
print(f"Dataset creado exitosamente con {df.shape[0]} registros.")
print(df["renuncia"].value_counts(normalize=True))
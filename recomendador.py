import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
# catherine rascon NC = 0072
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 29: Perfiles de hidratación y clima en deportistas
datos_hidratacion = {
    "Atleta_ID": [f"HID-{i:03d}" for i in range(1, 13)],
    "Litros_Agua_Dia": [
        4.2,
        4.5,
        4.0,
        4.8,
        1.2,
        1.5,
        1.0,
        1.4,
        2.5,
        2.8,
        2.4,
        2.7,
    ],
    "Sudoracion_ml_Hora": [
        1200,
        1350,
        1150,
        1400,
        300,
        350,
        280,
        320,
        700,
        750,
        680,
        720,
    ],
    "Entrenamiento": [
        "Intenso Calor",
        "Triatlón",
        "Maratón",
        "Intenso Calor",
        "Yoga",
        "Caminata",
        "Estiramiento",
        "Yoga",
        "Gimnasio",
        "Tenis",
        "Natación",
        "Gimnasio",
    ],
}

df = pd.DataFrame(datos_hidratacion)
df.to_csv("datos/hidratacion_deportistas.csv", index=False)
print("--- DATOS ORIGINALES DE ATLETAS 0072 ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Litros_Agua_Dia", "Sudoracion_ml_Hora"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de atletas
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada atleta a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- ATLETAS AGRUPADOS POR EL MODELO 0072 ---")
print(
    df[["Atleta_ID", "Litros_Agua_Dia", "Sudoracion_ml_Hora", "Segmento"]]
)

# Diccionario de recomendaciones estratégicas por segmento detectado
catalogo_recomendaciones = {
    0: "Hidratación moderada con bebida isotónica después del entrenamiento",
    1: "Reposición intensiva con electrolitos y sales minerales",
    2: "Hidratación ligera con agua natural durante el día",
}

# Mapeamos la recomendación según el segmento asignado
df["Plan_Recomendado"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN ACTIVO 0072 ---")
for _, fila in df.iterrows():
    print(
        f"Atleta {fila['Atleta_ID']} (Grupo {fila['Segmento']}) -> Recomendar:"
        f" {fila['Plan_Recomendado']}"
    )

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Sudoracion_ml_Hora",
    y="Litros_Agua_Dia",
    hue="Segmento",
    palette="viridis",
    s=150,
)
plt.title(
    "Segmentación de Deportistas por Perfil de Hidratación 0072", fontsize=14
)
plt.xlabel("Tasa de Sudoración (ml / hora)", fontsize=11)
plt.ylabel("Consumo Diario de Agua (Litros)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("catherine rascon NC = 0072")
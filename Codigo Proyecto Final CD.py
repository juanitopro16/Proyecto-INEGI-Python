import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as st
import statsmodels.api as sm

from sklearn.metrics import mean_squared_error
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan


# =====================================================================
# ETAPA 1: ENTRENAMIENTO DEL MODELO
# =====================================================================

print("\n" + "="*70)
print("*** ETAPA 1: ENTRENAMIENTO DEL MODELO ***")
print("="*70)

# ---------------------------------------------------------------------
# Cargar archivo Excel
# ---------------------------------------------------------------------

datos = pd.read_excel(
    r"C:\Users\juana\Downloads\Ejercicio4_CLean.xlsx"
)

# ---------------------------------------------------------------------
# Obtener columnas necesarias
# ---------------------------------------------------------------------

col_fecha = datos["fecha_alta"]
col_latitud = datos["latitud"]
col_ocupacion = datos["per_ocu_numeric"]

# ---------------------------------------------------------------------
# Convertir fecha a año
# ---------------------------------------------------------------------

anio_registro = pd.to_datetime(
    col_fecha,
    errors="coerce"
).dt.year

# ---------------------------------------------------------------------
# Crear variables independientes y dependiente
# ---------------------------------------------------------------------

variables_x = pd.DataFrame({
    "anio_alta": anio_registro,
    "latitud": col_latitud
})

variable_y = pd.Series(
    col_ocupacion,
    name="per_ocu_num"
)

# ---------------------------------------------------------------------
# Limpiar registros vacíos
# ---------------------------------------------------------------------

datos_limpios = pd.concat(
    [variables_x, variable_y],
    axis=1
).dropna()

variables_x = datos_limpios[["anio_alta", "latitud"]]
variable_y = datos_limpios["per_ocu_num"]


# =====================================================================
# PASO 1: CALCULAR MEDIAS
# =====================================================================

print("\nPaso 1: Calcular medias de las variables")

promedio_x1 = variables_x["anio_alta"].mean()
promedio_x2 = variables_x["latitud"].mean()
promedio_y = variable_y.mean()

print(f"  Media X1: {promedio_x1}")
print(f"  Media X2: {promedio_x2}")
print(f"  Media Y: {promedio_y}")


# ---------------------------------------------------------------------
# Agregar constante
# ---------------------------------------------------------------------

x_modelo = sm.add_constant(variables_x)

# ---------------------------------------------------------------------
# Entrenar modelo
# ---------------------------------------------------------------------

modelo_final = sm.OLS(
    variable_y,
    x_modelo
).fit()


# =====================================================================
# PASOS 5-7: OBTENER COEFICIENTES
# =====================================================================

print("\nPasos 5-7: Obtener coeficientes del modelo")

intercepto = modelo_final.params["const"]
coef_x1 = modelo_final.params["anio_alta"]
coef_x2 = modelo_final.params["latitud"]

print(f"  Intercepto: {intercepto:.6f}")
print(f"  Coeficiente X1: {coef_x1:.6f}")
print(f"  Coeficiente X2: {coef_x2:.6f}")


# =====================================================================
# PASO 8: ECUACIÓN FINAL
# =====================================================================

print("\nPaso 8: Ecuación final")

print(
    f"  Y = {intercepto:.4f} + "
    f"{coef_x1:.6f}*X1 + "
    f"{coef_x2:.6f}*X2"
)


# =====================================================================
# ETAPA 2: GENERAR PREDICCIONES
# =====================================================================

print("\n" + "="*70)
print("*** ETAPA 2: GENERAR PREDICCIONES ***")
print("="*70)


# =====================================================================
# PASO 9: PREDICCIONES
# =====================================================================

print("\nPaso 9: Generar predicciones")

valores_predichos = modelo_final.predict(x_modelo)

tabla_resultados = pd.DataFrame({
    "anio_alta": variables_x["anio_alta"],
    "latitud": variables_x["latitud"],
    "prediccion": valores_predichos
})

print("\nPrimeras 5 predicciones:")
print(tabla_resultados.head().to_string(index=False))


# =====================================================================
# PREDICCIONES ESPECÍFICAS SOLICITADAS
# =====================================================================

print("\nPredicciones solicitadas por la actividad:\n")

casos_especificos = pd.DataFrame({
    "anio_alta": [2010, 2015, 2020],
    "latitud": [21.88, 22.14, 21.86]
})

# Agregar constante
casos_especificos_const = sm.add_constant(casos_especificos)

# Realizar predicciones
predicciones_especificas = modelo_final.predict(
    casos_especificos_const
)

# Crear tabla
tabla_especifica = pd.DataFrame({
    "anio_alta": casos_especificos["anio_alta"],
    "latitud": casos_especificos["latitud"],
    "per_ocu_num_predicho": predicciones_especificas
})

print(tabla_especifica.to_string(index=False))


# =====================================================================
# ETAPA 3: EVALUACIÓN DEL MODELO
# =====================================================================

print("\n" + "="*70)
print("*** ETAPA 3: EVALUACIÓN DEL MODELO ***")
print("="*70)


# =====================================================================
# PASO 11: RESIDUALES
# =====================================================================

print("\nPaso 11: Calcular residuales")

errores_modelo = variable_y - valores_predichos

print("\nPrimeros 5 residuales:")
print(errores_modelo.head().to_string(index=False))


# =====================================================================
# PASO 12: DESVIACIÓN ESTÁNDAR
# =====================================================================

print("\nPaso 12: Desviación estándar residual")

desv_residual = errores_modelo.std()

print(f"  Desviación estándar: {desv_residual:.6f}")


# =====================================================================
# PASO 13: MATRIZ DE CORRELACIÓN
# =====================================================================

print("\nPaso 13: Correlación de Pearson")

tabla_correlacion = pd.DataFrame({
    "anio_alta": variables_x["anio_alta"],
    "latitud": variables_x["latitud"],
    "per_ocu_num": variable_y
})

matriz_corr = tabla_correlacion.corr()

print(f"\n{matriz_corr}")


# =====================================================================
# PASO 14: R²
# =====================================================================

print("\nPaso 14: Coeficiente R²")

valor_r2 = modelo_final.rsquared

print(f"  R²: {valor_r2:.6f}")
print(f"  El modelo explica {valor_r2*100:.2f}% de la variación")


# =====================================================================
# PASO 15: RMSE
# =====================================================================

print("\nPaso 15: RMSE")

valor_rmse = np.sqrt(
    mean_squared_error(
        variable_y,
        valores_predichos
    )
)

print(f"  RMSE: {valor_rmse:.6f}")


# =====================================================================
# PASOS 16-17: RESUMEN DEL MODELO
# =====================================================================

print("\nPasos 16-17: Resumen estadístico")

print(modelo_final.summary())


# =====================================================================
# ETAPA 4: DIAGNÓSTICO DEL MODELO
# =====================================================================

print("\n" + "="*70)
print("*** ETAPA 4: DIAGNÓSTICO DEL MODELO ***")
print("="*70)


# =====================================================================
# PASO 19: DURBIN-WATSON
# =====================================================================

print("\nPaso 19: Prueba Durbin-Watson")

resultado_dw = durbin_watson(errores_modelo)

print(f"  Estadístico: {resultado_dw:.6f}")

if 1.5 < resultado_dw < 2.5:
    print("  Resultado: residuos independientes")
else:
    print("  Resultado: posible autocorrelación")


# =====================================================================
# PASO 20: BREUSCH-PAGAN
# =====================================================================

print("\nPaso 20: Prueba Breusch-Pagan")

resultado_bp = het_breuschpagan(
    errores_modelo,
    x_modelo
)

p_bp = resultado_bp[1]

print(f"  Estadístico: {resultado_bp[0]:.6f}")
print(f"  P-value: {p_bp:.6f}")

if p_bp > 0.05:
    print("  Resultado: homocedasticidad")
else:
    print("  Resultado: heterocedasticidad")


# =====================================================================
# PASO 21: DASHBOARD FINAL
# =====================================================================

print("\nPaso 21: Generar dashboard final")

figura, paneles = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

# ---------------------------------------------------------------------
# Residuales vs predichos
# ---------------------------------------------------------------------

paneles[0, 0].scatter(
    valores_predichos,
    errores_modelo,
    s=12,
    alpha=0.4,
    color="blue"
)

paneles[0, 0].axhline(
    y=0,
    color="red",
    linestyle="--"
)

paneles[0, 0].set_title("Residuales vs Predichos")
paneles[0, 0].set_xlabel("Predicciones")
paneles[0, 0].set_ylabel("Residuales")

# ---------------------------------------------------------------------
# QQ Plot
# ---------------------------------------------------------------------

st.probplot(
    errores_modelo,
    dist="norm",
    plot=paneles[0, 1]
)

paneles[0, 1].set_title("QQ Plot")

# ---------------------------------------------------------------------
# Histograma
# ---------------------------------------------------------------------

paneles[1, 0].hist(
    errores_modelo,
    bins=30,
    alpha=0.5,
    color="green"
)

paneles[1, 0].set_title("Histograma de Residuales")
paneles[1, 0].set_xlabel("Residuales")

# ---------------------------------------------------------------------
# Real vs Predicho
# ---------------------------------------------------------------------

paneles[1, 1].scatter(
    variable_y,
    valores_predichos,
    s=12,
    alpha=0.4,
    color="purple"
)

paneles[1, 1].plot(
    [min(variable_y), max(variable_y)],
    [min(variable_y), max(variable_y)],
    linestyle="--",
    color="red"
)

paneles[1, 1].set_title("Real vs Predicho")
paneles[1, 1].set_xlabel("Valores reales")
paneles[1, 1].set_ylabel("Predicciones")

plt.tight_layout()

figura.savefig(
    "dashboard_final.png",
    dpi=150,
    bbox_inches="tight"
)

print("\nDashboard guardado como: dashboard_final.png")

plt.show()
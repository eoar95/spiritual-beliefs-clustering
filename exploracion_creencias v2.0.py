# =============================================================================
# INSTALACIÓN AUTOMÁTICA DE LIBRERÍAS
# =============================================================================
# Antes de importar, verificamos que cada librería esté instalada.
# Si no lo está, la instalamos automáticamente.
# Así el script es autosuficiente en cualquier entorno nuevo.

import subprocess
import sys

def instalar_si_falta(paquete):
    try:
        __import__(paquete)       # Intenta importar la librería
    except ImportError:           # Si no existe, la instala
        subprocess.check_call([sys.executable, "-m", "pip", "install", paquete])

instalar_si_falta("pandas")
instalar_si_falta("numpy")
instalar_si_falta("matplotlib")
instalar_si_falta("seaborn")
instalar_si_falta("scipy")
instalar_si_falta("scikit-learn")

# ============================================================
# EXPLORACIÓN DE DATOS: Spiritual and Religious Beliefs
# Dataset: % of adults with spiritual/religious beliefs (2023-2024)
# Fuente: Pew Research | 36 países | formato CSV
# ============================================================
# Objetivo: descubrir insights propios a partir de los datos,
# sin sesgos externos. Primero entendemos QUÉ hay, luego preguntamos.
# Versión 2.0 — estructura reorganizada, sin duplicados, sin errores de indentación.

# ============================================================
# BLOQUE 1: IMPORTS
# ============================================================
# Todos los imports al inicio: práctica estándar de Python (PEP 8).
# Tener los imports dispersos a lo largo del archivo genera confusión
# sobre qué librerías están disponibles en cada punto del script.

import warnings                                     # Para suprimir warnings menores de KMeans
import pandas as pd                                 # Manipulación de datos tabulares
import numpy as np                                  # Operaciones matriciales y transformaciones
import matplotlib.pyplot as plt                     # Gráficos base
import seaborn as sns                               # Heatmaps y estadísticos sobre matplotlib
from scipy import stats                             # Skewness, kurtosis
from sklearn.preprocessing import StandardScaler    # Normalización: media=0, std=1
from sklearn.cluster import KMeans                  # Algoritmo de clustering no supervisado
from itertools import combinations                  # Genera todos los pares sin repetir
from matplotlib.patches import Ellipse              # Objeto gráfico para las elipses de confianza

warnings.filterwarnings("ignore")   # Suprime warnings menores de convergencia en KMeans

# ============================================================
# BLOQUE 2: CONFIGURACIÓN GLOBAL DE PANDAS
# ============================================================
# Se configura una sola vez al inicio para que aplique a todos
# los prints del script sin necesidad de set/reset repetidos.

pd.set_option("display.max_columns", None)   # Muestra todas las columnas sin truncar
pd.set_option("display.width", None)         # Sin límite de ancho de línea en consola

# ============================================================
# BLOQUE 3: CONSTANTES GLOBALES
# ============================================================
# Centralizar aquí todo lo que se reutiliza en múltiples pasos
# evita redefiniciones dispersas y garantiza consistencia total.
# Convención: nombres en MAYÚSCULAS para constantes (PEP 8).

# Las 5 variables numéricas del análisis (creencias medidas en %)
COLS_NUM = [
    "Religious affiliation",
    "Life after death",
    "Spirits in nature",
    "Pray daily",
    "Consult the future"
]

# Colores por cluster K-Means (k=3) — usados desde el Paso 14C en adelante
COLORES_CLUSTERS = {
    0: "#4472C4",   # Azul  — Secular (países con baja práctica religiosa)
    1: "#E84545",   # Rojo  — Difuso intenso (espiritualidad heterodoxa intensa)
    2: "#70AD47"    # Verde — Institucional (alta práctica religiosa convencional)
}

# Etiquetas descriptivas con tamaño de cada cluster (verificado en consola)
ETIQUETAS_CLUSTERS = {
    0: "Cluster 0 — Secular (16)",
    1: "Cluster 1 — Difuso intenso (3)",
    2: "Cluster 2 — Institucional (16)"
}

# Nombres cortos para ejes de gráficos — evita solapamiento de texto en subplots
NOMBRES_CORTOS = {
    "Religious affiliation": "Relig. affil.",
    "Life after death":      "Life after death",
    "Spirits in nature":     "Spirits in nature",
    "Pray daily":            "Pray daily",
    "Consult the future":    "Consult future"
}

# Países que se destacan en los scatter exploratorios del Paso 11
# Son outliers estadísticos o puntos ancla de la narrativa
PAISES_DESTACADOS = [
    "Indonesia", "Sweden", "South Africa",
    "Japan", "Ghana", "Bangladesh", "Israel"
]

# Colores para el scatter exploratorio (Paso 11)
COLOR_DESTACADO = "#E84545"   # Rojo: países de interés narrativo
COLOR_NORMAL    = "#AAAAAA"   # Gris neutro: el resto del mundo

# ============================================================
# PASO 1-4: CARGA, RECONOCIMIENTO, CALIDAD Y RENOMBRE
# ============================================================

# --- PASO 1: CARGA DEL DATASET ---
# Leemos con utf-8 (codificación más común).
# Si falla con error UnicodeDecodeError, alternativas son latin-1 o cp1252
# (frecuentes en datasets de encuestas internacionales exportados desde Excel).
df = pd.read_csv("Spirituality & Religion - % of adults who.csv", encoding="utf-8")

# --- PASO 2: RECONOCIMIENTO INICIAL ---
# Objetivo: entender la "forma" del dataset antes de tocar nada.
print("=== FORMA DEL DATASET ===")
print(f"Filas: {df.shape[0]} | Columnas: {df.shape[1]}")   # shape[0]=filas, shape[1]=columnas

print("\n=== PRIMERAS 5 FILAS ===")
print(df.head())   # Vista rápida de estructura, nombres de columnas y primeros valores

print("\n=== NOMBRES DE LAS COLUMNAS ===")
print(df.columns.tolist())   # Lista completa de nombres originales antes del renombre

print("\n=== TIPOS DE DATOS POR COLUMNA ===")
print(df.dtypes)   # float64 sugiere NaN presentes; int64 implica columna completa

# --- PASO 3: CALIDAD DE LOS DATOS ---
# Verificamos NaN antes de cualquier cálculo.
# Un NaN en este dataset significa que ese país no fue encuestado en esa variable.
print("\n=== VALORES NULOS POR COLUMNA ===")
print(df.isnull().sum())   # Cantidad absoluta de NaN por columna

print("\n=== % DE COMPLETITUD POR COLUMNA ===")
print(round((1 - df.isnull().sum() / len(df)) * 100, 1))   # 100% = columna sin NaN

# --- PASO 4: RENOMBRE DE COLUMNAS ---
# Nombres cortos = código más limpio en todos los pasos futuros,
# tablas más legibles y ejes de gráficos manejables.
# inplace=True: modifica df directamente sin crear una copia en memoria.
df.rename(columns={
    "Are religiously affiliated":
        "Religious affiliation",
    "Say there is definitely/probably life after death":
        "Life after death",
    "Say that parts of nature can have spirits or spiritual energies":
        "Spirits in nature",
    "Say they pray at least daily":
        "Pray daily",
    "Say they consult a fortune teller, horoscope or other way to see the future":
        "Consult the future"
}, inplace=True)

print("\n=== COLUMNAS RENOMBRADAS ===")
print(df.columns.tolist())   # Confirmamos que el renombre quedó aplicado

# --- PASO 4B: ESTADÍSTICAS DESCRIPTIVAS ---
# .describe().T transpone la tabla: variables en filas, estadísticos en columnas.
# Mucho más legible que el formato horizontal por defecto cuando hay varias columnas.
pd.set_option("display.float_format", "{:.1f}".format)   # 1 decimal para esta tabla
print("\n=== ESTADÍSTICAS DESCRIPTIVAS ===")
print(df.describe().T)
pd.reset_option("display.float_format")   # Restauramos el formato por defecto de pandas


# ============================================================
# PASO 5-6: PAÍSES Y CALIDAD AVANZADA
# ============================================================

# --- PASO 5: LISTA COMPLETA DE PAÍSES ---
# Con solo 36 filas podemos ver todos.
# Revisamos: ¿hay regiones mezcladas? ¿algún "Global average"?
# Eso cambiaría el análisis si lo tratamos como si fuera un país más.
print("\n=== LISTA COMPLETA DE PAÍSES ===")
print(df["Country"].tolist())   # Lista Python plana, más legible que print(df["Country"])

# --- PASO 6: IDENTIFICAR PAÍS CON DATOS FALTANTES ---
# any(axis=1) devuelve True para filas con AL MENOS UN NaN en cualquier columna.
# Mostramos la fila completa para ver en qué variables faltan los datos.
print("\n=== PAÍS CON DATOS FALTANTES ===")
print(df[df.isnull().any(axis=1)])

# ============================================================
# PASO 7-8: DISPERSIÓN Y EXTREMOS
# ============================================================

# --- PASO 7: COEFICIENTE DE VARIACIÓN ---
# La std sola no es comparable entre variables con medias distintas.
# CV = std / mean * 100 → variación RELATIVA, comparable entre variables.
# Variable con CV más alto = la que más divide al mundo en extremos opuestos.
cv = (df[COLS_NUM].std() / df[COLS_NUM].mean() * 100).round(1)

print("\n=== COEFICIENTE DE VARIACIÓN (%) — Qué tan dividido está el mundo ===")
print(cv.sort_values(ascending=False))   # De mayor a menor: las más polarizadas primero

# --- PASO 8: PAÍSES EXTREMOS ---
# Para cada variable identificamos el país con valor máximo y mínimo.
# Estos "polos" orientan el análisis: ¿dónde están los extremos del espectro?
print("\n=== PAÍSES EN LOS EXTREMOS ===")
for col in COLS_NUM:                           # Recorremos cada variable numérica
    idx_max = df[col].idxmax()                 # Índice de la fila con valor más alto
    idx_min = df[col].idxmin()                 # Índice de la fila con valor más bajo
    print(f"\n{col}:")
    print(f"  MAX → {df.loc[idx_max, 'Country']} ({df.loc[idx_max, col]}%)")
    print(f"  MIN → {df.loc[idx_min, 'Country']} ({df.loc[idx_min, col]}%)")


# ============================================================
# PASO 9: DECISIÓN SOBRE TUNISIA
# ============================================================
# Tunisia tiene dato en Religious affiliation pero NaN en las otras 4 variables.
# Opciones evaluadas:
#   A) Excluir del análisis completo → perdemos su dato de afiliación
#   B) Incluir solo en análisis univariado de afiliación (los 36 países)
#   C) Imputar valores → NO RECOMENDADO: estaríamos inventando respuestas de encuesta
#
# Decisión: df_clean = df sin Tunisia, para cualquier análisis multivariable.
# df original queda disponible para análisis donde solo se use Religious affiliation.

df_clean = df.dropna().reset_index(drop=True)
# dropna(): elimina filas con cualquier NaN | reset_index: reindexamos desde 0

print("\n=== VERIFICACIÓN df_clean ===")
print(f"Filas originales: {len(df)} | Filas en df_clean: {len(df_clean)}")
print(f"Países en df_clean: {df_clean['Country'].tolist()}")

# ============================================================
# PASO 10: MATRIZ DE CORRELACIÓN
# ============================================================
# ¿Las variables se mueven juntas?
# Pearson: 1.0 = movimiento idéntico | 0 = sin relación | -1 = movimiento opuesto.
# Calculamos sobre df_clean (35 países, sin NaN).

corr_matrix = df_clean[COLS_NUM].corr()   # Correlación de Pearson entre todas las variables

pd.set_option("display.float_format", "{:.2f}".format)   # 2 decimales para correlaciones
print("\n=== MATRIZ DE CORRELACIÓN (numérica) ===")
print(corr_matrix)
pd.reset_option("display.float_format")

# --- HEATMAP DE CORRELACIÓN ---
# Ocultamos el triángulo superior: correlación(A,B) == correlación(B,A).
# Mostrarlo dos veces es ruido visual innecesario.
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
# k=1: excluye también la diagonal (que siempre es 1.0, no aporta información)

fig, ax = plt.subplots(figsize=(8, 6))   # Tamaño de figura en pulgadas

sns.heatmap(
    corr_matrix,
    mask=mask,              # Oculta el triángulo superior redundante
    annot=True,             # Muestra el valor numérico dentro de cada celda
    fmt=".2f",              # Formato: 2 decimales
    cmap="RdYlGn",          # Rojo = negativa | Verde = positiva | Amarillo = neutra
    vmin=-1, vmax=1,        # Escala fija: rango teórico de Pearson
    linewidths=0.5,         # Líneas finas entre celdas para mejor separación visual
    ax=ax
)

ax.set_title(
    "Correlation Matrix — Spiritual & Religious Beliefs (2023-2024)",
    fontsize=13, pad=15
)

plt.tight_layout()   # Ajusta márgenes automáticamente para que nada quede cortado
plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# PASO 11: SCATTER PLOTS EXPLORATORIOS
# ============================================================
# 3 pares elegidos que cuentan una historia progresiva:
#   Par 1 → r=0.75: núcleo de religiosidad institucional
#   Par 2 → r=0.48: espiritualidad heterodoxa
#   Par 3 → r=-0.14: dimensión independiente del sistema
#
# Cada punto es un país. Destacamos solo los narrativamente relevantes.

def scatter_con_tendencia(ax, x_col, y_col, titulo):
    """
    Dibuja un scatter plot sobre el eje ax con:
    - Puntos grises para todos los países no destacados
    - Puntos rojos para PAISES_DESTACADOS (outliers y puntos ancla)
    - Etiquetas de texto solo para países destacados
    - Línea de tendencia (regresión lineal de grado 1)

    Parámetros:
        ax     → eje de matplotlib donde se dibuja (subplot)
        x_col  → nombre de la columna para el eje X
        y_col  → nombre de la columna para el eje Y
        titulo → título del subplot
    """

    # Máscaras booleanas para separar países normales de destacados
    mask_normal    = ~df_clean["Country"].isin(PAISES_DESTACADOS)   # True = no destacado
    mask_destacado =  df_clean["Country"].isin(PAISES_DESTACADOS)   # True = destacado

    # --- Capa 1: puntos grises (todos los países no destacados) ---
    # Los dibujamos primero para que queden detrás de los rojos
    ax.scatter(
        df_clean.loc[mask_normal, x_col],
        df_clean.loc[mask_normal, y_col],
        color=COLOR_NORMAL,
        s=55,          # Tamaño del punto en unidades cuadradas
        alpha=0.7,     # Ligera transparencia para puntos solapados
        zorder=2       # zorder=2: encima del fondo pero detrás de los rojos
    )

    # --- Capa 2: puntos rojos (países destacados) ---
    ax.scatter(
        df_clean.loc[mask_destacado, x_col],
        df_clean.loc[mask_destacado, y_col],
        color=COLOR_DESTACADO,
        s=70,          # Levemente más grandes para que destaquen sobre los grises
        alpha=0.9,
        zorder=3       # zorder=3: encima de los grises
    )

    # --- Etiquetas de texto: solo para países destacados ---
    # Etiquetar los 35 países haría el gráfico ilegible.
    # Etiquetamos solo los narrativamente relevantes.
    for _, fila in df_clean[mask_destacado].iterrows():
        ax.annotate(
            fila["Country"],
            xy=(fila[x_col], fila[y_col]),     # Coordenadas del punto
            xytext=(5, 5),                      # Desplazamiento del texto en píxeles
            textcoords="offset points",         # El desplazamiento es en píxeles, no en datos
            fontsize=7.5,
            color=COLOR_DESTACADO,
            fontweight="bold"
        )

    # --- Línea de tendencia (regresión lineal) ---
    # np.polyfit calcula los coeficientes de y = mx + b que mejor se ajusta a los datos.
    # deg=1: ajuste lineal (una recta). deg=2 sería cuadrática, etc.
    datos_validos = df_clean[[x_col, y_col]].dropna()   # Seguridad ante NaN residuales
    m, b = np.polyfit(datos_validos[x_col], datos_validos[y_col], deg=1)

    # Generamos 100 puntos en el rango X para que la línea se vea suave
    x_linea = np.linspace(datos_validos[x_col].min(), datos_validos[x_col].max(), 100)
    y_linea = m * x_linea + b   # Aplicamos la ecuación de la recta

    # Calculamos r de Pearson directamente desde los datos para mostrarlo en la leyenda
    r_valor = datos_validos.corr().iloc[0, 1]

    ax.plot(
        x_linea, y_linea,
        color="#555555",
        linewidth=1.2,
        linestyle="--",   # Punteada: indica estimación, no dato exacto
        zorder=1,         # Detrás de todos los puntos
        label=f"r = {r_valor:.2f}"
    )

    # --- Formato del subplot ---
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title(titulo, fontsize=10, pad=10, fontweight="bold")
    ax.set_xlabel(x_col, fontsize=9)
    ax.set_ylabel(y_col, fontsize=9)
    ax.set_xlim(0, 105)   # Son porcentajes: límite natural 0-100 con margen de 5
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.5)   # Cuadrícula sutil


fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))   # 3 subplots en fila

scatter_con_tendencia(
    ax=axes[0],
    x_col="Religious affiliation",
    y_col="Pray daily",
    titulo="Par 1 — Religiosidad institucional\nReligious affiliation vs. Pray daily"
)

scatter_con_tendencia(
    ax=axes[1],
    x_col="Spirits in nature",
    y_col="Consult the future",
    titulo="Par 2 — Espiritualidad heterodoxa\nSpirits in nature vs. Consult the future"
)

scatter_con_tendencia(
    ax=axes[2],
    x_col="Life after death",
    y_col="Consult the future",
    titulo="Par 3 — Dimensión independiente\nLife after death vs. Consult the future"
)

fig.suptitle(
    "Spiritual & Religious Beliefs — Scatter Analysis (2023-2024, 35 countries)",
    fontsize=13, fontweight="bold", y=1.02
    # y=1.02: empuja el título por encima de los subplots para que no se superponga
)

plt.tight_layout()
plt.savefig("scatter_pairs.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# PASO 12: LOLLIPOP CHARTS — DOS RANKINGS NARRATIVOS
# ============================================================
# Un lollipop reemplaza la barra por una línea + punto al final.
# Ventaja visual: menos tinta, misma información.
# Ideal para rankings donde el orden importa.
#
# Panel A → Gap: Religious affiliation minus Pray daily
#            (¿dónde la afiliación es identidad cultural y no práctica?)
# Panel B → Ranking completo: Consult the future
#            (¿qué tan solo está South Africa en el extremo?)

fig, axes = plt.subplots(1, 2, figsize=(18, 12))   # Más alto que los scatters: son rankings verticales

# ----------------------------------------------------------------
# PANEL A — GAP: Religious affiliation minus Pray daily
# ----------------------------------------------------------------
# Gap alto: muchas personas se declaran religiosas pero rezan poco.
# → La religión opera como identidad cultural, no como rutina devocional.
# Gap de 0 o negativo: la práctica iguala o supera a la afiliación declarada.

df_gap = df_clean[["Country", "Religious affiliation", "Pray daily"]].copy()
df_gap["gap"] = df_gap["Religious affiliation"] - df_gap["Pray daily"]   # Diferencia en pp
df_gap = df_gap.sort_values("gap", ascending=True)
# ascending=True: los mayores gaps quedan arriba en el gráfico horizontal

ax = axes[0]

# Color individual por país: Israel en rojo (outlier narrativo), resto en gris
colores_gap = [
    "#E84545" if pais == "Israel" else "#AAAAAA"
    for pais in df_gap["Country"]
]

# Líneas del lollipop: desde 0 hasta el valor del gap
ax.hlines(
    y=df_gap["Country"],   # Posición vertical: el nombre del país
    xmin=0,                # Todas las líneas arrancan en cero
    xmax=df_gap["gap"],    # Cada línea termina en el valor del gap
    color=colores_gap,
    linewidth=1.5,
    alpha=0.7
)

# Punto al final de cada línea (el "lollipop")
ax.scatter(
    df_gap["gap"],
    df_gap["Country"],
    color=colores_gap,
    s=60,
    zorder=3   # Encima de las líneas
)

# Etiqueta numérica junto a cada punto para lectura exacta sin adivinar en el eje
for _, fila in df_gap.iterrows():
    ax.text(
        fila["gap"] + 0.8,      # Levemente a la derecha del punto
        fila["Country"],
        f"{fila['gap']:.0f}",   # Entero: son puntos porcentuales
        va="center",            # Alineación vertical: centrada respecto al punto
        fontsize=7.5,
        color="#E84545" if fila["Country"] == "Israel" else "#555555"
    )

ax.axvline(x=0, color="#333333", linewidth=0.8)   # Línea de referencia: gap = 0

ax.set_title(
    "Panel A — Gap: Religious affiliation minus Pray daily\n"
    "Países donde la afiliación supera ampliamente la práctica diaria",
    fontsize=10, fontweight="bold", pad=12
)
ax.set_xlabel("Diferencia en puntos porcentuales", fontsize=9)
ax.set_ylabel("")   # Los nombres de países ya actúan como etiqueta del eje Y
ax.grid(axis="x", linestyle="--", alpha=0.4, linewidth=0.5)   # Grid solo en X
ax.tick_params(axis="y", labelsize=8)   # Texto de los países más pequeño

# ----------------------------------------------------------------
# PANEL B — RANKING: Consult the future (35 países)
# ----------------------------------------------------------------
# El ranking completo hace visible si South Africa está "solo" o acompañado.

df_futuro = df_clean[["Country", "Consult the future"]].sort_values(
    "Consult the future", ascending=True   # ascending=True: el máximo queda arriba
)

ax = axes[1]

colores_futuro = [
    "#E84545" if pais == "South Africa" else "#AAAAAA"
    for pais in df_futuro["Country"]
]

# Líneas del lollipop
ax.hlines(
    y=df_futuro["Country"],
    xmin=0,
    xmax=df_futuro["Consult the future"],
    color=colores_futuro,
    linewidth=1.5,
    alpha=0.7
)

# Puntos
ax.scatter(
    df_futuro["Consult the future"],
    df_futuro["Country"],
    color=colores_futuro,
    s=60,
    zorder=3
)

# Etiquetas numéricas con símbolo % para que sean legibles sin el eje
for _, fila in df_futuro.iterrows():
    ax.text(
        fila["Consult the future"] + 0.5,
        fila["Country"],
        f"{fila['Consult the future']:.0f}%",
        va="center",
        fontsize=7.5,
        color="#E84545" if fila["Country"] == "South Africa" else "#555555"
    )

# Línea vertical en la media global como referencia de dónde está "el mundo promedio"
media_futuro = df_clean["Consult the future"].mean()
ax.axvline(
    x=media_futuro,
    color="#888888",
    linewidth=1,
    linestyle="--",
    label=f"Media global: {media_futuro:.1f}%"
)
ax.legend(fontsize=9, loc="lower right")

ax.set_title(
    "Panel B — Ranking: Consult the future\n"
    "¿Qué tan solo está South Africa?",
    fontsize=10, fontweight="bold", pad=12
)
ax.set_xlabel("% de adultos que consultan adivinos / horóscopos", fontsize=9)
ax.set_ylabel("")
ax.set_xlim(0, 55)   # Límite fijo: South Africa (47%) no queda pegado al borde
ax.grid(axis="x", linestyle="--", alpha=0.4, linewidth=0.5)
ax.tick_params(axis="y", labelsize=8)

fig.suptitle(
    "Spiritual & Religious Beliefs — Lollipop Rankings (2023-2024, 35 countries)",
    fontsize=13, fontweight="bold", y=1.01
)

plt.tight_layout()
plt.savefig("lollipop_rankings.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# PASO 13: QUADRANT CHART
# ============================================================
# Dos dimensiones emergentes del análisis:
#   Eje X → Pray daily: intensidad de práctica religiosa institucional
#   Eje Y → Consult the future: espiritualidad heterodoxa / esotérica
#
# Dividimos el espacio en 4 cuadrantes usando la MEDIANA de cada variable.
# Usamos mediana en lugar de media porque es más robusta ante outliers como South Africa.

fig, ax = plt.subplots(figsize=(13, 10))

# Calculamos los valores de corte de cuadrantes
mediana_pray    = df_clean["Pray daily"].median()
mediana_consult = df_clean["Consult the future"].median()

print(f"Mediana Pray daily: {mediana_pray}")
print(f"Mediana Consult the future: {mediana_consult}")

# Líneas divisorias de cuadrantes: zorder=1 para que queden detrás de los puntos
ax.axvline(x=mediana_pray,    color="#CCCCCC", linewidth=1.2, linestyle="--", zorder=1)
ax.axhline(y=mediana_consult, color="#CCCCCC", linewidth=1.2, linestyle="--", zorder=1)


def color_por_cuadrante(row):
    """
    Asigna color según la posición del país en el espacio de cuadrantes.
    Cada cuadrante tiene una narrativa distinta sobre el perfil espiritual del país.
    """
    alto_pray    = row["Pray daily"]         >= mediana_pray     # Alta práctica institucional
    alto_consult = row["Consult the future"] >= mediana_consult  # Alta consulta esotérica

    if alto_pray and alto_consult:
        return "#E84545"    # Rojo: espiritualidad intensa en ambas dimensiones
    elif alto_pray and not alto_consult:
        return "#4472C4"    # Azul: religiosidad institucional pura
    elif not alto_pray and alto_consult:
        return "#ED7D31"    # Naranja: heterodoxo secular (esotérico pero poco practicante)
    else:
        return "#70AD47"    # Verde: secularismo amplio (bajo en ambas dimensiones)


# Aplicamos la función fila por fila para obtener el color de cada país
df_clean["color_cuadrante"] = df_clean.apply(color_por_cuadrante, axis=1)

ax.scatter(
    df_clean["Pray daily"],
    df_clean["Consult the future"],
    color=df_clean["color_cuadrante"],
    s=80,
    alpha=0.85,
    zorder=3,
    edgecolors="white",    # Borde blanco fino: separa puntos que se solapan
    linewidths=0.5
)

# --- Etiquetas de TODOS los países ---
# En el quadrant chart, el cuadrante donde cae un país ES la historia.
# Necesitamos saber quién es quién en todo el espacio.
# Ajustes manuales de posición para evitar solapamientos conocidos.
ajustes = {
    "Argentina":  (-10, -10)
}

for _, fila in df_clean.iterrows():
    pais   = fila["Country"]
    offset = ajustes.get(pais, (5, 5))   # Default (5,5) si el país no tiene ajuste manual
    ax.annotate(
        pais,
        xy=(fila["Pray daily"], fila["Consult the future"]),
        xytext=offset,
        textcoords="offset points",
        fontsize=7,
        color="#333333"
    )

# --- Etiquetas descriptivas en cada cuadrante ---
# Texto interpretativo en cada esquina: el lector entiende el cuadrante
# sin necesidad de una leyenda adicional.
etiquetas_cuadrantes = [
    # (x, y, texto, color, ha)  — ha = horizontal alignment
    (mediana_pray + 1, 51,
     "Alta práctica religiosa\n+ Alta consulta esotérica\n→ Espiritualidad intensa total",
     "#E84545", "left"),
    (1, 51,
     "Baja práctica religiosa\n+ Alta consulta esotérica\n→ Heterodoxo secular",
     "#ED7D31", "left"),
    (mediana_pray + 1, 0.5,
     "Alta práctica religiosa\n+ Baja consulta esotérica\n→ Religiosidad institucional pura",
     "#4472C4", "left"),
    (1, 0.5,
     "Baja práctica religiosa\n+ Baja consulta esotérica\n→ Secularismo amplio",
     "#70AD47", "left"),
]

for (x, y, texto, color, ha) in etiquetas_cuadrantes:
    ax.text(
        x, y, texto,
        fontsize=7.5, color=color,
        alpha=0.6,      # Semitransparente: presente sin protagonismo visual
        ha=ha, va="top", linespacing=1.5
    )

# Anotamos los valores de mediana sobre los ejes como referencia de lectura
ax.text(mediana_pray + 0.5, -3.5,
        f"Mediana: {mediana_pray:.0f}%", fontsize=7.5, color="#999999", ha="left")
ax.text(0.5, mediana_consult + 0.5,
        f"Mediana: {mediana_consult:.0f}%", fontsize=7.5, color="#999999", ha="left")

ax.set_xlim(0, 100)
ax.set_ylim(-5, 55)   # -5: margen inferior para que la anotación de mediana no quede cortada
ax.set_xlabel("Pray daily (%)", fontsize=10)
ax.set_ylabel("Consult the future (%)", fontsize=10)
ax.set_title(
    "Las dos dimensiones de la espiritualidad global\n"
    "Práctica religiosa institucional vs. Espiritualidad heterodoxa (2023-2024, 35 países)",
    fontsize=12, fontweight="bold", pad=15
)
ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.5)

plt.tight_layout()
plt.savefig("quadrant_chart.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# PASO 14A: DIAGNÓSTICO DE DISTRIBUCIONES
# ============================================================
# Antes de aplicar clustering necesitamos entender la forma de cada variable.
# Tres herramientas complementarias:
#   1. Histogramas   → forma visual de la distribución
#   2. Skewness/Kurt → diagnóstico numérico preciso de asimetría y colas
#   3. Boxplots      → dispersión, cuartiles y outliers estadísticos formales
#
# El objetivo es decidir si StandardScaler solo es suficiente
# o si alguna variable necesita transformación logarítmica previa.

# --- PARTE 1: HISTOGRAMAS ---
# Un histograma divide el rango en intervalos (bins) y muestra cuántos países caen en cada uno.
# Buscamos visualmente: ¿es simétrica? ¿hay una cola larga hacia algún lado?

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()   # Convertimos la grilla 2×3 en un array de 6 para iterar con índice

for i, col in enumerate(COLS_NUM):
    ax = axes[i]

    ax.hist(
        df_clean[col].dropna(),
        bins=10,                # 10 intervalos: suficiente para 35 países
        color="#4472C4",
        alpha=0.7,
        edgecolor="white",      # Borde blanco entre barras para separación visual
        linewidth=0.5
    )

    media   = df_clean[col].mean()
    mediana = df_clean[col].median()

    # Líneas de media y mediana: si se separan mucho → señal de asimetría
    ax.axvline(x=media,   color="#E84545", linewidth=1.5, linestyle="--",
               label=f"Media: {media:.1f}%")
    ax.axvline(x=mediana, color="#ED7D31", linewidth=1.5, linestyle=":",
               label=f"Mediana: {mediana:.1f}%")

    ax.legend(fontsize=7.5)
    ax.set_title(col, fontsize=9, fontweight="bold")
    ax.set_xlabel("% de adultos", fontsize=8)
    ax.set_ylabel("Número de países", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)

axes[5].set_visible(False)   # El sexto subplot queda vacío con 5 variables: lo ocultamos

fig.suptitle(
    "Diagnóstico de distribuciones — Variables espirituales/religiosas (35 países)",
    fontsize=12, fontweight="bold", y=1.01
)

plt.tight_layout()
plt.savefig("histogramas_distribucion.png", dpi=150, bbox_inches="tight")
plt.show()

# --- PARTE 2: SKEWNESS Y KURTOSIS ---
# Skewness: asimetría. Ideal cercano a 0. |skew| > 1 → asimetría notable.
# Kurtosis excess: colas. Ideal cercano a 0. kurt > 1 → colas pesadas (outliers frecuentes).
# Umbral práctico combinado: |skew| > 1 Y kurt > 1 → transformación logarítmica recomendada.

print("\n=== SKEWNESS Y KURTOSIS POR VARIABLE ===")
print(f"{'Variable':<25} {'Skewness':>10} {'Kurtosis':>10}  Diagnóstico")
print("-" * 70)

for col in COLS_NUM:
    datos = df_clean[col].dropna()
    skew  = stats.skew(datos)       # Asimetría de la distribución
    kurt  = stats.kurtosis(datos)   # Kurtosis excess (0 = normal teórica)

    # Diagnóstico automático con umbrales estándar
    if abs(skew) > 1 and kurt > 1:
        diagnostico = "⚠ Sesgo + colas pesadas → considerar log"
    elif abs(skew) > 1:
        diagnostico = "⚠ Sesgo moderado → evaluar log"
    elif kurt > 1:
        diagnostico = "⚠ Colas pesadas → outliers presentes"
    else:
        diagnostico = "✓ Distribución aceptable"

    print(f"{col:<25} {skew:>10.3f} {kurt:>10.3f}  {diagnostico}")

# --- PARTE 3: BOXPLOTS ---
# El boxplot muestra: caja (Q1–Q3, 50% central), mediana, bigotes (1.5×IQR), outliers.
# Ventaja sobre el histograma: compara las 5 variables en un panel y hace explícitos
# los outliers como puntos identificables.

fig, ax = plt.subplots(figsize=(12, 6))

datos_boxplot = [df_clean[col].dropna().values for col in COLS_NUM]   # Lista de arrays numpy

bp = ax.boxplot(
    datos_boxplot,
    patch_artist=True,      # patch_artist=True: permite colorear las cajas
    notch=False,            # Sin muesca en la mediana: visualización más limpia
    vert=True,              # Cajas verticales: una por variable en el eje X
    widths=0.5,
    medianprops=dict(color="#E84545", linewidth=2),          # Mediana en rojo
    whiskerprops=dict(color="#555555", linewidth=1.2),       # Bigotes en gris oscuro
    capprops=dict(color="#555555", linewidth=1.2),           # Tapas de los bigotes
    flierprops=dict(                                          # Estilo de los outliers
        marker="o", markerfacecolor="#E84545",
        markeredgecolor="white", markersize=7, linewidth=0.5
    )
)

# Colores distintos por variable para identificarlas visualmente
colores_cajas = ["#4472C4", "#ED7D31", "#70AD47", "#E84545", "#9B59B6"]
for patch, color in zip(bp["boxes"], colores_cajas):
    patch.set_facecolor(color)
    patch.set_alpha(0.4)   # Transparencia: el foco es la forma de la distribución

# Etiquetas del eje X con saltos de línea para que no se solapen
nombres_bp = [
    "Religious\naffiliation", "Life after\ndeath",
    "Spirits in\nnature", "Pray\ndaily", "Consult\nthe future"
]
ax.set_xticks(range(1, 6))             # Posiciones 1 a 5
ax.set_xticklabels(nombres_bp, fontsize=9)

# --- Anotamos cada outlier con el nombre del país ---
# Outlier formal = valor fuera de Q1 - 1.5×IQR  o  Q3 + 1.5×IQR
for i, col in enumerate(COLS_NUM):
    datos   = df_clean[col].dropna()
    q1      = datos.quantile(0.25)
    q3      = datos.quantile(0.75)
    iqr     = q3 - q1
    lim_sup = q3 + 1.5 * iqr   # Límite superior del bigote
    lim_inf = q1 - 1.5 * iqr   # Límite inferior del bigote

    # Filtramos países fuera de los límites
    outliers = df_clean[
        (df_clean[col] > lim_sup) | (df_clean[col] < lim_inf)
    ][["Country", col]]

    for _, fila in outliers.iterrows():
        ax.annotate(
            fila["Country"],
            xy=(i + 1, fila[col]),   # X = posición de la caja (1-5), Y = valor
            xytext=(8, 0),           # Desplazamiento horizontal para no tapar el punto
            textcoords="offset points",
            fontsize=7.5, color="#E84545", fontweight="bold", va="center"
        )

ax.set_ylabel("% de adultos", fontsize=10)
ax.set_ylim(0, 105)
ax.set_title(
    "Distribución por variable — Diagrama de cajas y bigotes (35 países)\n"
    "Los puntos rojos son outliers estadísticos formales (fuera de 1.5 × IQR)",
    fontsize=11, fontweight="bold", pad=12
)
ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)

plt.tight_layout()
plt.savefig("boxplot_distribucion.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# PASO 14B: PREPROCESAMIENTO + ELBOW METHOD
# ============================================================
# K-Means requiere definir k antes de correr el algoritmo.
# El Elbow Method prueba k=1 a k=10 y mide la inercia de cada modelo.
#
# Inercia: suma de distancias² de cada punto a su centroide más cercano.
# Con k=35 la inercia sería 0. El "codo" es donde agregar más clusters
# deja de reducir la inercia significativamente → ese k es el óptimo.
#
# Antes del clustering, normalizamos los datos:
#   - Consult the future → log1p primero (skewness 1.998, kurtosis 4.133 en diagnóstico 14A)
#   - Las otras 4 variables → StandardScaler directamente

# --- PREPROCESAMIENTO ---
df_modelo = df_clean[COLS_NUM].copy()   # Copia: no modificamos df_clean

# log1p = log(1 + x): usamos 1+x en lugar de x para evitar log(0) si hubiera ceros.
# En este dataset no hay ceros pero es buena práctica defensiva.
df_modelo["Consult the future"] = np.log1p(df_modelo["Consult the future"])

print("=== VERIFICACIÓN: Consult the future después de log1p ===")
print(f"Min:               {df_modelo['Consult the future'].min():.3f}")
print(f"Max:               {df_modelo['Consult the future'].max():.3f}")
print(f"Skewness post-log: {stats.skew(df_modelo['Consult the future']):.3f}")
# Esperamos skewness bajando de 1.998 a algo cercano a 0

# StandardScaler: normaliza cada variable a media=0, std=1.
# Esto garantiza que todas las variables tengan el mismo peso en K-Means,
# que mide distancias euclidianas (sensible a escala si no se normaliza).
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df_modelo)   # Devuelve numpy array, no DataFrame

print("\n=== VERIFICACIÓN: Media y std post-escalado (deben ser ~0 y ~1) ===")
print(f"Medias:  {X_scaled.mean(axis=0).round(3)}")
print(f"Std dev: {X_scaled.std(axis=0).round(3)}")

# --- ELBOW METHOD ---
inercias = []            # Guardará la inercia de cada k
rango_k  = range(1, 11) # Probamos k = 1 hasta 10

for k in rango_k:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,   # Semilla fija: resultados reproducibles en cualquier máquina
        n_init=10          # 10 inicializaciones distintas → tomamos la de menor inercia
    )
    kmeans.fit(X_scaled)
    inercias.append(kmeans.inertia_)   # inertia_: inercia del modelo ajustado

# --- Gráfico del Elbow ---
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    rango_k, inercias,
    marker="o",
    color="#4472C4",
    linewidth=2,
    markersize=8,
    markerfacecolor="white",
    markeredgewidth=2
)

# Anotamos el valor de inercia en cada punto para lectura precisa
for k, inercia in zip(rango_k, inercias):
    ax.annotate(
        f"{inercia:.1f}",
        xy=(k, inercia),
        xytext=(0, 10),
        textcoords="offset points",
        fontsize=7.5, ha="center", color="#555555"
    )

ax.set_xlabel("Número de clusters (k)", fontsize=10)
ax.set_ylabel("Inercia (suma de distancias al cuadrado)", fontsize=10)
ax.set_title(
    "Elbow Method — ¿Cuántos clusters son óptimos?\n"
    "El 'codo' indica dónde agregar más clusters deja de aportar",
    fontsize=11, fontweight="bold", pad=12
)
ax.set_xticks(list(rango_k))
ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.5)

plt.tight_layout()
plt.savefig("elbow_method.png", dpi=150, bbox_inches="tight")
plt.show()

# Tabla numérica de inercias para referencia cuantitativa
print("\n=== INERCIA POR K ===")
print(f"{'k':>4} {'Inercia':>10} {'Reducción':>12}")
print("-" * 30)
for i, (k, inercia) in enumerate(zip(rango_k, inercias)):
    reduccion = "-" if i == 0 else f"{inercias[i-1] - inercia:.1f}"
    print(f"{k:>4} {inercia:>10.1f} {reduccion:>12}")

    # ============================================================
# PASO 14C: K-MEANS k=3
# ============================================================
# Corremos K-Means con k=3 (definido por el Elbow Method).
# Asignamos clusters a df_clean y comparamos visualmente
# con el quadrant chart manual del Paso 13.

kmeans_final = KMeans(
    n_clusters=3,
    random_state=42,   # Misma semilla para reproducibilidad
    n_init=10          # 10 inicializaciones → tomamos la mejor
)
kmeans_final.fit(X_scaled)   # Entrenamos sobre los datos normalizados

# Asignamos la etiqueta de cluster a cada país en df_clean
# Los labels son 0, 1, 2 — números arbitrarios sin orden inherente
df_clean["cluster_kmeans"] = kmeans_final.labels_

print("=== COMPOSICIÓN DE CLUSTERS ===")
for cid in sorted(df_clean["cluster_kmeans"].unique()):
    paises = df_clean[df_clean["cluster_kmeans"] == cid]["Country"].tolist()
    print(f"\nCluster {cid} ({len(paises)} países): {', '.join(sorted(paises))}")

# Perfil: media de cada variable por cluster → "personalidad estadística" de cada grupo
pd.set_option("display.float_format", "{:.1f}".format)
print("\n=== PERFIL DE CLUSTERS (media de cada variable) ===")
perfil = df_clean.groupby("cluster_kmeans")[COLS_NUM].mean()
print(perfil)
pd.reset_option("display.float_format")

# --- CENTROIDES EN ESCALA ORIGINAL ---
# Los centroides del algoritmo están en espacio normalizado (post-log, post-StandardScaler).
# inverse_transform los lleva de vuelta a la escala log1p+original.
# Consult the future requiere además np.expm1 (inversa exacta de log1p).
#
# IMPORTANTE: calculamos los centroides UNA SOLA VEZ aquí y los reutilizamos
# en los Pasos 14D, 14E y 14F. Evita recalcular 10 veces dentro de los loops.
centroides_norm_inv = scaler.inverse_transform(kmeans_final.cluster_centers_)

# Construimos un diccionario: {cluster_id: {variable: valor_original}}
centroides_orig = {}
for cid, centroide in enumerate(centroides_norm_inv):
    vals = {}
    for j, col in enumerate(COLS_NUM):
        # np.expm1(x) = exp(x) - 1 → inversa exacta de log1p
        vals[col] = np.expm1(centroide[j]) if col == "Consult the future" else centroide[j]
    centroides_orig[cid] = vals   # Guardamos el diccionario de valores para este cluster

# --- Visualización comparativa: Quadrant Chart vs K-Means ---
# Mismo espacio visual (Pray daily vs Consult the future) para comparación directa.
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Panel izquierdo: reproducción del Quadrant Chart manual (Paso 13)
ax = axes[0]
for _, fila in df_clean.iterrows():
    alto_x = fila["Pray daily"]         >= df_clean["Pray daily"].median()
    alto_y = fila["Consult the future"] >= df_clean["Consult the future"].median()

    if alto_x and alto_y:      color = "#E84545"
    elif alto_x:               color = "#4472C4"
    elif alto_y:               color = "#ED7D31"
    else:                      color = "#70AD47"

    ax.scatter(fila["Pray daily"], fila["Consult the future"],
               color=color, s=70, alpha=0.85, zorder=3,
               edgecolors="white", linewidths=0.5)
    ax.annotate(fila["Country"],
                xy=(fila["Pray daily"], fila["Consult the future"]),
                xytext=(5, 5), textcoords="offset points",
                fontsize=6.5, color="#333333")

ax.axvline(x=df_clean["Pray daily"].median(),         color="#CCCCCC", linewidth=1.2, linestyle="--")
ax.axhline(y=df_clean["Consult the future"].median(), color="#CCCCCC", linewidth=1.2, linestyle="--")
ax.set_xlim(0, 100); ax.set_ylim(-5, 55)
ax.set_xlabel("Pray daily (%)"); ax.set_ylabel("Consult the future (%)")
ax.set_title("Paso 13 — Quadrant Chart manual\n(corte por mediana, 4 grupos)",
             fontsize=10, fontweight="bold", pad=12)
ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.5)

# Panel derecho: K-Means k=3
ax = axes[1]
for cid in sorted(df_clean["cluster_kmeans"].unique()):
    subset = df_clean[df_clean["cluster_kmeans"] == cid]
    color  = COLORES_CLUSTERS[cid]
    n      = len(subset)

    ax.scatter(
        subset["Pray daily"], subset["Consult the future"],
        color=color, s=70, alpha=0.85, zorder=3,
        edgecolors="white", linewidths=0.5,
        label=f"Cluster {cid} ({n} países)"
    )
    for _, fila in subset.iterrows():
        ax.annotate(fila["Country"],
                    xy=(fila["Pray daily"], fila["Consult the future"]),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=6.5, color=color)

# Graficamos los centroides usando centroides_orig (ya calculados arriba)
for cid, vals in centroides_orig.items():
    ax.scatter(
        vals["Pray daily"], vals["Consult the future"],
        color=COLORES_CLUSTERS[cid], s=200, marker="*",   # Estrella: símbolo estándar de centroide
        zorder=5, edgecolors="black", linewidths=0.5
    )

ax.legend(fontsize=9, loc="upper left")
ax.set_xlim(0, 100); ax.set_ylim(-5, 55)
ax.set_xlabel("Pray daily (%)"); ax.set_ylabel("Consult the future (%)")
ax.set_title("Paso 14C — K-Means k=3\n(agrupación algorítmica, 5 variables)",
             fontsize=10, fontweight="bold", pad=12)
ax.grid(True, linestyle="--", alpha=0.25, linewidth=0.5)

fig.suptitle(
    "Comparación: Quadrant Chart manual vs. K-Means algorítmico",
    fontsize=13, fontweight="bold", y=1.01
)

plt.tight_layout()
plt.savefig("kmeans_vs_quadrant.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# PASO 14D: SCATTER MATRIX POR CLUSTERS (sin elipses)
# ============================================================
# C(5,2) = 10 pares posibles entre las 5 variables.
# Graficamos cada par coloreado por cluster K-Means para identificar
# en qué dimensiones los grupos se separan claramente y en cuáles se solapan.
# Disposición: grilla 4 filas × 3 columnas (10 subplots + 2 vacíos).

pares = list(combinations(COLS_NUM, 2))   # 10 pares: generados con itertools.combinations
print(f"Total de pares a graficar: {len(pares)}")

fig, axes = plt.subplots(4, 3, figsize=(18, 22))
axes = axes.flatten()   # Convertimos la grilla 4×3 en array de 12 para iterar con índice

for i, (x_col, y_col) in enumerate(pares):
    ax = axes[i]

    for cid in sorted(df_clean["cluster_kmeans"].unique()):
        subset = df_clean[df_clean["cluster_kmeans"] == cid]
        color  = COLORES_CLUSTERS[cid]
        label  = ETIQUETAS_CLUSTERS[cid]

        ax.scatter(
            subset[x_col], subset[y_col],
            color=color, s=60, alpha=0.85, zorder=3,
            edgecolors="white", linewidths=0.5, label=label
        )

        # Etiquetas solo para Cluster 1 (3 países): pocos puntos = siempre legible
        # Son también los más narrativamente relevantes (India, South Africa, Thailand)
        if cid == 1:
            for _, fila in subset.iterrows():
                ax.annotate(fila["Country"],
                            xy=(fila[x_col], fila[y_col]),
                            xytext=(5, 4), textcoords="offset points",
                            fontsize=7, color=color, fontweight="bold")

    # Centroides: reutilizamos centroides_orig calculado en el Paso 14C
    # (no recalculamos en cada iteración del loop)
    for cid, vals in centroides_orig.items():
        ax.scatter(
            vals[x_col], vals[y_col],
            color=COLORES_CLUSTERS[cid], s=180, marker="*",
            zorder=5, edgecolors="black", linewidths=0.4
        )

    ax.set_xlabel(NOMBRES_CORTOS[x_col], fontsize=8.5)
    ax.set_ylabel(NOMBRES_CORTOS[y_col], fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)
    ax.set_title(
        f"{NOMBRES_CORTOS[x_col]} vs {NOMBRES_CORTOS[y_col]}",
        fontsize=8.5, fontweight="bold", pad=8
    )
    if i == 0:
        ax.legend(fontsize=8, loc="lower right")   # Leyenda solo en el primer subplot

for j in range(len(pares), len(axes)):
    axes[j].set_visible(False)   # Ocultamos los 2 subplots vacíos (posiciones 10 y 11)

fig.suptitle(
    "K-Means k=3 — Todos los pares de variables (10 combinaciones)\n"
    "Las estrellas marcan los centroides de cada cluster",
    fontsize=13, fontweight="bold", y=1.01
)

plt.tight_layout()
plt.savefig("scatter_matrix_clusters.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# PASO 14E: SCATTER MATRIX CON ELIPSES DE CONFIANZA 90%
# ============================================================
# Agregamos elipses de confianza al scatter matrix.
# Una elipse de confianza al 90% se construye desde la covarianza del cluster:
#   - Centro    = media del cluster en esas dos variables
#   - Orientación y tamaño = eigenvectores y eigenvalores de la covarianza
# Si dos elipses no se solapan → clusters bien separados en ese par.
# Si se solapan → ese par no es discriminante para esos dos clusters.


def elipse_confianza(ax, datos_x, datos_y, color, n_std=1.645):
    """
    Dibuja una elipse de confianza ~90% sobre el eje ax.

    Parámetros:
        ax      → eje de matplotlib donde se dibuja
        datos_x → array de valores X del cluster (numpy array)
        datos_y → array de valores Y del cluster (numpy array)
        color   → color del cluster (mismo que los puntos)
        n_std   → número de std para el tamaño (1.645 ≈ 90% en normal bivariada)

    La elipse se construye desde la descomposición espectral de la covarianza:
        eigenvalores  → longitud de los semiejes (cuánto se extiende en cada dirección)
        eigenvectores → orientación de los ejes (a qué ángulo están rotados)
    """
    if len(datos_x) < 2:
        return   # Necesitamos mínimo 2 puntos para calcular covarianza

    datos = np.vstack([datos_x, datos_y])   # Matriz 2×n: fila 0 = X, fila 1 = Y

    # Matriz de covarianza 2×2:
    # [[var(x),   cov(x,y)],
    #  [cov(x,y), var(y)  ]]
    cov = np.cov(datos)

    # Descomposición espectral: eigenvalores = varianza en cada dirección
    # eigenvectores = dirección (orientación) de cada eje de la elipse
    eigenvalores, eigenvectores = np.linalg.eigh(cov)

    # Ángulo de rotación de la elipse: dirección del eje mayor
    angulo = np.degrees(np.arctan2(eigenvectores[1, 0], eigenvectores[0, 0]))

    # Ancho y alto = n_std * desviación estándar en cada dirección
    # np.sqrt(eigenvalor) = std en esa dirección
    ancho = 2 * n_std * np.sqrt(eigenvalores[0])
    alto  = 2 * n_std * np.sqrt(eigenvalores[1])

    elipse = Ellipse(
        xy=(np.mean(datos_x), np.mean(datos_y)),   # Centro = media del cluster
        width=ancho,
        height=alto,
        angle=angulo,
        facecolor=color,
        alpha=0.12,         # Muy transparente: no tapa los puntos
        edgecolor=color,
        linewidth=1.5,
        linestyle="--",     # Punteada: indica región estimada, no dato exacto
        zorder=2            # Por encima del fondo pero debajo de los puntos (zorder=3)
    )
    ax.add_patch(elipse)   # add_patch: agrega el objeto gráfico al eje


fig, axes = plt.subplots(4, 3, figsize=(18, 22))
axes = axes.flatten()

for i, (x_col, y_col) in enumerate(pares):
    ax = axes[i]

    for cid in sorted(df_clean["cluster_kmeans"].unique()):
        subset = df_clean[df_clean["cluster_kmeans"] == cid]
        color  = COLORES_CLUSTERS[cid]
        label  = ETIQUETAS_CLUSTERS[cid]

        # La elipse se dibuja antes que los puntos (zorder=2 vs 3)
        # para que los puntos queden visibles encima de la elipse
        elipse_confianza(ax, subset[x_col].values, subset[y_col].values, color)

        ax.scatter(
            subset[x_col], subset[y_col],
            color=color, s=60, alpha=0.85, zorder=3,
            edgecolors="white", linewidths=0.5, label=label
        )

        if cid == 1:   # Etiquetas solo para el cluster de 3 países
            for _, fila in subset.iterrows():
                ax.annotate(fila["Country"],
                            xy=(fila[x_col], fila[y_col]),
                            xytext=(5, 4), textcoords="offset points",
                            fontsize=7, color=color, fontweight="bold")

    # Centroides: reutilizamos centroides_orig (calculado una sola vez en Paso 14C)
    for cid, vals in centroides_orig.items():
        ax.scatter(
            vals[x_col], vals[y_col],
            color=COLORES_CLUSTERS[cid], s=180, marker="*",
            zorder=5, edgecolors="black", linewidths=0.4
        )

    ax.set_xlabel(NOMBRES_CORTOS[x_col], fontsize=8.5)
    ax.set_ylabel(NOMBRES_CORTOS[y_col], fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)
    ax.set_title(
        f"{NOMBRES_CORTOS[x_col]} vs {NOMBRES_CORTOS[y_col]}",
        fontsize=8.5, fontweight="bold", pad=8
    )
    if i == 0:
        ax.legend(fontsize=8, loc="lower right")

for j in range(len(pares), len(axes)):
    axes[j].set_visible(False)

fig.suptitle(
    "K-Means k=3 — Elipses de confianza 90% por cluster (10 pares de variables)\n"
    "Elipses sin solapamiento → clusters bien separados en ese par",
    fontsize=13, fontweight="bold", y=1.01
)

plt.tight_layout()
plt.savefig("scatter_matrix_elipses.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# PASO 14F: PARES DISCRIMINANTES — UNA IMAGEN POR PAR
# ============================================================
# Los 3 pares con mejor separación entre clusters, graficados individualmente
# con mayor resolución y espacio para etiquetar TODOS los países.
# Con una imagen entera por par, el detalle es mucho más legible.

pares_discriminantes = [
    ("Life after death", "Spirits in nature"),   # Azul bien separado, leve rojo-verde
    ("Pray daily",       "Consult the future"),  # ✓✓ PERFECTA — 3 clusters sin contacto
    ("Life after death", "Consult the future"),  # Rojo separado, leve azul-verde
]

for (x_col, y_col) in pares_discriminantes:

    fig, ax = plt.subplots(figsize=(10, 8))

    for cid in sorted(df_clean["cluster_kmeans"].unique()):
        subset = df_clean[df_clean["cluster_kmeans"] == cid]
        color  = COLORES_CLUSTERS[cid]
        label  = ETIQUETAS_CLUSTERS[cid]

        # Elipse primero (zorder=2) para que quede detrás de los puntos (zorder=3)
        elipse_confianza(ax, subset[x_col].values, subset[y_col].values, color)

        ax.scatter(
            subset[x_col], subset[y_col],
            color=color, s=80, alpha=0.85, zorder=3,
            edgecolors="white", linewidths=0.6, label=label
        )

        # En gráficos individuales tenemos espacio suficiente para etiquetar todos los países
        for _, fila in subset.iterrows():
            ax.annotate(
                fila["Country"],
                xy=(fila[x_col], fila[y_col]),
                xytext=(5, 4), textcoords="offset points",
                fontsize=7.5, color=color,
                fontweight="bold" if cid == 1 else "normal"
                # Cluster 1 (3 países) en negrita: son los más narrativamente interesantes
            )

    # Centroides: reutilizamos centroides_orig (calculado una vez en Paso 14C)
    for cid, vals in centroides_orig.items():
        ax.scatter(
            vals[x_col], vals[y_col],
            color=COLORES_CLUSTERS[cid], s=220, marker="*",
            zorder=5, edgecolors="black", linewidths=0.5
        )

    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel(x_col, fontsize=11)
    ax.set_ylabel(y_col, fontsize=11)
    ax.set_title(
        f"K-Means k=3 — {x_col} vs {y_col}\n"
        f"Elipses de confianza 90% — 35 países",
        fontsize=12, fontweight="bold", pad=14
    )
    ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)

    # Nombre del archivo: basado en las variables del par, sin espacios
    nombre_archivo = (
        f"par_{x_col.lower().replace(' ', '_')}"
        f"_vs_{y_col.lower().replace(' ', '_')}.png"
    )

    plt.tight_layout()
    plt.savefig(nombre_archivo, dpi=180, bbox_inches="tight")   # dpi=180: mayor resolución
    plt.show()
    print(f"Guardado: {nombre_archivo}")

    # ============================================================
# PASO 15: STORYTELLING — VISUALIZACIÓN FINAL
# ============================================================
# Objetivo: construir una figura única para presentación ejecutiva y LinkedIn
# con principios de decluttering y narrativa clara.
#
# Gráfico central: Pray daily vs Consult the future
# Justificación del par (doble respaldo estadístico):
#   1. Único par con separación PERFECTA entre los 3 clusters (elipses sin contacto)
#   2. Son las 2 variables con MAYOR coeficiente de variación del dataset:
#      Consult the future: CV = 62.5% | Pray daily: CV = 55.6%
#      → El mundo está más dividido exactamente donde los clusters son más distintos.

# --- ESTILO GLOBAL DEL GRÁFICO ---
plt.rcParams.update({
    "font.family":       "sans-serif",   # Fuente limpia, apta para pantallas y PDF
    "axes.spines.top":   False,          # Elimina borde superior (decluttering)
    "axes.spines.right": False,          # Elimina borde derecho (decluttering)
})

fig, ax = plt.subplots(figsize=(14, 10))   # Grande: apto para presentación y LinkedIn

ax.set_facecolor("#FFFFFF")        # Fondo del área del gráfico: blanco puro
fig.patch.set_facecolor("#F9F9F9") # Fondo de la figura: gris muy claro (diferencia del área)

# --- ELIPSES DE CONFIANZA AL 90% ---
# Se dibujan primero para que queden como capa de fondo (zorder=2)
# La función elipse_confianza está definida en el Paso 14E
for cid in sorted(df_clean["cluster_kmeans"].unique()):
    subset = df_clean[df_clean["cluster_kmeans"] == cid]
    elipse_confianza(
        ax,
        subset["Pray daily"].values,
        subset["Consult the future"].values,
        COLORES_CLUSTERS[cid]
    )

# --- SCATTER: PUNTOS POR CLUSTER ---
for cid in sorted(df_clean["cluster_kmeans"].unique()):
    subset = df_clean[df_clean["cluster_kmeans"] == cid]
    ax.scatter(
        subset["Pray daily"],
        subset["Consult the future"],
        color=COLORES_CLUSTERS[cid],
        s=90,               # Levemente más grande que en análisis exploratorios
        alpha=0.85,
        zorder=4,           # Encima de las elipses (zorder=2)
        edgecolors="white",
        linewidths=0.8
    )

# --- COLOMBIA: DESTACADA CON MARCADOR ESPECIAL ---
# Colombia queda en Cluster 2 (Institucional): alta práctica religiosa,
# baja consulta esotérica. Interesante para audiencia latinoamericana.
colombia = df_clean[df_clean["Country"] == "Colombia"].iloc[0]
ax.scatter(
    colombia["Pray daily"],
    colombia["Consult the future"],
    color=COLORES_CLUSTERS[2],   # Mismo color del cluster (verde)
    s=180,                        # Punto más grande: visible entre sus vecinos
    zorder=5,
    edgecolors="#1A5E10",         # Borde verde oscuro: diferenciación intra-cluster
    linewidths=2.2
)

# --- ETIQUETAS DE PAÍSES SELECCIONADOS ---
# Criterio de selección:
#   Cluster 1 (rojo): todos (3 países — son el hallazgo central)
#   Cluster 0 y 2: representantes extremos y casos de interés narrativo
# No etiquetamos todos: 35 etiquetas simultáneas = ruido visual
paises_a_etiquetar = {
    # Cluster 1 — Difuso intenso: los 3 países, en negrita
    "India":        {"offset": (5,  5),  "fw": "bold"},
    "South Africa": {"offset": (5,  5),  "fw": "bold"},
    "Thailand":     {"offset": (5, 5), "fw": "bold"},
    # Cluster 0 — Secular: extremos y casos reconocibles
    "Sweden":       {"offset": (5,   5), "fw": "normal"},
    "Japan":        {"offset": (-12, -12), "fw": "normal"},
    "France":       {"offset": (5,   5), "fw": "normal"},
    "Israel":       {"offset": (5,   5), "fw": "normal"},
    "Poland":         {"offset": (5, 5), "fw": "normal"},
    # Cluster 2 — Institucional: extremos + Colombia destacada
    "Indonesia":    {"offset": (5,   5), "fw": "normal"},
    "Ghana":        {"offset": (5, 5), "fw": "normal"},
    "Colombia":     {"offset": (-15,   -18), "fw": "bold"},   # Bold: caso de interés especial
    "Nigeria":      {"offset": (5, 5), "fw": "normal"},
    "Bangladesh":   {"offset": (5, 5), "fw": "normal"},
}

for _, fila in df_clean.iterrows():
    pais = fila["Country"]
    if pais not in paises_a_etiquetar:
        continue   # Saltamos países no seleccionados

    cfg         = paises_a_etiquetar[pais]
    cid         = fila["cluster_kmeans"]
    color_label = "#1A5E10" if pais == "Colombia" else COLORES_CLUSTERS[cid]
    # Colombia: verde más oscuro para que destaque dentro de su cluster

    ax.annotate(
        pais,
        xy=(fila["Pray daily"], fila["Consult the future"]),
        xytext=cfg["offset"],
        textcoords="offset points",
        fontsize=10,
        color=color_label,
        fontweight=cfg["fw"],
        zorder=6   # Encima de puntos y elipses
    )

# --- ANOTACIÓN DE COLOMBIA: PATRÓN REGIONAL, NO ANOMALÍA ---
# Colombia se destaca no como caso excepcional sino como ejemplo claro
# del patrón del Cluster 2: fe institucional + alta creencia en espíritus en la naturaleza.
# La anotación conecta el punto con el hallazgo del post.
ax.annotate(
    "70% believe nature\nhas spirits — like\nmost of its cluster\n(Avg. 63% believe\nin nature spirits)",
    xy=(colombia["Pray daily"], colombia["Consult the future"]),   # Punta de la flecha: punto de Colombia
    xytext=(colombia["Pray daily"] - 22, colombia["Consult the future"] + 14),
    # xytext: posición del texto — desplazado arriba-izquierda para evitar solapamiento
    fontsize=9,
    color="#1A5E10",        # Verde oscuro: mismo que la etiqueta de Colombia
    style="italic",
    zorder=8,
    arrowprops=dict(
        arrowstyle="-",     # Línea simple sin punta: más sutil que una flecha
        color="#1A5E10",
        linewidth=0.8,
        alpha=0.6
    )
)

# --- CENTROIDES ---
# Las estrellas marcan el centro estadístico de cada cluster
# centroides_orig fue calculado en el Paso 14C y se reutiliza aquí
for cid, vals in centroides_orig.items():
    ax.scatter(
        vals["Pray daily"],
        vals["Consult the future"],
        color=COLORES_CLUSTERS[cid],
        s=260,
        marker="*",          # Estrella: símbolo estándar para centroides
        zorder=7,
        edgecolors="white",
        linewidths=0.8
    )

# --- ANOTACIONES DESCRIPTIVAS DE CLUSTER ---
# Reemplazamos la leyenda externa por etiquetas contextuales dentro del gráfico.
# Cada caja está posicionada manualmente en el espacio vacío de su cluster.
anotaciones_clusters = [
    # (x_datos, y_datos, título, descripción, color_cluster)
    (3, 24,
     "Secular World",
     "Low practice & low esotericism\nMainly Europe + East Asia",
     COLORES_CLUSTERS[0]),
    (33, 46,
     "Spiritual Blend",
     "High across all belief dimensions\nIndia · South Africa · Thailand",
     COLORES_CLUSTERS[1]),
    (80, 30,
     "Institutional Faith",
     "High practice, low esotericism\nLatin America · Africa · SE Asia",
     COLORES_CLUSTERS[2]),
]

for (x, y, titulo, desc, color) in anotaciones_clusters:
    # Título del cluster
    ax.text(
        x, y, titulo,
        fontsize=14, fontweight="bold", color=color, zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor=color,
            alpha=0.88,
            linewidth=1.2
        )
    )
    # Descripción debajo del título (fuera de la bbox para no agrandarla)
    ax.text(
        x, y - 4.5, desc,
        fontsize=12, color=color, alpha=0.85,
        zorder=8, linespacing=1.45
    )

# --- ANOTACIÓN: JUSTIFICACIÓN ESTADÍSTICA DEL PAR ELEGIDO ---
# Esquina superior izquierda: por qué Pray daily vs Consult the future
# El doble respaldo (separación perfecta + CV más alto) no es casual
ax.text(
    0.015, 0.985,
    "Why this pair?\n"
    "Highest polarization in the dataset:\n"
    "  Consult the future  CV = 62.5 %\n"
    "  Pray daily              CV = 55.6 %",
    transform=ax.transAxes,   # Coordenadas relativas al eje (0=izq, 1=der)
    fontsize=12, color="#555555",
    va="top", ha="left", linespacing=1.55,
    bbox=dict(
        boxstyle="round,pad=0.45",
        facecolor="#F3F3F3",
        edgecolor="#CCCCCC",
        alpha=0.92, linewidth=0.8
    )
)

# --- ANOTACIÓN: INSIGHT PRINCIPAL ---
# Esquina inferior derecha: el hallazgo clave en una línea
ax.text(
    0.99, 0.020,
    "✦  Only variable pair with perfect cluster separation — no ellipse overlap",
    transform=ax.transAxes,
    fontsize=12, color="#444444",
    va="bottom", ha="right",
    style="italic"
)

# --- LÍNEAS DE MEDIANAS (referencia sutil) ---
# Muy tenues: orientan al lector sin competir con los clusters
mediana_pray    = df_clean["Pray daily"].median()
mediana_consult = df_clean["Consult the future"].median()

ax.axvline(x=mediana_pray,    color="#E0E0E0", linewidth=1, linestyle="--", zorder=1)
ax.axhline(y=mediana_consult, color="#E0E0E0", linewidth=1, linestyle="--", zorder=1)

ax.text(mediana_pray + 0.6, 53.2, f"Global median: {mediana_pray:.0f}%",
        fontsize=10, color="#C0C0C0", ha="left")
ax.text(0.8, mediana_consult + 0.5, f"Median: {mediana_consult:.0f}%",
        fontsize=10, color="#C0C0C0", ha="left")

# --- ETIQUETAS DE EJES ---
ax.set_xlabel(
    "Pray daily  (% of adults who pray at least once a day)",
    fontsize=12, labelpad=8, color="#333333"
)
ax.set_ylabel(
    "Consult the future  (% of adults who consult fortune tellers or horoscopes)",
    fontsize=12, labelpad=8, color="#333333"
)

# --- TÍTULO PRINCIPAL Y SUBTÍTULO ---
# suptitle: título grande encima de la figura
fig.suptitle(
    "Three Worlds of Belief",
    fontsize=22, fontweight="bold", color="#1A1A1A",
    y=0.95
)
# set_title: subtítulo más pequeño en el área del eje
ax.set_title(
    "How 35 countries cluster by daily prayer vs. esoteric practice  "
    "—  Pew Research 2023–2024",
    fontsize=16, fontweight="bold", color="#1A1A1A", pad=16
)

# --- LÍMITES, CUADRÍCULA Y TICKS ---
ax.set_xlim(0, 100)
ax.set_ylim(0, 55)
ax.grid(True, linestyle="--", alpha=0.2, linewidth=0.5, color="#999999")
ax.tick_params(colors="#777777", labelsize=12)

# --- FUENTE EN EL PIE DE LA FIGURA ---
fig.text(
    0.99, 0.005,
    "Source: Pew Research Center 2023–2024  |  n = 35 countries  "
    "|  K-Means clustering (k=3)  |  90% confidence ellipses",
    ha="right", va="bottom",
    fontsize=10, color="#BBBBBB", style="italic"
)

# rect=[left, bottom, right, top]: deja espacio para suptitle y footer
plt.tight_layout(rect=[0, 0.02, 1, 0.97])

plt.savefig(
    "three_worlds_of_belief.png",
    dpi=200,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()   # Preserva el fondo gris claro de la figura
)
plt.show()
print("Guardado: three_worlds_of_belief.png")


# ============================================================
# PASO 16: ANÁLISIS DE COLOMBIA
# ============================================================
# Bloque de verificación para respaldar las afirmaciones del post de LinkedIn.
# Tres preguntas concretas:
#   1. ¿Cuáles son los 5 valores de Colombia?
#   2. ¿En qué posición queda en el ranking de cada variable?
#   3. ¿Es Colombia un caso atípico dentro del Cluster 2 en Spirits in nature?

print("\n" + "=" * 60)
print("ANÁLISIS DE COLOMBIA — Respaldo del post de LinkedIn")
print("=" * 60)

# --- BLOQUE 1: PERFIL COMPLETO DE COLOMBIA ---
# Extraemos la fila de Colombia y la mostramos en formato vertical
# para leerla fácilmente variable por variable
colombia_row = df_clean[df_clean["Country"] == "Colombia"].iloc[0]

print("\n--- Perfil completo ---")
for col in COLS_NUM:
    valor = colombia_row[col]
    print(f"  {col:<35} {valor:.0f}%")

print(f"\n  Cluster asignado: {int(colombia_row['cluster_kmeans'])} "
      f"({ETIQUETAS_CLUSTERS[int(colombia_row['cluster_kmeans'])]})")

# --- BLOQUE 2: POSICIÓN EN EL RANKING DE CADA VARIABLE ---
# Para cada variable, calculamos en qué posición queda Colombia
# entre los 35 países (1 = el más alto, 35 = el más bajo).
# Esto contextualiza cada número: no es lo mismo 70% si todos están en 65-75%
# que si Colombia es el único a ese nivel.

print("\n--- Posición de Colombia en el ranking de cada variable (1 = más alto) ---")
for col in COLS_NUM:
    # rank(ascending=False): el valor más alto recibe rango 1
    ranking = df_clean[col].rank(ascending=False, method="min")
    posicion = int(ranking[colombia_row.name])   # .name es el índice de la fila de Colombia
    valor    = colombia_row[col]
    print(f"  {col:<35} {valor:.0f}%  →  puesto {posicion} de 35")

# --- BLOQUE 3: COLOMBIA DENTRO DEL CLUSTER 2 EN SPIRITS IN NATURE ---
# El hallazgo clave del post: Colombia tiene 70% en Spirits in nature
# a pesar de ser un país de Fe Institucional.
# Pregunta: ¿es el único caso en su cluster, o hay más?

print("\n--- Spirits in nature en el Cluster 2 (Fe Institucional) ---")
cluster2 = df_clean[df_clean["cluster_kmeans"] == 2][["Country", "Spirits in nature"]]\
    .sort_values("Spirits in nature", ascending=False)\
    .reset_index(drop=True)   # Reindexamos para que la posición empiece en 0

# Imprimimos todos los países del cluster con su valor
for _, fila in cluster2.iterrows():
    # Marcamos Colombia con una flecha para que resalte en la consola
    marca = " ← Colombia" if fila["Country"] == "Colombia" else ""
    print(f"  {fila['Country']:<20} {fila['Spirits in nature']:.0f}%{marca}")

# Calculamos cuántos países del Cluster 2 superan el 60% en Spirits in nature
umbral   = 60   # Umbral arbitrario pero narrativamente relevante
por_encima = cluster2[cluster2["Spirits in nature"] >= umbral]
print(f"\n  Países del Cluster 2 con Spirits in nature ≥ {umbral}%: "
      f"{len(por_encima)} de {len(cluster2)}")
print(f"  → {', '.join(por_encima['Country'].tolist())}")

# Comparamos la media del cluster con el valor de Colombia
media_cluster2_spirits = cluster2["Spirits in nature"].mean()
print(f"\n  Media de Spirits in nature en Cluster 2: {media_cluster2_spirits:.1f}%")
print(f"  Colombia:                                  {colombia_row['Spirits in nature']:.0f}%")
print(f"  Diferencia vs media del cluster:           "
      f"{colombia_row['Spirits in nature'] - media_cluster2_spirits:+.1f} puntos")

# --- BLOQUE 4: COMPARACIÓN DE COLOMBIA CON LOS CENTROIDES ---
# ¿Qué tan "típico" es Colombia dentro de su cluster?
# Distancia entre el valor de Colombia y el centroide del Cluster 2 en cada variable.

print("\n--- Colombia vs centroide del Cluster 2 ---")
centroide_c2 = centroides_orig[2]   # Dict de valores originales del centroide, calculado en Paso 14C
for col in COLS_NUM:
    diff = colombia_row[col] - centroide_c2[col]
    print(f"  {col:<35} Colombia: {colombia_row[col]:.0f}%  "
          f"Centroide: {centroide_c2[col]:.1f}%  "
          f"Δ: {diff:+.1f} pp")
    
#Fin
#   

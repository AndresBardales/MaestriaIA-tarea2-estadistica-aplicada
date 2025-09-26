# -*- coding: utf-8 -*-
"""
tarea2_acuaponia.py
Análisis EDA para un sistema de acuaponía (cumple Partes I–IV)

Uso:
  python tarea2_acuaponia.py --csv IoTPond_synthetic_realistic.csv
"""

import argparse
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings("ignore")

# ---------- Estética de gráficos ----------
plt.style.use("seaborn-v0_8")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 10


# =============================================================================
# CARGA Y LIMPIEZA BÁSICA
# =============================================================================
def cargar_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Elimina columnas duplicadas (p.ej., dos "Weight (g)")
    dups = df.columns[df.columns.duplicated()].unique()
    if len(dups) > 0:
        print("Columnas duplicadas eliminadas (mantengo la primera):", list(dups))
        df = df.loc[:, ~df.columns.duplicated()]

    # Detecta la columna de fecha (si existe) y convierte a datetime
    date_cols_posibles = ["date", "Date", "timestamp", "Datetime", "Fecha"]
    date_col = next((c for c in date_cols_posibles if c in df.columns), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", infer_datetime_format=True)
        print(f"\nColumna de fecha/hora detectada: '{date_col}'")
    else:
        print("\nNo se detectó una columna de fecha/hora.")

    print(f"Dataset cargado: {len(df):,} filas, {df.shape[1]} columnas")
    return df


# =============================================================================
# PARTE I
# =============================================================================
def parte_I_descripcion(df: pd.DataFrame, target_col: str):
    print("\n" + "=" * 60)
    print("PARTE I: DESCRIPCIÓN DEL DATASET")
    print("=" * 60)

    print("I.1) Nota: Para inspiración y datasets similares se revisó Kaggle (https://www.kaggle.com/).")

    # Heurística sencilla para detectar numéricas/categóricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    # Si el target es numérico y aparece en numeric_cols, lo contamos dentro
    if target_col in numeric_cols:
        pass

    print("\nI.2) Requisitos mínimos del dataset:")
    print(f" - Variables numéricas detectadas: {len(numeric_cols)} -> {numeric_cols}")
    print(f" - Variables categóricas detectadas: {len(cat_cols)} -> {cat_cols}")
    faltantes_num = df[numeric_cols].isnull().any().any()
    ejemplos_falt = df[numeric_cols].isnull().sum()
    ejemplos_falt = ejemplos_falt[ejemplos_falt > 0].index.tolist()
    print(f" - ¿Tiene faltantes en algunas numéricas? {faltantes_num} (ej.: {ejemplos_falt[:5]})")

    print("\nI.3) Descripción de variables (¿qué mide cada una?):")
    descripciones = {
        "Temperature (C)": "Temperatura del agua (°C), clave para metabolismo y oxígeno.",
        "Turbidity(NTU)": "Turbidez (NTU), partículas en suspensión; claridad del agua.",
        "Dissolved Oxygen (mg/L)": "Oxígeno disuelto (mg/L), esencial para respiración de peces.",
        "PH": "Acidez/alcalinidad (0–14).",
        "Ammonia (mg/L)": "Amoníaco (mg/L), compuesto tóxico a concentraciones altas.",
        "Nitrate (mg/L)": "Nitratos (mg/L), producto del ciclo del nitrógeno.",
        "Total_length (cm)": "Longitud total del pez (cm), indicador de crecimiento.",
        "Weight (g)": "Peso del pez (g), variable dependiente para el análisis.",
    }
    for k, v in descripciones.items():
        if k in df.columns:
            print(f" - {k}: {v}")


# =============================================================================
# PARTE II
# =============================================================================
def parte_II_separar_imputar(df: pd.DataFrame, target_col: str):
    print("\n" + "=" * 60)
    print("PARTE II: SEPARACIÓN Y TRATAMIENTO DE FALTANTES")
    print("=" * 60)

    # Define columnas de interés si existen en el dataset
    numeric_candidates = [
        "Temperature (C)", "Turbidity(NTU)", "Dissolved Oxygen (mg/L)", "PH",
        "Ammonia (mg/L)", "Nitrate (mg/L)", "Total_length (cm)", "Weight (g)"
    ]
    cat_candidates = ["date", "Date", "entry_id", "fish_type", "growth_stage", "tank_location"]

    numeric_cols = [c for c in numeric_candidates if c in df.columns]
    cat_cols = [c for c in cat_candidates if c in df.columns and c != target_col]

    print(f"Variable dependiente (y): {target_col}")

    X_numeric = df[[c for c in numeric_cols if c != target_col]].copy()
    X_categoric = df[cat_cols].copy()
    y = df[target_col].copy()

    print("\nII.1) Dimensiones:")
    print(f" - X numéricas: {X_numeric.shape} | X categóricas: {X_categoric.shape} | y: {y.shape}")

    # II.2) Imputación con PROMEDIO (consigna)
    print("\nII.2) Imputación de faltantes con PROMEDIO (consigna II.2)")
    nulos_antes = X_numeric.isnull().sum()
    nulos_antes = nulos_antes[nulos_antes > 0]
    if len(nulos_antes) > 0:
        print("  Nulos ANTES (solo >0):")
        print(nulos_antes)
    else:
        print("  No hay nulos en X numéricas antes de imputar.")

    X_numeric_imputed = X_numeric.apply(lambda s: pd.to_numeric(s, errors="coerce")).copy()
    for col in X_numeric_imputed.columns:
        mean_val = X_numeric_imputed[col].mean()
        X_numeric_imputed[col] = X_numeric_imputed[col].fillna(mean_val)

    # Target: también con media si tiene nulos
    y = pd.to_numeric(y, errors="coerce")
    if y.isnull().any():
        y = y.fillna(y.mean())

    nulos_despues = X_numeric_imputed.isnull().sum()
    nulos_despues = nulos_despues[nulos_despues > 0]
    if len(nulos_despues) == 0:
        print("  No quedaron nulos en X numéricas.")
    else:
        print("  Nulos DESPUÉS (solo >0):")
        print(nulos_despues)

    return X_numeric_imputed, X_categoric, y


# =============================================================================
# PARTE III
# =============================================================================
def parte_III_categoricas(X_categoric: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PARTE III: CONVERSIÓN DE VARIABLES CATEGÓRICAS")
    print("=" * 60)

    if X_categoric.empty:
        print("No hay variables categóricas.")
        return pd.DataFrame(), pd.DataFrame(), {}

    # Label Encoding
    print("\nIII.1) Label Encoding (forma numérica)")
    encoders = {}
    X_cat_numeric = X_categoric.copy()
    for col in X_categoric.columns:
        le = LabelEncoder()
        X_cat_numeric[col + "_encoded"] = le.fit_transform(X_categoric[col].astype(str))
        encoders[col] = le
        print(f"  {col}: {len(le.classes_)} categorías")

    # One-Hot Encoding (evitamos explotar 'date')
    print("\nIII.2) One-Hot Encoding (variables dummy)")
    dummies = []
    used = []
    for col in ["fish_type", "growth_stage", "tank_location"]:
        if col in X_categoric.columns:
            d = pd.get_dummies(X_categoric[col], prefix=col)
            dummies.append(d)
            used.append(col)
    # entry_id -> top 10 + Other
    if "entry_id" in X_categoric.columns:
        top = X_categoric["entry_id"].astype(str).value_counts().head(10).index
        tmp = X_categoric["entry_id"].astype(str).where(X_categoric["entry_id"].astype(str).isin(top), "Other")
        d = pd.get_dummies(tmp, prefix="entry_id")
        dummies.append(d)
        used.append("entry_id")

    if len(dummies) > 0:
        X_dummies = pd.concat(dummies, axis=1)
        for u in used:
            print(f"  {u}: {X_dummies.filter(like=f'{u}_').shape[1]} dummies")
    else:
        X_dummies = pd.DataFrame()
        print("  (No se generaron dummies)")

    return X_cat_numeric, X_dummies, encoders


# =============================================================================
# PARTE IV
# =============================================================================
def parte_IV_eda(X_num: pd.DataFrame, y: pd.Series, X_cat_for_plots: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PARTE IV: ANÁLISIS EXPLORATORIO")
    print("=" * 60)

    df_all = pd.concat([X_num, y.rename("Weight (g)")], axis=1)

    # a) Conteo
    print("\nIV.1.a) Número de valores por variable")
    print(df_all.count())

    # b) Tendencia central
    print("\nIV.1.b) Medidas de tendencia central")
    tendencia = pd.DataFrame({
        "Media": df_all.mean(numeric_only=True),
        "Mediana": df_all.median(numeric_only=True),
        "Moda": df_all.mode(numeric_only=True).iloc[0]
    })
    print(tendencia.round(3))

    # c) & f) Dispersión + CV
    print("\nIV.1.c,f) Medidas de dispersión")
    std_ = df_all.std(numeric_only=True)
    var_ = df_all.var(numeric_only=True)
    rng_ = df_all.max(numeric_only=True) - df_all.min(numeric_only=True)
    iqr_ = df_all.quantile(0.75, numeric_only=True) - df_all.quantile(0.25, numeric_only=True)
    mean_ = df_all.mean(numeric_only=True).replace(0, np.nan)
    cv_ = std_ / mean_
    disp = pd.DataFrame({
        "DesvEst": std_,
        "Varianza": var_,
        "Rango": rng_,
        "IQR": iqr_,
        "Coef_Variación": cv_
    })
    print(disp.round(3))

    # d) Posición (describe con percentiles)
    print("\nIV.1.d) Medidas de posición (percentiles)")
    print(df_all.describe(percentiles=[.10, .25, .50, .75, .90]).round(3))

    # e) Sesgo y curtosis
    print("\nIV.1.e) Sesgo y curtosis")
    ses_curt = pd.DataFrame({
        "Sesgo": df_all.skew(numeric_only=True),
        "Curtosis": df_all.kurtosis(numeric_only=True)
    })
    print(ses_curt.round(3))

    # g) Matriz de correlación + heatmap
    print("\nIV.1.g) Matriz de correlación")
    corr = df_all.corr(numeric_only=True)
    print(corr.round(3))

    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, annot=True, cmap="Reds", vmin=-1, vmax=1, square=True)
    plt.title("Matriz de Correlación")
    plt.tight_layout()
    plt.show()

    # j) Histogramas
    df_all.hist(bins=30, figsize=(20, 15))
    plt.suptitle("Histogramas de Variables Numéricas")
    plt.tight_layout()
    plt.show()

    # h) Boxplots categórica vs numéricas (dinámico y sin ejes vacíos)
    if not X_cat_for_plots.empty:
        # Elegimos una categórica de baja/mediana cardinalidad
        cand = [c for c in ["growth_stage", "fish_type", "tank_location", "entry_id"] if c in X_cat_for_plots.columns]
        cat_col = cand[0] if len(cand) else None

        if cat_col:
            # limitar a 5 categorías más frecuentes
            cats = X_cat_for_plots[cat_col].astype(str)
            top5 = cats.value_counts().head(5).index
            cats = cats.where(cats.isin(top5), np.nan)

            num_vars = [c for c in df_all.columns if c != "Weight (g)"] + ["Weight (g)"]
            cols = 2
            rows = math.ceil(len(num_vars) / cols)
            fig, axes = plt.subplots(rows, cols, figsize=(20, 6 * rows))
            axes = np.array(axes).reshape(-1)

            for i, v in enumerate(num_vars):
                s = pd.to_numeric(df_all[v], errors="coerce")
                df_box = pd.DataFrame({cat_col: cats, v: s}).dropna()
                if df_box.empty:
                    axes[i].axis("off")
                    continue

                sns.boxplot(data=df_box, x=cat_col, y=v, ax=axes[i])
                axes[i].set_title(f"{v} por {cat_col}")
                axes[i].tick_params(axis="x", rotation=45)

            for j in range(i + 1, len(axes)):
                axes[j].axis("off")

            plt.tight_layout()
            plt.show()

    # Guarda tablas clave para el reporte
    tendencia.to_csv("tendencia_central_resumen.csv")
    disp.to_csv("medidas_dispersion.csv")
    corr.to_csv("matriz_correlacion.csv")

    print("\nArchivos generados:")
    print("- tendencia_central_resumen.csv")
    print("- medidas_dispersion.csv")
    print("- matriz_correlacion.csv")


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="IoTPond_synthetic_realistic.csv",
                    help="Ruta al archivo CSV a analizar")
    ap.add_argument("--target", type=str, default="Weight (g)",
                    help="Nombre de la variable dependiente")
    args = ap.parse_args()

    print("=" * 80)
    print("ANÁLISIS ESTADÍSTICO COMPLETO DE DATASET (Acuaponía)")
    print("=" * 80)

    df = cargar_dataset(args.csv)
    parte_I_descripcion(df, target_col=args.target)
    X_num, X_cat, y = parte_II_separar_imputar(df, target_col=args.target)

    # Parte III (conversión de categóricas)
    X_cat_numeric, X_dummies, _ = parte_III_categoricas(X_cat)

    # Para gráficas/tablas de frecuencias usamos las categóricas "legibles"
    X_cat_for_plots = X_cat.copy()

    # Parte IV (EDA)
    parte_IV_eda(X_num, y, X_cat_for_plots)

    # Tablas de frecuencia (top-10) – opcional en texto
    if not X_cat_for_plots.empty:
        print("\nIV.1.i) Tablas de distribución de frecuencias (top-10)")
        for col in X_cat_for_plots.columns:
            vc = X_cat_for_plots[col].astype(str).value_counts().head(10)
            rel = (vc / len(X_cat_for_plots) * 100).round(2)
            tabla = pd.DataFrame({"Frecuencia": vc, "Porcentaje": rel})
            print(f"\n{col}:")
            print(tabla)

    print("\n" + "=" * 60)
    print("¡ANÁLISIS COMPLETADO EXITOSAMENTE!")
    print("=" * 60)


if __name__ == "__main__":
    main()

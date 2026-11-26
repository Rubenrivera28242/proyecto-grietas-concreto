# ======================================================================
# Paso 2 del proyecto: limpieza de la tabla de fotos con Pandas
# Mismos pasos de la práctica de clase, aplicados al tema de grietas
# ======================================================================
import pandas as pd


def separador(titulo):
    print("=" * 70)
    print(titulo)
    print("=" * 70)


separador("📂 1. Cargar la tabla cruda")
ruta = "grietas_crudo.csv"
df = pd.read_csv(ruta)
print(df.head())
print(df.info())

separador("🧹 2. Limpieza de nombres de columnas")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print(df.columns)

separador("🏷️ 3. Traducir la clase a español")
df["clase"] = df["clase"].replace({"Positive": "Con grieta", "Negative": "Sin grieta"})
print(df["clase"].value_counts(dropna=False))

separador("🎯 4. Convertir las medidas a número")
columnas_numericas = ["ancho_px", "alto_px", "tamano_kb", "brillo", "contraste", "pct_oscuros", "pct_bordes"]
for col in columnas_numericas:
    df[col] = pd.to_numeric(df[col], errors="coerce")
print(df.dtypes)

separador("♻️ 5. Quitar fotos repetidas (misma huella)")
print("Filas antes:", len(df))
print("Fotos repetidas:", df.duplicated(subset="huella").sum())
df = df.drop_duplicates(subset="huella")
print("Filas después:", len(df))

separador("🕳️ 6. Datos nulos")
print(df.isnull().sum())
# Una foto sin clase o sin medidas (archivo dañado) no sirve para el análisis
df = df.dropna(subset=["clase", "brillo", "pct_oscuros", "pct_bordes"])
print("Filas después de quitar nulos:", len(df))

separador("🔍 7. Revisar fotos fuera de lo normal")
muy_oscuras = df[df["brillo"] < 40]
muy_claras = df[df["brillo"] > 245]
print("Fotos casi negras:", len(muy_oscuras))
print("Fotos casi blancas:", len(muy_claras))
df = df[df["brillo"].between(40, 245)]

separador("✏️ 8. Redondear las medidas")
for col in ["brillo", "contraste", "pct_oscuros", "pct_bordes"]:
    df[col] = df[col].round(2)
df = df.drop(columns=["huella"]).reset_index(drop=True)
print(df.head())

separador("💾 9. Exportar el dataset limpio (Excel y CSV)")
df.to_csv("grietas_limpio.csv", index=False)
df.to_excel("grietas_limpio.xlsx", index=False)
print("Archivos exportados: grietas_limpio.csv y grietas_limpio.xlsx")

separador("🔎 10. Consultas con los datos limpios")
print(df["clase"].value_counts())
print(df.groupby("clase")[["brillo", "contraste", "pct_oscuros", "pct_bordes"]].mean().round(2))
print(df.groupby("clase")[["pct_oscuros", "pct_bordes"]].median().round(2))
print(df[["ancho_px", "alto_px"]].value_counts().head())
print(df["pct_oscuros"].describe().round(2))

separador("✅ Fin de la limpieza")

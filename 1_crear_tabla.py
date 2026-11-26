# ======================================================================
# Paso 1 del proyecto: convertir las fotos de Kaggle en una tabla (CSV)
# Dataset: Concrete Crack Images for Classification (archive.zip)
# Cada fila de la tabla es una foto y cada columna una medida de la foto
# ======================================================================
import os
import io
import zipfile
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

RUTA_ZIP = os.path.join(os.path.expanduser("~"), "Downloads", "archive.zip")


def separador(titulo):
    print("=" * 70)
    print(titulo)
    print("=" * 70)


def medir_foto(datos_bytes):
    """Calcula las medidas de una foto a partir de sus bytes."""
    img = Image.open(io.BytesIO(datos_bytes))
    ancho, alto = img.size
    gris = np.asarray(img.convert("L"), dtype=float)   # foto en escala de grises (0 = negro, 255 = blanco)

    brillo = gris.mean()                 # qué tan clara es la foto
    contraste = gris.std()               # qué tanto cambian los tonos
    # Las grietas son líneas más oscuras que el concreto que las rodea
    pct_oscuros = (gris < brillo * 0.75).mean() * 100
    # Bordes: cambios bruscos de tono entre píxeles vecinos (el contorno de una grieta)
    cambio_x = np.abs(np.diff(gris, axis=1))[:-1, :]
    cambio_y = np.abs(np.diff(gris, axis=0))[:, :-1]
    pct_bordes = ((cambio_x + cambio_y) > 40).mean() * 100

    return ancho, alto, brillo, contraste, pct_oscuros, pct_bordes


separador("📦 1. Abrir el archivo de Kaggle")
print("Archivo:", RUTA_ZIP)
zip_kaggle = zipfile.ZipFile(RUTA_ZIP)
fotos = [n for n in zip_kaggle.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
print("Fotos encontradas:", len(fotos))

separador("📏 2. Medir cada foto (puede tardar unos minutos)")
filas = []
for i, nombre in enumerate(fotos, start=1):
    partes = nombre.lower().replace("\\", "/").split("/")
    if "positive" in partes:
        clase = "Positive"
    elif "negative" in partes:
        clase = "Negative"
    else:
        clase = None

    datos = zip_kaggle.read(nombre)
    huella = hashlib.md5(datos).hexdigest()     # identifica fotos repetidas
    try:
        ancho, alto, brillo, contraste, oscuros, bordes = medir_foto(datos)
    except Exception:
        ancho = alto = brillo = contraste = oscuros = bordes = None   # foto dañada

    filas.append({
        "Archivo": os.path.basename(nombre),
        "Clase": clase,
        "Ancho_px": ancho,
        "Alto_px": alto,
        "Tamano_KB": round(len(datos) / 1024, 2),
        "Brillo": brillo,
        "Contraste": contraste,
        "Pct_Oscuros": oscuros,
        "Pct_Bordes": bordes,
        "Huella": huella,
    })
    if i % 5000 == 0:
        print(f"  {i} de {len(fotos)} fotos medidas")

separador("💾 3. Guardar la tabla cruda")
df = pd.DataFrame(filas)
df.to_csv("grietas_crudo.csv", index=False)
print(df.head())
print("Tabla guardada: grietas_crudo.csv con", len(df), "filas")

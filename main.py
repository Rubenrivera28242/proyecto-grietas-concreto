import io
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from PIL import Image

# Ejecutar en la terminal (con el entorno .venv activado):
#   streamlit run main.py

st.set_page_config(page_title="Grietas en concreto", page_icon="🏗️", layout="wide")

# ----------------------------------------------------------------------
# Carga de datos: primero desde GitHub y, si no hay internet, desde la carpeta
# ----------------------------------------------------------------------
RUTA_GITHUB = "https://raw.githubusercontent.com/Rubenrivera28242/proyecto-grietas-concreto/main/grietas_limpio.csv"


@st.cache_data
def cargar_datos():
    try:
        return pd.read_csv(RUTA_GITHUB)
    except Exception:
        return pd.read_csv("grietas_limpio.csv")


def medir_foto(img):
    """Mismas medidas que se usaron para crear la tabla (1_crear_tabla.py)."""
    gris = np.asarray(img.convert("L"), dtype=float)
    brillo = gris.mean()
    contraste = gris.std()
    pct_oscuros = (gris < brillo * 0.75).mean() * 100
    return brillo, contraste, pct_oscuros


@st.cache_data
def calcular_umbral(df):
    """Busca el % de píxeles oscuros que mejor separa las fotos con y sin grieta.
    Se prueba con el 80 % de las fotos y se evalúa con el 20 % restante."""
    entrenamiento = df.sample(frac=0.8, random_state=1)
    prueba = df.drop(entrenamiento.index)
    es_grieta = entrenamiento["clase"] == "Con grieta"

    umbrales = np.round(np.arange(0.2, 10.01, 0.2), 1)
    aciertos = [((entrenamiento["pct_oscuros"] > u) == es_grieta).mean() * 100 for u in umbrales]
    mejor = umbrales[int(np.argmax(aciertos))]

    prediccion = prueba["pct_oscuros"] > mejor
    real = prueba["clase"] == "Con grieta"
    precision = (prediccion == real).mean() * 100
    curva = pd.DataFrame({"Umbral de % oscuros": umbrales, "Aciertos (%)": aciertos})
    return mejor, precision, curva, len(prueba)


df = cargar_datos()

# ----------------------------------------------------------------------
# Título general
# ----------------------------------------------------------------------
st.title("🏗️ :blue[Detección de grietas en concreto]")
st.write(
    "Mantenimiento estructural inteligente: análisis de 38.397 fotografías de superficies de concreto "
    "para identificar qué características de una imagen permiten detectar una grieta de forma automática."
)

# ----------------------------------------------------------------------
# Filtros (barra lateral)
# ----------------------------------------------------------------------
st.sidebar.header("🔎 Filtros")
clases = st.sidebar.multiselect("Estado del concreto", ["Con grieta", "Sin grieta"], default=["Con grieta", "Sin grieta"])
brillo_min, brillo_max = st.sidebar.slider("Brillo de la foto (0 = negro, 255 = blanco)", 0, 255, (0, 255))
filtrado = df[df["clase"].isin(clases) & df["brillo"].between(brillo_min, brillo_max)]
if filtrado.empty:
    st.warning("No hay fotos con esos filtros. Cambia la selección en la barra lateral.")
    st.stop()
st.sidebar.write(f"Fotos seleccionadas: **{len(filtrado):,}**".replace(",", "."))

# ----------------------------------------------------------------------
# Tarjetas
# ----------------------------------------------------------------------
umbral, precision, curva, n_prueba = calcular_umbral(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("📷 Fotos analizadas", f"{len(filtrado):,}".replace(",", "."))
c2.metric("⚠️ Con grieta", f"{(filtrado['clase'] == 'Con grieta').sum():,}".replace(",", "."))
c3.metric("✅ Sin grieta", f"{(filtrado['clase'] == 'Sin grieta').sum():,}".replace(",", "."))
c4.metric("🎯 Aciertos del clasificador", f"{precision:.1f} %")

# ----------------------------------------------------------------------
# Pestañas internas
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📘 Contexto", "📋 Datos", "📈 Gráficas", "🤖 Clasificador"])

with tab1:
    st.header("⚡ La problemática")
    st.write(
        "La inspección de puentes, edificios y vías se hace normalmente a simple vista. En estructuras altas "
        "o de difícil acceso este trabajo es lento, costoso y peligroso para los inspectores. Una grieta que "
        "no se detecta a tiempo puede crecer y comprometer la seguridad de la estructura."
    )
    st.header("⚡ La solución propuesta")
    st.write(
        "Usar fotografías (por ejemplo, tomadas con drones) y un programa que revise cada imagen y avise "
        "cuáles muestran grietas. Así el ingeniero solo inspecciona en persona las zonas señaladas."
    )
    st.subheader("Los datos")
    st.write(
        "Se usó el banco de imágenes *Concrete Crack Images for Classification* de Kaggle: 40.000 fotos de "
        "227 × 227 píxeles, la mitad con grieta y la mitad sin grieta. Cada foto se convirtió en una fila de "
        "una tabla con medidas como el brillo, el contraste y el porcentaje de píxeles oscuros."
    )
    st.subheader("La limpieza")
    st.write(
        "Al limpiar la tabla con Pandas se encontraron **1.598 fotos repetidas** y **5 fotos casi blancas**, "
        "que se eliminaron. No había datos vacíos. Quedaron 38.397 fotos para el análisis."
    )

with tab2:
    st.header("⚡ Tabla de datos limpios")
    st.write("Cada fila es una foto. Las medidas se calcularon en escala de grises.")
    st.dataframe(filtrado.head(200), use_container_width=True)
    st.subheader("Promedio de cada medida según el estado del concreto")
    resumen = filtrado.groupby("clase")[["brillo", "contraste", "pct_oscuros", "pct_bordes", "tamano_kb"]].mean().round(2)
    st.dataframe(resumen, use_container_width=True)

with tab3:
    st.header("⚡ ¿Qué diferencia a una foto con grieta?")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Proporción de fotos por estado")
        conteo = filtrado["clase"].value_counts().reset_index()
        conteo.columns = ["Estado", "Fotos"]
        torta = alt.Chart(conteo).mark_arc(innerRadius=50).encode(
            theta="Fotos:Q",
            color=alt.Color("Estado:N", scale=alt.Scale(domain=["Con grieta", "Sin grieta"], range=["#E4572E", "#2E86AB"])),
            tooltip=["Estado", "Fotos"],
        )
        st.altair_chart(torta, use_container_width=True)
        st.write("Después de la limpieza quedan un poco más fotos con grieta que sin grieta (51 % y 49 %).")

    with col_b:
        st.subheader("Contraste y % de píxeles oscuros (promedio)")
        promedios = filtrado.groupby("clase")[["contraste", "pct_oscuros"]].mean()
        st.bar_chart(promedios.T, color=["#E4572E", "#2E86AB"][: len(promedios)])
        st.write(
            "Las fotos con grieta tienen en promedio un contraste de 30,8 contra 8,7 del concreto sano, "
            "y un 9,6 % de píxeles oscuros contra solo 0,2 %."
        )

    st.subheader("Distribución del % de píxeles oscuros")
    bins = np.arange(0, 26, 1)
    histograma = pd.DataFrame(index=bins[:-1])
    for clase in clases:
        valores = filtrado.loc[filtrado["clase"] == clase, "pct_oscuros"]
        histograma[clase] = np.histogram(valores, bins=bins)[0]
    histograma.index.name = "% de píxeles oscuros"
    st.bar_chart(histograma)
    st.write(
        "Casi todas las fotos de concreto sano tienen menos de 1 % de píxeles oscuros, mientras que las "
        "fotos con grieta se reparten entre 2 % y 20 %. Las dos clases casi no se cruzan, por eso esta "
        "medida sirve para detectar grietas."
    )

    st.subheader("Contraste vs. % de píxeles oscuros")
    muestra = filtrado.sample(min(3000, len(filtrado)), random_state=1)
    st.scatter_chart(muestra, x="contraste", y="pct_oscuros", color="clase")
    st.write("Cada punto es una foto (muestra de 3.000). Las fotos con grieta forman un grupo aparte, arriba a la derecha.")

with tab4:
    st.header("⚡ Clasificador sencillo")
    st.write(
        f"Regla aprendida con los datos: si más del **{umbral:.1f} %** de los píxeles de una foto son oscuros, "
        f"la foto se clasifica como **con grieta**. Probada con {n_prueba:,} fotos que no se usaron para escoger la "
        f"regla, acertó en el **{precision:.1f} %** de los casos."
    )
    st.subheader("¿Cómo se escogió el umbral?")
    st.line_chart(curva, x="Umbral de % oscuros", y="Aciertos (%)")
    st.write("Se probaron umbrales de 0,2 % a 10 % y se escogió el que más fotos clasifica bien.")

    st.subheader("Prueba con una foto")
    archivo = st.file_uploader("Sube una foto de concreto (jpg o png)", type=["jpg", "jpeg", "png"])
    if archivo is not None:
        img = Image.open(io.BytesIO(archivo.read()))
        brillo, contraste, oscuros = medir_foto(img)
        col_img, col_res = st.columns(2)
        col_img.image(img, caption="Foto subida", use_container_width=True)
        with col_res:
            st.metric("% de píxeles oscuros", f"{oscuros:.2f} %")
            if oscuros > umbral:
                st.error("⚠️ La foto muestra posibles grietas. Se recomienda inspección.")
            else:
                st.success("✅ No se detectan grietas en la foto.")
    st.caption(
        "Este clasificador es una primera aproximación. Una red neuronal convolucional (CNN) entrenada con "
        "las fotos podría mejorar la detección en superficies con manchas o sombras."
    )

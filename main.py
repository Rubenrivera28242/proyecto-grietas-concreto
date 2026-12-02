import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

# Ejecutar en la terminal (con el entorno .venv activado):
#   streamlit run main.py

st.set_page_config(page_title="Grietas en concreto", page_icon="🏗️", layout="wide")

CARPETA = os.path.dirname(os.path.abspath(__file__))
CARPETA_EJEMPLOS = os.path.join(CARPETA, "ejemplos")
RUTA_GITHUB = "https://raw.githubusercontent.com/Rubenrivera28242/proyecto-grietas-concreto/main/grietas_limpio.csv"

COLORES = alt.Scale(domain=["Con grieta", "Sin grieta"], range=["#E4572E", "#2E86AB"])
TAM = 227  # tamaño (en píxeles) de las fotos del dataset

# Niveles de gravedad según el % de píxeles oscuros de una foto con grieta.
# Los límites (7 % y 11 %) dividen las fotos con grieta en tres grupos de igual tamaño.
LIM_LEVE, LIM_SEVERA = 7.0, 11.0
COLOR_NIVEL = {"Leve": "#F6C85F", "Moderada": "#F28E2B", "Severa": "#D62728"}


# ----------------------------------------------------------------------
# Funciones
# ----------------------------------------------------------------------
@st.cache_data
def cargar_datos():
    """Primero desde GitHub y, si no hay internet, desde la carpeta del proyecto."""
    try:
        return pd.read_csv(RUTA_GITHUB)
    except Exception:
        return pd.read_csv(os.path.join(CARPETA, "grietas_limpio.csv"))


def medir_foto(img):
    """Mismas medidas que se usaron para crear la tabla (1_crear_tabla.py)."""
    gris = np.asarray(img.convert("L"), dtype=float)
    brillo = gris.mean()
    contraste = gris.std()
    pct_oscuros = (gris < brillo * 0.75).mean() * 100
    return brillo, contraste, pct_oscuros


def nivel_gravedad(pct_oscuros):
    if pct_oscuros < LIM_LEVE:
        return "Leve"
    if pct_oscuros < LIM_SEVERA:
        return "Moderada"
    return "Severa"


@st.cache_data
def entrenar_clasificador(df):
    """Busca el % de píxeles oscuros que mejor separa las fotos con y sin grieta.
    Se escoge con el 80 % de las fotos (entrenamiento) y se evalúa con el 20 % restante (prueba)."""
    entrenamiento = df.sample(frac=0.8, random_state=1)
    prueba = df.drop(entrenamiento.index)
    es_grieta = entrenamiento["clase"] == "Con grieta"

    umbrales = np.round(np.arange(0.2, 10.01, 0.2), 1)
    aciertos = [((entrenamiento["pct_oscuros"] > u) == es_grieta).mean() * 100 for u in umbrales]
    mejor = float(umbrales[int(np.argmax(aciertos))])

    # Para cada umbral: cuántas grietas se escapan y cuántas falsas alarmas hay en la prueba
    real = prueba["clase"] == "Con grieta"
    filas = []
    for u in umbrales:
        pred = prueba["pct_oscuros"] > u
        filas.append({"Umbral": u, "Tipo": "Grietas que se escapan", "Fotos": int((real & ~pred).sum())})
        filas.append({"Umbral": u, "Tipo": "Falsas alarmas", "Fotos": int((~real & pred).sum())})
    errores = pd.DataFrame(filas)
    curva = pd.DataFrame({"Umbral": umbrales, "Aciertos (%)": aciertos})
    return mejor, curva, errores, prueba


def matriz_confusion(prueba, umbral):
    real = prueba["clase"] == "Con grieta"
    pred = prueba["pct_oscuros"] > umbral
    return {
        "grieta_detectada": int((real & pred).sum()),
        "grieta_escapada": int((real & ~pred).sum()),
        "falsa_alarma": int((~real & pred).sum()),
        "sano_correcto": int((~real & ~pred).sum()),
        "aciertos": float((real == pred).mean() * 100),
    }


def inspeccionar(img, columnas, umbral):
    """Divide la foto en cuadros de 227 × 227 px, revisa cada cuadro y marca los que tienen grieta."""
    ancho, alto = img.size
    filas = max(1, round(alto * columnas / ancho))
    img = img.convert("RGB").resize((columnas * TAM, filas * TAM))

    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dibujo = ImageDraw.Draw(capa)
    resultados = []
    for f in range(filas):
        for c in range(columnas):
            caja = (c * TAM, f * TAM, (c + 1) * TAM, (f + 1) * TAM)
            _, _, oscuros = medir_foto(img.crop(caja))
            grieta = oscuros > umbral
            nivel = nivel_gravedad(oscuros) if grieta else "Sin grieta"
            if grieta:
                color = COLOR_NIVEL[nivel]
                rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
                dibujo.rectangle(caja, fill=rgb + (70,), outline=rgb + (255,), width=6)
            resultados.append({"Fila": f + 1, "Columna": c + 1, "% oscuros": round(oscuros, 2), "Resultado": nivel})
    marcada = Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")
    return marcada, pd.DataFrame(resultados)


def mostrar_ejemplo(columna, archivo, texto):
    ruta = os.path.join(CARPETA_EJEMPLOS, archivo)
    if os.path.exists(ruta):
        columna.image(ruta, caption=texto, width="stretch")


df = cargar_datos()
df["nivel"] = np.where(df["clase"] == "Con grieta", df["pct_oscuros"].apply(nivel_gravedad), "Sin grieta")
umbral, curva, errores, prueba = entrenar_clasificador(df)
base = matriz_confusion(prueba, umbral)

# ----------------------------------------------------------------------
# Título y filtros
# ----------------------------------------------------------------------
st.title("🏗️ :blue[Detección de grietas en concreto]")
st.write(
    "Mantenimiento estructural inteligente: análisis de **38.397 fotografías** de superficies de concreto "
    "para detectar grietas de forma automática, medir su gravedad y señalar qué zonas de una estructura "
    "deben inspeccionarse primero."
)

st.sidebar.header("🔎 Filtros")
clases = st.sidebar.multiselect("Estado del concreto", ["Con grieta", "Sin grieta"], default=["Con grieta", "Sin grieta"])
brillo_min, brillo_max = st.sidebar.slider("Brillo de la foto (0 = negro, 255 = blanco)", 0, 255, (0, 255))
filtrado = df[df["clase"].isin(clases) & df["brillo"].between(brillo_min, brillo_max)]
if filtrado.empty:
    st.warning("No hay fotos con esos filtros. Cambia la selección en la barra lateral.")
    st.stop()
st.sidebar.write(f"Fotos seleccionadas: **{len(filtrado):,}**".replace(",", "."))
st.sidebar.caption("Los filtros cambian las pestañas Datos y medidas y ¿Qué distingue una grieta?")

c1, c2, c3, c4 = st.columns(4)
c1.metric("📷 Fotos analizadas", f"{len(filtrado):,}".replace(",", "."))
c2.metric("⚠️ Con grieta", f"{(filtrado['clase'] == 'Con grieta').sum():,}".replace(",", "."))
c3.metric("✅ Sin grieta", f"{(filtrado['clase'] == 'Sin grieta').sum():,}".replace(",", "."))
c4.metric("🎯 Aciertos del clasificador", f"{base['aciertos']:.1f} %")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📘 Contexto", "📋 Datos y medidas", "📈 ¿Qué distingue una grieta?", "🤖 Clasificador y errores", "🧱 Inspección de un muro"]
)

# ----------------------------------------------------------------------
# 1. Contexto
# ----------------------------------------------------------------------
with tab1:
    st.header("⚡ La problemática")
    st.write(
        "La inspección de puentes, edificios y vías se hace normalmente a simple vista. En estructuras altas "
        "o de difícil acceso este trabajo es lento, costoso y peligroso para los inspectores. Una grieta que "
        "no se detecta a tiempo puede crecer y comprometer la seguridad de la estructura."
    )
    st.header("⚡ La solución propuesta")
    st.write(
        "Usar fotografías (por ejemplo, tomadas con drones o con el celular) y un programa que revise cada "
        "imagen, avise cuáles muestran grietas y qué tan graves se ven. Así el ingeniero solo inspecciona "
        "en persona las zonas señaladas, empezando por las más graves."
    )
    st.subheader("Los datos")
    st.write(
        "Banco de imágenes *Concrete Crack Images for Classification* (Kaggle): 40.000 fotos de 227 × 227 "
        "píxeles, la mitad con grieta y la mitad sin grieta. Cada foto se convirtió en una fila de una tabla "
        "con medidas como el brillo, el contraste y el porcentaje de píxeles oscuros."
    )
    st.subheader("La limpieza")
    st.write(
        "Al limpiar la tabla con Pandas se encontraron **1.598 fotos repetidas** y **5 fotos casi blancas**, "
        "que se eliminaron. No había datos vacíos. Quedaron **38.397 fotos** para el análisis."
    )
    st.subheader("Así se ven las fotos")
    e1, e2, e3, e4, e5 = st.columns(5)
    mostrar_ejemplo(e1, "sin_grieta_1.jpg", "Sin grieta")
    mostrar_ejemplo(e2, "sin_grieta_2.jpg", "Sin grieta")
    mostrar_ejemplo(e3, "grieta_leve.jpg", "Con grieta · leve")
    mostrar_ejemplo(e4, "grieta_moderada.jpg", "Con grieta · moderada")
    mostrar_ejemplo(e5, "grieta_severa.jpg", "Con grieta · severa")

# ----------------------------------------------------------------------
# 2. Datos y medidas
# ----------------------------------------------------------------------
with tab2:
    st.header("⚡ Las medidas de cada foto")
    st.write("Cada foto se pasó a escala de grises (0 = negro, 255 = blanco) y se le calcularon cuatro medidas:")
    st.markdown(
        "- **Brillo:** promedio de gris de la foto; qué tan clara es.\n"
        "- **Contraste:** qué tanto cambian los tonos dentro de la foto. Una grieta oscura sobre concreto claro lo aumenta.\n"
        "- **% de píxeles oscuros:** porcentaje de la foto mucho más oscuro que el promedio (menos del 75 % del brillo). "
        "Es, aproximadamente, la parte de la foto que ocupa la grieta.\n"
        "- **% de bordes:** porcentaje de píxeles donde el tono cambia de golpe; son los contornos de la grieta."
    )

    st.subheader("Comparar una medida entre fotos con y sin grieta")
    medidas = {"% de píxeles oscuros": "pct_oscuros", "Contraste": "contraste", "% de bordes": "pct_bordes", "Brillo": "brillo"}
    elegida = st.selectbox("Medida", list(medidas.keys()))
    caja = alt.Chart(filtrado).mark_boxplot(size=60, extent=1.5).encode(
        x=alt.X("clase:N", title="Estado del concreto", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{medidas[elegida]}:Q", title=elegida),
        color=alt.Color("clase:N", scale=COLORES, legend=None),
    ).properties(height=380)
    st.altair_chart(caja, width="stretch")
    st.caption(
        "Cómo leer el diagrama de caja: la línea del centro es la mediana (la foto del medio); la caja contiene "
        "la mitad de las fotos; los bigotes llegan hasta los valores normales y los puntos sueltos son fotos "
        "fuera de lo común. Si las cajas no se cruzan, esa medida separa bien las dos clases."
    )

    st.subheader("Mediana de cada medida según el estado del concreto")
    resumen = filtrado.groupby("clase")[["brillo", "contraste", "pct_oscuros", "pct_bordes", "tamano_kb"]].median().round(2)
    resumen.columns = ["Brillo", "Contraste", "% oscuros", "% bordes", "Tamaño (KB)"]
    st.dataframe(resumen, width="stretch")

    with st.expander("📋 Ver la tabla de datos limpios (primeras 200 fotos)"):
        st.dataframe(filtrado.drop(columns=["nivel"]).head(200), width="stretch", hide_index=True)

# ----------------------------------------------------------------------
# 3. ¿Qué distingue una grieta?
# ----------------------------------------------------------------------
with tab3:
    st.header("⚡ ¿Qué diferencia a una foto con grieta?")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Proporción de fotos por estado")
        conteo = filtrado["clase"].value_counts().reset_index()
        conteo.columns = ["Estado", "Fotos"]
        torta = alt.Chart(conteo).mark_arc(innerRadius=60).encode(
            theta="Fotos:Q", color=alt.Color("Estado:N", scale=COLORES), tooltip=["Estado", "Fotos"]
        ).properties(height=320)
        st.altair_chart(torta, width="stretch")
        st.write("Hay casi la misma cantidad de fotos de cada clase (51 % con grieta y 49 % sin grieta), "
                 "así que el análisis no está inclinado hacia ninguna.")
    with col_b:
        st.subheader("Gravedad de las grietas")
        grietas = filtrado[filtrado["clase"] == "Con grieta"]
        if grietas.empty:
            st.info("Selecciona «Con grieta» en los filtros para ver esta gráfica.")
        else:
            niveles = grietas["nivel"].value_counts().reindex(["Leve", "Moderada", "Severa"]).fillna(0).reset_index()
            niveles.columns = ["Nivel", "Fotos"]
            barras = alt.Chart(niveles).mark_bar().encode(
                x=alt.X("Nivel:N", sort=["Leve", "Moderada", "Severa"]),
                y="Fotos:Q",
                color=alt.Color("Nivel:N", scale=alt.Scale(domain=list(COLOR_NIVEL), range=list(COLOR_NIVEL.values())), legend=None),
                tooltip=["Nivel", "Fotos"],
            ).properties(height=320)
            st.altair_chart(barras, width="stretch")
            st.write(f"Leve: menos de {LIM_LEVE:.0f} % de la foto ocupada por la grieta · Moderada: entre "
                     f"{LIM_LEVE:.0f} % y {LIM_SEVERA:.0f} % · Severa: más de {LIM_SEVERA:.0f} %. "
                     "Mide cuánto se ve la grieta en la foto, no su ancho en milímetros.")

    st.subheader("Distribución del % de píxeles oscuros")
    regla = alt.Chart(pd.DataFrame({"u": [umbral]})).mark_rule(color="black", strokeDash=[6, 4], size=2).encode(x="u:Q")
    datos_hist = filtrado[filtrado["pct_oscuros"] <= 25]
    paneles = st.columns(len(clases))
    for panel, clase in zip(paneles, clases):
        hist = alt.Chart(datos_hist[datos_hist["clase"] == clase]).mark_bar().encode(
            x=alt.X("pct_oscuros:Q", bin=alt.Bin(step=1), title="% de píxeles oscuros", scale=alt.Scale(domain=[0, 25])),
            y=alt.Y("count():Q", title="Número de fotos"),
            color=alt.Color("clase:N", scale=COLORES, legend=None),
        ).properties(height=300, title=clase)
        panel.altair_chart(hist + regla, width="stretch")
    st.write(
        "Cada barra cuenta cuántas fotos tienen ese % de píxeles oscuros (las dos gráficas tienen escalas distintas). "
        "Casi todas las fotos de concreto sano tienen menos de 1 % de píxeles oscuros; las fotos con grieta se "
        f"reparten entre 2 % y 20 %. La línea punteada es el umbral del clasificador ({umbral:.1f} %): "
        "lo que queda a la derecha se clasifica como grieta."
    )

    st.subheader("Contraste vs. % de píxeles oscuros")
    muestra = filtrado.sample(min(3000, len(filtrado)), random_state=1)
    dispersion = alt.Chart(muestra).mark_circle(size=18, opacity=0.5).encode(
        x=alt.X("contraste:Q", title="Contraste"),
        y=alt.Y("pct_oscuros:Q", title="% de píxeles oscuros"),
        color=alt.Color("clase:N", scale=COLORES, title="Estado"),
        tooltip=["archivo", "clase", "contraste", "pct_oscuros"],
    ).properties(height=380)
    st.altair_chart(dispersion, width="stretch")
    st.write("Cada punto es una foto (muestra de 3.000). Las fotos sanas se amontonan abajo a la izquierda "
             "(poco contraste y casi sin píxeles oscuros); las fotos con grieta forman un grupo aparte, arriba a la derecha.")

# ----------------------------------------------------------------------
# 4. Clasificador y errores
# ----------------------------------------------------------------------
with tab4:
    st.header("⚡ Clasificador sencillo")
    st.write(
        f"Regla aprendida con los datos: si más del **{umbral:.1f} %** de los píxeles de una foto son oscuros, "
        f"la foto se clasifica como **con grieta**. El umbral se escogió con el 80 % de las fotos y se probó "
        f"con las otras {len(prueba):,} fotos, que el programa no había visto."
    )
    st.subheader("¿Cómo se escogió el umbral?")
    linea = alt.Chart(curva).mark_line(point=True).encode(
        x=alt.X("Umbral:Q", title="Umbral de % de píxeles oscuros"),
        y=alt.Y("Aciertos (%):Q", scale=alt.Scale(domain=[40, 100])),
    ).properties(height=300)
    st.altair_chart(linea + regla, width="stretch")
    st.write("Se probaron umbrales de 0,2 % a 10 % y se escogió el que más fotos clasifica bien (la línea punteada).")

    st.subheader("¿En qué se equivoca? (matriz de confusión)")
    u_usuario = st.slider("Prueba otro umbral (%)", 0.2, 10.0, umbral, 0.2)
    m = matriz_confusion(prueba, u_usuario)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("✅ Grietas detectadas", m["grieta_detectada"])
    k2.metric("🚨 Grietas que se escapan", m["grieta_escapada"])
    k3.metric("🔔 Falsas alarmas", m["falsa_alarma"])
    k4.metric("🎯 Aciertos", f"{m['aciertos']:.1f} %")
    tabla = pd.DataFrame(
        [["Con grieta", "Con grieta", m["grieta_detectada"]], ["Con grieta", "Sin grieta", m["grieta_escapada"]],
         ["Sin grieta", "Con grieta", m["falsa_alarma"]], ["Sin grieta", "Sin grieta", m["sano_correcto"]]],
        columns=["Real", "Predicho", "Fotos"],
    )
    calor = alt.Chart(tabla).mark_rect().encode(
        x=alt.X("Predicho:N", title="Lo que dijo el programa", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Real:N", title="Lo que era en realidad"),
        color=alt.Color("Fotos:Q", scale=alt.Scale(scheme="blues"), legend=None),
    )
    textos = alt.Chart(tabla).mark_text(fontSize=22, fontWeight="bold").encode(
        x="Predicho:N", y="Real:N", text="Fotos:Q",
        color=alt.condition(alt.datum.Fotos > 1000, alt.value("white"), alt.value("black")),
    )
    st.altair_chart((calor + textos).properties(height=260), width="stretch")
    st.write(
        "La diagonal son los aciertos. Abajo a la izquierda están las **grietas que se escapan** (el programa "
        "dijo «sin grieta» pero sí había) y arriba a la derecha las **falsas alarmas**. En seguridad estructural "
        "es peor que se escape una grieta que una falsa alarma, porque una falsa alarma solo cuesta una visita de "
        "inspección. Si bajas el umbral se escapan menos grietas, pero aumentan las falsas alarmas."
    )

    st.subheader("Grietas que se escapan vs. falsas alarmas según el umbral")
    lineas_err = alt.Chart(errores).mark_line(point=True).encode(
        x=alt.X("Umbral:Q", title="Umbral de % de píxeles oscuros"),
        y=alt.Y("Fotos:Q", title="Fotos mal clasificadas"),
        color=alt.Color("Tipo:N", scale=alt.Scale(domain=["Grietas que se escapan", "Falsas alarmas"], range=["#D62728", "#7F7F7F"])),
    ).properties(height=300)
    st.altair_chart(lineas_err + regla, width="stretch")

    st.subheader("Ejemplos de errores")
    x1, x2, _ = st.columns(3)
    mostrar_ejemplo(x1, "grieta_escapada.jpg", "Grieta que se escapó: es muy delgada y ocupa poco de la foto")
    mostrar_ejemplo(x2, "falsa_alarma.jpg", "Falsa alarma: unas manchas oscuras parecen una grieta")
    st.caption("Este clasificador es una primera aproximación. Una red neuronal (CNN) entrenada con las fotos "
               "podría mejorar la detección en superficies con manchas o sombras.")

# ----------------------------------------------------------------------
# 5. Inspección de un muro
# ----------------------------------------------------------------------
with tab5:
    st.header("⚡ Inspección de un muro completo")
    st.write(
        "Sube una foto de una pared, un andén o una losa. El programa la divide en cuadros, revisa cada cuadro "
        "con el clasificador y marca los que tienen grieta según su gravedad: "
        "🟨 leve · 🟧 moderada · 🟥 severa."
    )
    archivo = st.file_uploader("Foto de la superficie (jpg o png)", type=["jpg", "jpeg", "png"])
    ruta_demo = os.path.join(CARPETA_EJEMPLOS, "muro_demo.jpg")
    if archivo is not None:
        foto = Image.open(io.BytesIO(archivo.read()))
    elif os.path.exists(ruta_demo):
        st.info("Mientras no subas una foto se muestra un muro de ejemplo armado con fotos del dataset.")
        foto = Image.open(ruta_demo)
    else:
        foto = None

    if foto is not None:
        sugerido = int(min(12, max(2, round(foto.size[0] / TAM))))
        columnas = st.slider("Número de cuadros a lo ancho", 2, 12, sugerido)
        marcada, cuadros = inspeccionar(foto, columnas, umbral)

        con_grieta = cuadros[cuadros["Resultado"] != "Sin grieta"]
        pct_afectado = len(con_grieta) / len(cuadros) * 100
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Cuadros revisados", len(cuadros))
        s2.metric("Cuadros con grieta", len(con_grieta))
        s3.metric("Superficie afectada", f"{pct_afectado:.0f} %")
        s4.metric("Cuadros severos", int((cuadros["Resultado"] == "Severa").sum()))

        izq, der = st.columns([3, 2])
        izq.image(marcada, caption="Cuadros marcados por el programa", width="stretch")
        with der:
            st.subheader("Diagnóstico")
            if (cuadros["Resultado"] == "Severa").any():
                st.error("🟥 Hay zonas con grietas severas: se recomienda inspección prioritaria por un ingeniero.")
            elif len(con_grieta) > 0:
                st.warning("🟧 Hay grietas leves o moderadas: programar inspección y hacer seguimiento.")
            else:
                st.success("✅ No se detectan grietas en la superficie.")
            resumen_muro = cuadros["Resultado"].value_counts().reindex(["Sin grieta", "Leve", "Moderada", "Severa"]).fillna(0).astype(int)
            st.dataframe(resumen_muro.rename("Cuadros").to_frame(), width="stretch")
            st.caption("Cada cuadro se reduce a 227 × 227 píxeles, el mismo tamaño de las fotos con las que se "
                       "construyó el clasificador.")
        with st.expander("📋 Ver el resultado de cada cuadro"):
            st.dataframe(cuadros, width="stretch", hide_index=True)

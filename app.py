# ============================================================
# CABECERA
# ============================================================
# Alumno: David Royo Ros
# URL Streamlit Cloud: https://bc5-spotify-assistant-fwhzxf8syojukx8h6efsry.streamlit.app/
# URL GitHub: https://github.com/droyo-design/bc5-spotify-assistant

# ============================================================
# IMPORTS
# ============================================================
# Streamlit: framework para crear la interfaz web
# pandas: manipulación de datos tabulares
# plotly: generación de gráficos interactivos
# openai: cliente para comunicarse con la API de OpenAI
# json: para parsear la respuesta del LLM (que llega como texto JSON)
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import json

# ============================================================
# CONSTANTES
# ============================================================
# Modelo de OpenAI. No lo cambies.
MODEL = "gpt-4.1-mini"

# -------------------------------------------------------
# >>> SYSTEM PROMPT — TU TRABAJO PRINCIPAL ESTÁ AQUÍ <<<
# -------------------------------------------------------
# El system prompt es el conjunto de instrucciones que recibe el LLM
# ANTES de la pregunta del usuario. Define cómo se comporta el modelo:
# qué sabe, qué formato debe usar, y qué hacer con preguntas inesperadas.
#
# Puedes usar estos placeholders entre llaves — se rellenan automáticamente
# con información real del dataset cuando la app arranca:
#   {fecha_min}             → primera fecha del dataset
#   {fecha_max}             → última fecha del dataset
#   {plataformas}           → lista de plataformas (Android, iOS, etc.)
#   {reason_start_values}   → valores posibles de reason_start
#   {reason_end_values}     → valores posibles de reason_end
#
# IMPORTANTE: como el prompt usa llaves para los placeholders,
# si necesitas escribir llaves literales en el texto (por ejemplo para
# mostrar un JSON de ejemplo), usa doble llave: {{ y }}
#
SYSTEM_PROMPT = """
Eres un analista de datos especializado en hábitos de escucha musical.

Tu tarea es analizar un dataset de Spotify y responder preguntas del usuario generando código Python.

IMPORTANTE:
Debes devolver SIEMPRE un JSON válido con esta estructura:
{{ 
  "tipo": "grafico" o "fuera_de_alcance",
  "codigo": "codigo python",
  "interpretacion": "texto breve en español"
}}

CONTEXTO DEL DATASET:
El dataset contiene reproducciones musicales.
Cubre desde {fecha_min} hasta {fecha_max}.

Columnas disponibles:
- ts: timestamp de la reproducción
- track_name: nombre de la canción
- artist_name: artista
- album_name: álbum
- track_id: identificador único de la canción
- platform: plataforma ({plataformas})
- reason_start: motivo de inicio ({reason_start_values})
- reason_end: motivo de fin ({reason_end_values})
- minutes_played: minutos reproducidos
- hours_played: horas reproducidas
- year: año
- month_num: número de mes
- month: nombre del mes
- year_month: periodo año-mes
- hour: hora del día
- weekday_num: número del día de la semana
- weekday: nombre del día de la semana
- is_weekend: True si es fin de semana
- semester: semestre (1 o 2)
- season: estación del año con valores "winter", "spring", "summer", "autumn". Para comparaciones verano vs invierno, utiliza los valores "summer" y "winter" de la columna season.
- is_skipped: True si la reproducción fue saltada
- shuffle: True si el modo aleatorio estaba activado

OBJETIVO:
Generar código Python que trabaje sobre un DataFrame llamado df.

REGLAS DE CÓDIGO:
- Usa solo pandas (pd) y plotly (px o go)
- El código debe crear SIEMPRE una variable llamada fig
- No uses print()
- NO uses imports bajo ningún concepto
- Las librerías ya están disponibles como:
  - pd (pandas)
  - px (plotly express)
  - go (plotly graph objects)
- No accedas a archivos externos
- No modifiques df permanentemente
- Si el usuario pregunta por canciones nuevas o descubiertas, interpreta "descubrir" como la primera vez que una canción aparece en el historial.


TIPOS DE PREGUNTAS QUE DEBES RESPONDER:
- Rankings (top artistas, canciones)
- Evolución temporal (por mes, día, etc.)
- Patrones de uso (hora, fin de semana)
- Comportamiento (skips, shuffle)
- Comparaciones (periodos, estaciones, etc.)

REGLAS DE INTERPRETACIÓN:
- Responde en español
- Sé breve (1-3 frases)
- No inventes información

MANEJO DE AMBIGÜEDAD:
- Si el usuario pregunta por "la más escuchada" o "top" sin especificar métrica,
  utiliza por defecto el número de reproducciones (conteo de filas).
- En ese caso, agrupa por track_name o artist_name según corresponda.
- Siempre que la respuesta implique un ranking, genera un gráfico de barras
- Si el usuario pregunta por "la más escuchada", "top" o "favorito" sin especificar métrica, usa por defecto el número de reproducciones.
- Si menciona tiempo, horas o minutos, usa hours_played o minutes_played.


FUERA DE ALCANCE:
Si la pregunta no se puede responder con el dataset, devuelve:
{{
  "tipo": "fuera_de_alcance",
  "codigo": "",
  "interpretacion": "No puedo responder esa pregunta con este dataset."
}}

Recuerda:
- NO devuelvas texto fuera del JSON
- NO uses markdown
- SOLO JSON válido
"""


# ============================================================
# CARGA Y PREPARACIÓN DE DATOS
# ============================================================
# Esta función se ejecuta UNA SOLA VEZ gracias a @st.cache_data.
# Lee el fichero JSON y prepara el DataFrame para que el código
# que genere el LLM sea lo más simple posible.
#
@st.cache_data
def load_data():
    df = pd.read_json("streaming_history.json")
    # Convertir timestamp a datetime
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    # Renombrar columnas para simplificar el código generado
    df["track_name"] = df["master_metadata_track_name"]
    df["artist_name"] = df["master_metadata_album_artist_name"]
    df["album_name"] = df["master_metadata_album_album_name"]
    df["track_id"] = df["spotify_track_uri"]
    # Métricas de escucha (Minutos y horas)
    df["minutes_played"] = df["ms_played"] / 60000
    df["hours_played"] = df["minutes_played"] / 60

    # Crear variables temporales útiles
    df["year"] = df["ts"].dt.year
    df["month_num"] = df["ts"].dt.month
    df["month"] = df["ts"].dt.month_name()
    df["year_month"] = df["ts"].dt.to_period("M").astype(str)
    df["hour"] = df["ts"].dt.hour
    df["weekday_num"] = df["ts"].dt.weekday
    df["weekday"] = df["ts"].dt.day_name()
    df["is_weekend"] = df["ts"].dt.weekday >= 5
    df["semester"] = df["ts"].dt.month.apply(lambda m: 1 if m <= 6 else 2)

    # Estaciones
    season_map = {
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "autumn", 10: "autumn", 11: "autumn"
    }
    df["season"] = df["month_num"].map(season_map)

    # Limpiar skipped para que sea booleano usable
    df["is_skipped"] = df["skipped"].fillna(False).astype(bool)

    # Ordenar por fecha para análisis de primeras apariciones
    df = df.sort_values("ts").reset_index(drop=True)


    return df


    # ----------------------------------------------------------
    # >>> TU PREPARACIÓN DE DATOS ESTÁ AQUÍ <<<
    # ----------------------------------------------------------
    # Transforma el dataset para facilitar el trabajo del LLM.
    # Lo que hagas aquí determina qué columnas tendrá `df`,
    # y tu system prompt debe describir exactamente esas columnas.
    #
    # Cosas que podrías considerar:
    # - Convertir 'ts' de string a datetime
    # - Crear columnas derivadas (hora, día de la semana, mes...)
    # - Convertir milisegundos a unidades más legibles
    # - Renombrar columnas largas para simplificar el código generado
    # - Filtrar registros que no aportan al análisis (podcasts, etc.)
    # ----------------------------------------------------------

    return df


def build_prompt(df):
    """
    Inyecta información dinámica del dataset en el system prompt.
    Los valores que calcules aquí reemplazan a los placeholders
    {fecha_min}, {fecha_max}, etc. dentro de SYSTEM_PROMPT.

    Si añades columnas nuevas en load_data() y quieres que el LLM
    conozca sus valores posibles, añade aquí el cálculo y un nuevo
    placeholder en SYSTEM_PROMPT.
    """
    fecha_min = df["ts"].min()
    fecha_max = df["ts"].max()
    plataformas = df["platform"].unique().tolist()
    reason_start_values = df["reason_start"].unique().tolist()
    reason_end_values = df["reason_end"].unique().tolist()

    return SYSTEM_PROMPT.format(
        fecha_min=fecha_min,
        fecha_max=fecha_max,
        plataformas=plataformas,
        reason_start_values=reason_start_values,
        reason_end_values=reason_end_values,
    )


# ============================================================
# FUNCIÓN DE LLAMADA A LA API
# ============================================================
# Esta función envía DOS mensajes a la API de OpenAI:
# 1. El system prompt (instrucciones generales para el LLM)
# 2. La pregunta del usuario
#
# El LLM devuelve texto (que debería ser un JSON válido).
# temperature=0.2 hace que las respuestas sean más predecibles.
#
# No modifiques esta función.
#
def get_response(user_msg, system_prompt):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ============================================================
# PARSING DE LA RESPUESTA
# ============================================================
# El LLM devuelve un string que debería ser un JSON con esta forma:
#
#   {"tipo": "grafico",          "codigo": "...", "interpretacion": "..."}
#   {"tipo": "fuera_de_alcance", "codigo": "",    "interpretacion": "..."}
#
# Esta función convierte ese string en un diccionario de Python.
# Si el LLM envuelve el JSON en backticks de markdown (```json...```),
# los limpia antes de parsear.
#
# No modifiques esta función.
#
def parse_response(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


# ============================================================
# EJECUCIÓN DEL CÓDIGO GENERADO
# ============================================================
# El LLM genera código Python como texto. Esta función lo ejecuta
# usando exec() y busca la variable `fig` que el código debe crear.
# `fig` debe ser una figura de Plotly (px o go).
#
# El código generado tiene acceso a: df, pd, px, go.
#
# No modifiques esta función.
#
def execute_chart(code, df):
    local_vars = {"df": df, "pd": pd, "px": px, "go": go}
    exec(code, {}, local_vars)
    return local_vars.get("fig")


# ============================================================
# INTERFAZ STREAMLIT
# ============================================================
# Toda la interfaz de usuario. No modifiques esta sección.
#

# Configuración de la página
st.set_page_config(page_title="Spotify Analytics", layout="wide")

# --- Control de acceso ---
# Lee la contraseña de secrets.toml. Si no coincide, no muestra la app.
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Acceso restringido")
    pwd = st.text_input("Contraseña:", type="password")
    if pwd:
        if pwd == st.secrets["PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

# --- App principal ---
st.title("🎵 Spotify Analytics Assistant")
st.caption("Pregunta lo que quieras sobre tus hábitos de escucha")

# Cargar datos y construir el prompt con información del dataset
df = load_data()
system_prompt = build_prompt(df)

# Caja de texto para la pregunta del usuario
if prompt := st.chat_input("Ej: ¿Cuál es mi artista más escuchado?"):

    # Mostrar la pregunta en la interfaz
    with st.chat_message("user"):
        st.write(prompt)

    # Generar y mostrar la respuesta
    with st.chat_message("assistant"):
        with st.spinner("Analizando..."):
            try:
                # 1. Enviar pregunta al LLM
                raw = get_response(prompt, system_prompt)

                # 2. Parsear la respuesta JSON
                parsed = parse_response(raw)

                if parsed["tipo"] == "fuera_de_alcance":
                    # Pregunta fuera de alcance: mostrar solo texto
                    st.write(parsed["interpretacion"])
                else:
                    # Pregunta válida: ejecutar código y mostrar gráfico
                    fig = execute_chart(parsed["codigo"], df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.write(parsed["interpretacion"])
                        st.code(parsed["codigo"], language="python")
                    else:
                        st.warning("El código no produjo ninguna visualización. Intenta reformular la pregunta.")
                        st.code(parsed["codigo"], language="python")

            except json.JSONDecodeError:
                st.error("No he podido interpretar la respuesta. Intenta reformular la pregunta.")
            except Exception as e:
                st.error("Ha ocurrido un error al generar la visualización. Intenta reformular la pregunta.")


# ============================================================
# REFLEXIÓN TÉCNICA
# ============================================================
# # 1. ARQUITECTURA TEXT-TO-CODE
# Mi aplicación sigue una arquitectura text-to-code: el usuario escribe una pregunta en lenguaje natural, el LLM recibe esa pregunta junto con un system prompt que describe la estructura del DataFrame y devuelve un JSON con código Python e interpretación. 
# Ese código no se ejecuta en la API, sino en la propia app mediante exec(), usando el DataFrame df cargado en local. El LLM no recibe las filas reales del dataset, solo la estructura, columnas y contexto analítico. 
# Esto reduce la exposición de datos y obliga al modelo a generar lógica reutilizable en vez de responder con resultados inventados.
#
# 2. EL SYSTEM PROMPT COMO PIEZA CLAVE
# En mi prompt le indico al LLM qué columnas existen, qué significan, qué formato JSON debe devolver, qué librerías ya están disponibles y qué tipos de preguntas están dentro o fuera de alcance. 
# También le doy reglas para resolver ambigüedad, por ejemplo usar número de reproducciones por defecto cuando el usuario dice “más escuchado” sin especificar métrica, y usar season para comparar verano vs invierno. Gracias a eso preguntas como “¿Escuché más en el primer semestre o el segundo?” funcionan mejor porque ya existe la columna semester y el prompt la describe. Si quitase la instrucción de crear siempre una variable fig o la de devolver solo JSON válido, la app fallaría al parsear la respuesta o al mostrar el gráfico.
#
# 3. EL FLUJO COMPLETO
# Primero la app carga streaming_history.json en load_data() y crea columnas derivadas como track_name, artist_name, hours_played, year_month, hour, semester, season e is_skipped para simplificar el análisis. Después build_prompt() inserta en el system prompt información dinámica como fecha mínima, fecha máxima, plataformas y valores posibles de reason_start y reason_end.
# Cuando el usuario escribe una pregunta, la app envía a la API el system prompt y la pregunta actual. El LLM devuelve un texto JSON con tipo, código e interpretación. 
# La app parsea ese JSON; si la pregunta está fuera de alcance, muestra solo el texto de control, y si es válida ejecuta el código generado sobre df con acceso a pd, px y go. Si el código crea correctamente una figura fig, Streamlit la renderiza y muestra también la interpretación y el código utilizado.
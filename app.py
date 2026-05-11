"""
CICLOPE — Contraste Neural de Proyectos de Cooperación Internacional
Motor: paraphrase-multilingual-MiniLM-L12-v2 + rapidfuzz
"""

import streamlit as st
import pandas as pd
import numpy as np
import re, unicodedata, warnings, io, os
from pathlib import Path

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="CICLOPE · Contraste Neural",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f7f8fc; }
section[data-testid="stSidebar"] { background: #0f1f3d; }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] h1 { font-size:1.1rem !important;color:#fff !important;font-weight:700; }
section[data-testid="stSidebar"] h3 { font-size:0.78rem !important;color:#64748b !important;text-transform:uppercase;letter-spacing:0.1em;border-top:1px solid #1e3a5f;padding-top:1rem;margin-top:1rem; }
section[data-testid="stSidebar"] label { font-size:0.76rem !important;color:#94a3b8 !important;text-transform:uppercase;letter-spacing:0.04em; }
.metric-card { background:white;border-radius:12px;padding:1.25rem 1.5rem;box-shadow:0 1px 3px rgba(0,0,0,0.06);border-left:4px solid;height:100%; }
.metric-card.green  { border-color:#22c55e; }
.metric-card.purple { border-color:#a855f7; }
.metric-card.red    { border-color:#ef4444; }
.metric-card.yellow { border-color:#f59e0b; }
.metric-card.blue   { border-color:#3b82f6; }
.metric-value { font-size:2.5rem;font-weight:700;line-height:1;margin-bottom:0.25rem; }
.metric-label { font-size:0.78rem;color:#64748b;font-weight:500;text-transform:uppercase;letter-spacing:0.04em; }
.metric-card.green  .metric-value { color:#16a34a; }
.metric-card.purple .metric-value { color:#9333ea; }
.metric-card.red    .metric-value { color:#dc2626; }
.metric-card.yellow .metric-value { color:#d97706; }
.metric-card.blue   .metric-value { color:#2563eb; }
.app-header { background:linear-gradient(135deg,#0f1f3d 0%,#1e3a5f 50%,#0f1f3d 100%);border-radius:16px;padding:2rem 2.5rem;margin-bottom:1.5rem;position:relative;overflow:hidden; }
.app-header::before { content:'';position:absolute;top:-50%;right:-10%;width:40%;height:200%;background:radial-gradient(ellipse,rgba(99,179,237,0.08) 0%,transparent 70%); }
.app-header h1 { color:white;margin:0;font-size:1.8rem;font-weight:700;letter-spacing:-0.02em; }
.app-header p  { color:#94a3b8;margin:0.4rem 0 0;font-size:0.88rem; }
.badge { display:inline-block;background:rgba(99,179,237,0.15);border:1px solid rgba(99,179,237,0.3);color:#63b3ed;font-family:'DM Mono',monospace;font-size:0.7rem;padding:0.2rem 0.6rem;border-radius:999px;margin-right:0.4rem;margin-top:0.6rem; }
.info-box { background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:0.9rem 1.1rem;font-size:0.84rem;color:#1e40af;margin-bottom:0.75rem; }
.warning-box { background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:0.9rem 1.1rem;font-size:0.84rem;color:#92400e;margin-bottom:0.75rem; }
.stButton > button { background:#0f1f3d;color:white;border:none;border-radius:8px;font-weight:600;font-size:0.85rem;padding:0.6rem 1.4rem;transition:all 0.2s; }
.stButton > button:hover { background:#1e3a5f;transform:translateY(-1px); }
.stDownloadButton > button { background:#16a34a;color:white;border:none;border-radius:8px;font-weight:600;font-size:0.85rem;padding:0.6rem 1.4rem;width:100%; }
.stDownloadButton > button:hover { background:#15803d; }
.stTabs [data-baseweb="tab-list"] { background:white;border-radius:10px;padding:0.3rem;box-shadow:0 1px 3px rgba(0,0,0,0.06); }
.stTabs [data-baseweb="tab"] { border-radius:8px;font-weight:500;font-size:0.84rem; }
.stTabs [aria-selected="true"] { background:#0f1f3d !important;color:white !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PARÁMETROS (idénticos al notebook calibrado)
# ══════════════════════════════════════════════════════════════════════════════
UMBRAL_SC_ES   = 78
FUZ_MIN_ES     = 76
UMBRAL_SC_EN   = 72
UMBRAL_POSIBLE = 55
PESO_SEM_ES, PESO_FUZ_ES = 0.50, 0.50
PESO_SEM_EN, PESO_FUZ_EN = 0.80, 0.20
TOP_CANDIDATOS = 30

# ══════════════════════════════════════════════════════════════════════════════
# FUNCIONES DE PROCESAMIENTO (idénticas al notebook)
# ══════════════════════════════════════════════════════════════════════════════

def normalizar(texto: str) -> str:
    if not isinstance(texto, str) or not texto.strip(): return ''
    texto = unicodedata.normalize('NFD', texto)
    texto = ''.join(c for c in texto if unicodedata.category(c) != 'Mn')
    texto = texto.lower()
    texto = re.sub(r'[^a-z0-9\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    texto = re.sub(r'\bstart\s+up\b',             'startup',     texto)
    texto = re.sub(r'\bparque\s+tecnol[o0]gico\b', 'tecnoparque', texto)
    texto = re.sub(r'\btechnopark\b',              'tecnoparque', texto)
    texto = re.sub(r'\btechno\s+park\b',           'tecnoparque', texto)
    texto = re.sub(r'\btecno\s+parque\b',          'tecnoparque', texto)
    return texto

def limpiar_parentesis(texto: str) -> str:
    if not isinstance(texto, str): return texto
    texto = re.sub(r'\([^)]*\)', '', texto)
    texto = re.sub(r'\[[^\]]*\]', '', texto)
    texto = re.sub(r'\s+\d{4,}\s*$', '', texto)
    return re.sub(r'\s+', ' ', texto).strip()

def limpiar_nan(val) -> str:
    s = str(val).strip()
    return '' if s.lower() in ('nan', 'none', '') else s

ENGLISH_MARKERS = {
    'strengthening','governance','empowerment','establishing','fostering',
    'sustaining','nurturing','resilience','enhancement','building',
    'capacity','support','startup','technology','youth','academy',
    'circular','economy','transformation','innovation','partnership',
    'funding','grant','technical','assistance','rural','smallholder',
    'watershed','agribusiness','ecotourism','biodiversity','electrification',
    'commercialization','valorization','peacebuilding','livelihoods',
    'reforestation','conservation','vocational','scholarships','exchange',
    'cooperation','regional','artisanal','renewable','logistics',
    'competitiveness','productivity','employment','workforce','literacy'
}

def detectar_idioma(texto: str) -> str:
    from langdetect import detect, LangDetectException
    if not isinstance(texto, str) or len(texto.strip()) < 8: return 'es'
    try:
        lang = detect(texto)
        lang = lang if lang in ('es', 'en', 'fr', 'pt') else 'other'
    except LangDetectException:
        lang = 'es'
    if lang == 'es':
        hits = sum(1 for w in normalizar(texto).split() if w in ENGLISH_MARKERS)
        if hits >= 2: lang = 'en'
    return lang

STOP_GRAM = {
    'de','del','la','el','los','las','en','con','para','por','una','un',
    'y','e','o','al','se','su','sus','que','lo','dos','tres',
    'the','for','of','and','in','to','an','with','on','by','from',
    'at','its','this','that','which','as','or','but','no','si',
    'sobre','entre','hasta','desde','durante','hacia','sin','bajo'
}

def kw(t: str) -> set:
    return {p for p in t.split() if len(p) >= 3 and p not in STOP_GRAM}

def score_fuzzy(a: str, b: str) -> float:
    from rapidfuzz import fuzz
    if not a or not b: return 0.0
    wa, wb = a.split(), b.split()
    if not wa or not wb: return 0.0
    wc = min(len(wa), len(wb)) / max(len(wa), len(wb))
    s1 = fuzz.token_sort_ratio(a, b)
    s2 = fuzz.token_set_ratio(a, b)
    s3 = fuzz.WRatio(a, b)
    factor = 1.0 if wc >= 0.5 else 0.5 + wc
    base = s1 * 0.50 * factor + s2 * 0.15 + s3 * 0.35 * factor
    kw_a, kw_b = kw(a), kw(b)
    if len(kw_b) >= 2 and len(kw_a) >= 1:
        inter = len(kw_a & kw_b)
        cov = max(inter / len(kw_b), inter / max(len(kw_a), 1))
        if cov >= 0.85:
            base = min(100.0, max(base * 1.18, s2 * 0.80 + s3 * 0.20))
        elif cov < 0.50:
            base = base * 0.80
    return round(base, 2)

def clasificar(sc: float, fuz: float, idioma: str) -> str:
    if idioma == 'es':
        if sc >= UMBRAL_SC_ES and fuz >= FUZ_MIN_ES: return '✅ Registrado'
    else:
        if sc >= UMBRAL_SC_EN: return '✅ Registrado'
    if sc >= UMBRAL_POSIBLE: return '🔎 Posible (revisar)'
    return '❌ No encontrado'


# ── Detección universal de columnas ───────────────────────────────────────────
PATRONES_NOMBRE = [
    'nombre del proyecto','nombre proyecto','nombre de la intervencion',
    'nombre intervencion','nombre de intervencion','n proyecto','n proy',
    'nom proyecto','nom proy','nomb proyecto','titulo del proyecto',
    'titulo proyecto','denominacion proyecto','project name','name of project',
    'project title','programme name','program name','intervention name',
    'nombre','titulo','denominacion','intervencion','n int','tit proy',
    'projectname','nombreproyecto','proj name','title',
]
PATRONES_OBJETIVO = [
    'objetivo general','objetivo del proyecto','objetivo proyecto',
    'o proyecto','o proy','obj proyecto','obj proy','obj gral','obj general',
    'objetivo gral','descripcion del proyecto','descripcion proyecto',
    'desc proy','resumen del proyecto','general objective','project objective',
    'project description','project purpose','project summary',
    'objetivo','obj','proposito','purpose','resumen','summary',
    'abstract','descripcion','o int','description','objective',
]
PATRONES_APORTANTE = [
    'nombre aportante','aportante','donante','cooperante','financiador',
    'entidad aportante','origen del actor','nombre actor',
    'donor','funding agency','implementing agency','funder','organizacion','fuente','source',
]
PATRONES_INICIO = ['fecha de inicio','fecha inicio','inicio','start date','start','begin date']
PATRONES_FIN    = ['fecha de finalizacion','fecha fin','end date','closing date','cierre','end']
PATRONES_ESTADO = ['estado proyecto','estado del proyecto','estado','project status','status','phase']

PREFIJOS_NOMBRE   = {'n'}
PREFIJOS_OBJETIVO = {'o'}
EXCLUIDAS_NOMBRE  = {
    'actor','aportante','donante','cooperante','financiador','pais','country',
    'estado','status','fecha','date','codigo','code','presupuesto','budget',
    'monto','valor','region','departamento','municipio','sector','tipo',
    'id','numero','num','responsable','contacto','ejecutor','modalidad',
}

def _score_col(col_norm, patrones, prefijos, excluidas=None):
    from rapidfuzz import fuzz
    if not col_norm: return 0
    tokens = set(col_norm.split())
    if excluidas and tokens & excluidas: return 10
    toks = col_norm.split()
    if toks and toks[0] in prefijos and len(toks) >= 2: return 95
    if col_norm in patrones: return 100
    for p in sorted(patrones, key=len, reverse=True):
        if len(p) > 3:
            if p in col_norm: return 90 + len(p) * 0.1
            if col_norm in p and len(col_norm) >= 4: return 85
    best = 0
    for p in patrones:
        s = fuzz.WRatio(col_norm, p)
        if s > best: best = s
    return best

def detectar_columna(columnas_norm, patrones_target, prefijos_target,
                      patrones_rival, prefijos_rival,
                      excluidas_target=None, excluir=None):
    excluir = excluir or set()
    mejor_col, mejor_margen = None, -999
    for col_orig, col_norm in columnas_norm:
        if col_orig in excluir: continue
        st_s = _score_col(col_norm, patrones_target, prefijos_target, excluidas_target)
        sr_s = _score_col(col_norm, patrones_rival,  prefijos_rival,  None)
        margen = st_s - sr_s
        if st_s >= 60 and margen > mejor_margen:
            mejor_margen = margen
            mejor_col = col_orig
    return mejor_col

def detectar_hoja(file_obj):
    hojas = pd.ExcelFile(file_obj).sheet_names
    file_obj.seek(0)
    if 'Matriz_Reporte_AOD' in hojas: return 'Matriz_Reporte_AOD'
    mejor_hoja, mejor_n = hojas[0], 0
    for h in hojas:
        try:
            n = len(pd.read_excel(file_obj, sheet_name=h, nrows=500))
            file_obj.seek(0)
            if n > mejor_n: mejor_n, mejor_hoja = n, h
        except: file_obj.seek(0)
    return mejor_hoja

def detectar_header(df_raw):
    todos = PATRONES_NOMBRE[:10] + PATRONES_OBJETIVO[:8]
    for i, row in df_raw.iterrows():
        celdas = [normalizar(str(v)) for v in row if pd.notna(v) and str(v).strip()]
        for celda in celdas:
            if any(pat in celda or celda in pat for pat in todos if len(pat) >= 3): return i
        if i > 20: break
    return 0

def parsear_anexo(file_bytes: bytes, nombre_archivo: str):
    file_obj = io.BytesIO(file_bytes)
    hoja = detectar_hoja(file_obj); file_obj.seek(0)
    df_raw = pd.read_excel(file_obj, sheet_name=hoja, header=None, nrows=25); file_obj.seek(0)
    header_row = detectar_header(df_raw)
    df = pd.read_excel(file_obj, sheet_name=hoja, header=header_row, dtype=str); file_obj.seek(0)

    columnas_norm = [(col, normalizar(str(col))) for col in df.columns]
    asignadas = set()
    col_nombre    = detectar_columna(columnas_norm, PATRONES_NOMBRE,    PREFIJOS_NOMBRE,   PATRONES_OBJETIVO, PREFIJOS_OBJETIVO, EXCLUIDAS_NOMBRE, asignadas)
    if col_nombre:    asignadas.add(col_nombre)
    col_objetivo  = detectar_columna(columnas_norm, PATRONES_OBJETIVO,  PREFIJOS_OBJETIVO, PATRONES_NOMBRE,   PREFIJOS_NOMBRE,   None, asignadas)
    if col_objetivo:  asignadas.add(col_objetivo)
    col_aportante = detectar_columna(columnas_norm, PATRONES_APORTANTE, set(), [], set(), None, asignadas)
    if col_aportante: asignadas.add(col_aportante)
    col_inicio    = detectar_columna(columnas_norm, PATRONES_INICIO,    set(), [], set(), None, asignadas)
    if col_inicio:    asignadas.add(col_inicio)
    col_fin       = detectar_columna(columnas_norm, PATRONES_FIN,       set(), [], set(), None, asignadas)
    if col_fin:       asignadas.add(col_fin)
    col_estado    = detectar_columna(columnas_norm, PATRONES_ESTADO,    set(), [], set(), None, asignadas)

    rename_map = {}
    if col_nombre:    rename_map[col_nombre]    = 'NOMBRE_PROYECTO'
    if col_objetivo:  rename_map[col_objetivo]  = 'OBJETIVO_GENERAL'
    if col_aportante: rename_map[col_aportante] = 'NOMBRE_APORTANTE'
    if col_inicio:    rename_map[col_inicio]    = 'FECHA_INICIO'
    if col_fin:       rename_map[col_fin]       = 'FECHA_FIN'
    if col_estado:    rename_map[col_estado]    = 'ESTADO'
    df.rename(columns=rename_map, inplace=True)

    if 'NOMBRE_PROYECTO' not in df.columns:
        df.rename(columns={df.columns[0]: 'NOMBRE_PROYECTO'}, inplace=True)

    for c in ['NOMBRE_PROYECTO','OBJETIVO_GENERAL','NOMBRE_APORTANTE','FECHA_INICIO','FECHA_FIN','ESTADO']:
        if c not in df.columns: df[c] = ''
    for c in ['NOMBRE_PROYECTO','OBJETIVO_GENERAL','NOMBRE_APORTANTE']:
        df[c] = df[c].fillna('').apply(lambda x: '' if str(x).strip().lower() in ('nan','none') else str(x).strip())

    df = df[df['NOMBRE_PROYECTO'].str.strip() != '']
    for pat in PATRONES_NOMBRE[:6]:
        df = df[~df['NOMBRE_PROYECTO'].str.lower().str.contains(pat[:8], na=False)]

    df['ARCHIVO_ORIGEN'] = nombre_archivo
    df['IDIOMA'] = df['NOMBRE_PROYECTO'].apply(detectar_idioma)

    def extraer_es(titulo):
        partes = re.findall(r'\(([^)]{15,})\)', str(titulo))
        for p in partes:
            if detectar_idioma(p.strip()) == 'es': return p.strip()
        return ''
    df['NOMBRE_ES_ADICIONAL'] = df.apply(
        lambda r: extraer_es(r['NOMBRE_PROYECTO']) if r['IDIOMA'] != 'es' else '', axis=1)

    return df.reset_index(drop=True), {
        'hoja': hoja, 'header': header_row,
        'col_nombre': col_nombre, 'col_objetivo': col_objetivo, 'col_aportante': col_aportante
    }

def parsear_bbdd(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name='BBDD AOD CICLOPE', dtype=str)
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].fillna('').apply(lambda x: '' if str(x).strip().lower() in ('nan','none') else str(x).strip())
    return df


# ── Modelo neural (cacheado) ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def cargar_modelo():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

@st.cache_data(show_spinner=False)
def codificar_bbdd(_bbdd_hash: str, textos: list) -> np.ndarray:
    modelo = cargar_modelo()
    return modelo.encode(textos, batch_size=128, normalize_embeddings=True,
                          show_progress_bar=False, convert_to_numpy=True)


# ── Contraste ─────────────────────────────────────────────────────────────────
def contrastar(df_anexos: pd.DataFrame, bbdd_unica: pd.DataFrame,
                embeddings_bbdd: np.ndarray, progress_cb=None) -> pd.DataFrame:
    from rapidfuzz import fuzz, process as rp
    modelo = cargar_modelo()
    total = len(df_anexos)
    resultados = []

    for i, (_, row) in enumerate(df_anexos.iterrows()):
        idioma    = str(row.get('IDIOMA', 'es'))
        nombre    = str(row.get('NOMBRE_PROYECTO', '') or '')
        nombre_es = str(row.get('NOMBRE_ES_ADICIONAL', '') or '')
        nombre_norm = normalizar(nombre)

        VACIO = dict(ESTADO_MATCH='⚠️ Sin nombre',
                     SCORE_SEMANTICO=0.0, SCORE_FUZZY=0.0, SCORE_COMBINADO=0.0,
                     NOMBRE_MATCH='', OBJETIVO_MATCH='', CODIGO_MATCH='',
                     ORIGEN_ACTOR_MATCH='', NOMBRE_ACTOR_MATCH='')
        if not nombre_norm:
            resultados.append({**dict(
                ARCHIVO_ORIGEN=row.get('ARCHIVO_ORIGEN',''),
                NOMBRE_PROYECTO_ANEXO=nombre,
                OBJETIVO_ANEXO=str(row.get('OBJETIVO_GENERAL','') or '')[:300],
                NOMBRE_APORTANTE=row.get('NOMBRE_APORTANTE',''),
                FECHA_INICIO=row.get('FECHA_INICIO',''),
                FECHA_FIN=row.get('FECHA_FIN',''),
                ESTADO_PROYECTO=row.get('ESTADO',''),
                IDIOMA_DETECTADO=idioma), **VACIO})
            if progress_cb: progress_cb(i+1, total)
            continue

        peso_sem = PESO_SEM_ES if idioma=='es' else PESO_SEM_EN
        peso_fuz = PESO_FUZ_ES if idioma=='es' else PESO_FUZ_EN

        emb_q = modelo.encode(nombre, normalize_embeddings=True, convert_to_numpy=True)
        queries = [(emb_q, nombre_norm)]
        if nombre_es:
            emb_es = modelo.encode(nombre_es, normalize_embeddings=True, convert_to_numpy=True)
            queries.append((emb_es, normalizar(nombre_es)))

        candidatos_ids = set()
        for emb_q2, norm_q in queries:
            sims_q = np.dot(embeddings_bbdd, emb_q2) * 100
            for idx in np.argsort(sims_q)[::-1][:TOP_CANDIDATOS]:
                candidatos_ids.add(int(idx))
            for _, _, idx in rp.extract(norm_q, bbdd_unica['_nombre_norm'].tolist(),
                                         scorer=fuzz.token_set_ratio, limit=15):
                candidatos_ids.add(int(idx))

        mejor_sc = mejor_sem = mejor_fuz = -1.0
        mejor_idx = None

        for emb_q2, _ in queries:
            sims_loop = np.dot(embeddings_bbdd, emb_q2) * 100
            for idx in candidatos_ids:
                fila_b = bbdd_unica.iloc[idx]
                sem = float(sims_loop[idx])
                fuz = score_fuzzy(nombre_norm, fila_b['_nombre_norm'])
                kw_count = len(kw(fila_b['_nombre_norm']))
                sc = (fuz * 0.70 + sem * 0.30) if (fuz >= 95 and kw_count >= 3) else (sem * peso_sem + fuz * peso_fuz)
                if sc > mejor_sc:
                    mejor_sc, mejor_idx, mejor_sem, mejor_fuz = sc, idx, sem, fuz

        if mejor_idx is None:
            match_data = {**VACIO, 'ESTADO_MATCH': '❌ No encontrado'}
        else:
            fila = bbdd_unica.iloc[mejor_idx]
            obj_m = limpiar_nan(str(fila['OBJETIVO GENERAL']))
            match_data = dict(
                ESTADO_MATCH=clasificar(mejor_sc, mejor_fuz, idioma),
                SCORE_SEMANTICO=round(mejor_sem, 1), SCORE_FUZZY=round(mejor_fuz, 1),
                SCORE_COMBINADO=round(mejor_sc, 1),
                NOMBRE_MATCH=limpiar_nan(fila['NOMBRE INTERVENCION']),
                OBJETIVO_MATCH=obj_m[:250]+'...' if len(obj_m)>250 else obj_m,
                CODIGO_MATCH=limpiar_nan(fila.get('CODIGO INTERVENCION','')) if 'CODIGO INTERVENCION' in fila.index else '',
                ORIGEN_ACTOR_MATCH=limpiar_nan(fila.get('ORIGEN DEL ACTOR','')) if 'ORIGEN DEL ACTOR' in fila.index else '',
                NOMBRE_ACTOR_MATCH=limpiar_nan(fila.get('NOMBRE ACTOR','')) if 'NOMBRE ACTOR' in fila.index else '',
            )

        resultados.append({**dict(
            ARCHIVO_ORIGEN=row.get('ARCHIVO_ORIGEN',''),
            NOMBRE_PROYECTO_ANEXO=nombre,
            OBJETIVO_ANEXO=str(row.get('OBJETIVO_GENERAL','') or '')[:300],
            NOMBRE_APORTANTE=row.get('NOMBRE_APORTANTE',''),
            FECHA_INICIO=row.get('FECHA_INICIO',''),
            FECHA_FIN=row.get('FECHA_FIN',''),
            ESTADO_PROYECTO=row.get('ESTADO',''),
            IDIOMA_DETECTADO=idioma), **match_data})
        if progress_cb: progress_cb(i+1, total)

    return pd.DataFrame(resultados)


# ── Exportar Excel ────────────────────────────────────────────────────────────
def exportar_excel(df_resultado: pd.DataFrame) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils import get_column_letter

    cols_exp = ['ESTADO_MATCH','NOMBRE_PROYECTO_ANEXO','OBJETIVO_ANEXO',
                'NOMBRE_APORTANTE','FECHA_INICIO','FECHA_FIN','ESTADO_PROYECTO',
                'IDIOMA_DETECTADO','SCORE_COMBINADO','SCORE_SEMANTICO','SCORE_FUZZY',
                'CODIGO_MATCH','NOMBRE_MATCH','OBJETIVO_MATCH',
                'ORIGEN_ACTOR_MATCH','NOMBRE_ACTOR_MATCH','ARCHIVO_ORIGEN']
    cols_exp = [c for c in cols_exp if c in df_resultado.columns]

    fills  = {'✅ Registrado': PatternFill('solid',start_color='C6F6D5'),
               '🔎 Posible (revisar)': PatternFill('solid',start_color='E9D8FD'),
               '❌ No encontrado': PatternFill('solid',start_color='FED7D7'),
               '🔄 Otro actor': PatternFill('solid',start_color='FEFCBF'),
               '⚠️ Sin nombre': PatternFill('solid',start_color='E2E8F0')}
    hfont  = Font(color='FFFFFF', bold=True, size=10)
    hfills = {'Contraste Completo': PatternFill('solid',start_color='0F1F3D'),
               'Pendientes de Registro': PatternFill('solid',start_color='9B2335'),
               'Posibles - Revisar': PatternFill('solid',start_color='553C9A'),
               'Ya Registrados': PatternFill('solid',start_color='276749')}

    def write_sheet(ws, df_s, key):
        for j, col in enumerate(cols_exp, 1):
            c = ws.cell(row=1, column=j, value=col)
            c.fill = hfills[key]; c.font = hfont
            c.alignment = Alignment(horizontal='center', wrap_text=True)
        for i, (_, row) in enumerate(df_s[cols_exp].iterrows(), 2):
            fill = fills.get(str(row.get('ESTADO_MATCH','')))
            for j, val in enumerate(row, 1):
                cell = ws.cell(row=i, column=j, value=val)
                cell.alignment = Alignment(wrap_text=True, vertical='top')
                if fill: cell.fill = fill
        for j, col in enumerate(cols_exp, 1):
            ws.column_dimensions[get_column_letter(j)].width = min(len(col)+8, 55)

    wb = Workbook()
    ws = wb.active; ws.title = 'Contraste Completo'
    write_sheet(ws, df_resultado, 'Contraste Completo')
    ws2 = wb.create_sheet('Pendientes de Registro')
    write_sheet(ws2, df_resultado[df_resultado['ESTADO_MATCH']=='❌ No encontrado'], 'Pendientes de Registro')
    ws3 = wb.create_sheet('Posibles - Revisar')
    write_sheet(ws3, df_resultado[df_resultado['ESTADO_MATCH']=='🔎 Posible (revisar)'], 'Posibles - Revisar')
    ws4 = wb.create_sheet('Ya Registrados')
    write_sheet(ws4, df_resultado[df_resultado['ESTADO_MATCH']=='✅ Registrado'], 'Ya Registrados')

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# INTERFAZ
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-header">
  <h1>🌐 CICLOPE · Contraste Neural de Proyectos</h1>
  <p>Sistema de identificación inteligente de duplicados en bases de cooperación internacional</p>
  <span class="badge">paraphrase-multilingual-MiniLM-L12-v2</span>
  <span class="badge">50+ idiomas</span>
  <span class="badge">Neural + rapidfuzz</span>
</div>
""", unsafe_allow_html=True)

# ── Inicializar estado ────────────────────────────────────────────────────────
for key in ['df_resultado','df_bbdd','bbdd_unica','embeddings_bbdd']:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# ⚙️ CICLOPE")
    st.markdown("### Archivo a contrastar")

    archivo_subido = st.file_uploader(
        "Suba el Excel con proyectos",
        type=['xlsx', 'xls'],
        help="Cualquier formato de Excel. Columnas detectadas automáticamente."
    )

    # BBDD interna o manual
    bbdd_path = Path(__file__).parent / "BBDD_actual.xlsx"
    bbdd_bytes = None

    if bbdd_path.exists():
        with open(bbdd_path, 'rb') as f:
            bbdd_bytes = f.read()
        st.markdown("""
        <div style='background:#1e3a5f;border-radius:8px;padding:0.7rem 1rem;margin:0.5rem 0;font-size:0.78rem;color:#94a3b8'>
        🗄️ <b style='color:#63b3ed'>BBDD CICLOPE</b><br>Cargada internamente ✅
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:#3b1f1f;border-radius:8px;padding:0.7rem 1rem;margin:0.5rem 0;font-size:0.78rem;color:#fca5a5'>
        ⚠️ Coloque BBDD_actual.xlsx<br>en la carpeta de la app, o súbala aquí:
        </div>""", unsafe_allow_html=True)
        bbdd_manual = st.file_uploader("BBDD_actual.xlsx", type=['xlsx'], key='bbdd_manual',
                                        label_visibility="collapsed")
        if bbdd_manual:
            bbdd_bytes = bbdd_manual.read()

    # Filtros (solo si hay resultados)
    if st.session_state.df_resultado is not None:
        st.markdown("### Filtros")
        df_bbdd_s = st.session_state.df_bbdd

        tipo_filtro = st.radio("Actor", ["Sin filtro","Origen del Actor","Nombre del Actor"], index=0)
        origen_sel = nombre_actor_sel = None
        if tipo_filtro == "Origen del Actor":
            origenes = sorted(df_bbdd_s['ORIGEN DEL ACTOR'].dropna().unique().tolist())
            origen_sel = st.selectbox("Origen", ['-- Todos --'] + origenes)
        elif tipo_filtro == "Nombre del Actor":
            actores = sorted(df_bbdd_s['NOMBRE ACTOR'].dropna().unique().tolist())
            nombre_actor_sel = st.selectbox("Actor", ['-- Todos --'] + actores)

        estados_sel = st.multiselect("Estados",
            ['✅ Registrado','🔎 Posible (revisar)','❌ No encontrado','⚠️ Sin nombre'],
            default=['✅ Registrado','🔎 Posible (revisar)','❌ No encontrado'])

        umbral_es = st.slider("Umbral ES (%)", 40, 100, UMBRAL_SC_ES)

        st.session_state.filtros = dict(
            tipo_filtro=tipo_filtro, origen_sel=origen_sel,
            nombre_actor_sel=nombre_actor_sel,
            estados_sel=estados_sel, umbral_es=umbral_es)
    else:
        st.session_state.filtros = dict(
            tipo_filtro='Sin filtro', origen_sel=None, nombre_actor_sel=None,
            estados_sel=['✅ Registrado','🔎 Posible (revisar)','❌ No encontrado'],
            umbral_es=UMBRAL_SC_ES)

    st.markdown("### Motor")
    st.markdown("""
    <div style='font-size:0.74rem;color:#64748b;line-height:1.8'>
    <b style='color:#94a3b8'>ES:</b> SC≥78% AND FUZ≥76%<br>
    <b style='color:#94a3b8'>EN/otro:</b> SC≥72%<br>
    <b style='color:#94a3b8'>Posible:</b> SC≥55%<br>
    <b style='color:#94a3b8'>Pesos ES:</b> 50/50 · <b style='color:#94a3b8'>EN:</b> 80/20
    </div>""", unsafe_allow_html=True)

# ── Bienvenida ────────────────────────────────────────────────────────────────
if archivo_subido is None:
    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc, color in [
        (c1,"🧠","Red neuronal multilingüe","Comprende proyectos en español, inglés y 48 idiomas más directamente, sin traducción.","blue"),
        (c2,"🎯","Detección automática de columnas","Reconoce N_proyecto, project name, título, obj_gral y cientos de variantes de nombres de columna.","green"),
        (c3,"📊","3 estados precisos","✅ Registrado · 🔎 Posible · ❌ No encontrado. Calibrado para minimizar falsos positivos y negativos.","purple"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card {color}" style="height:auto;padding:1.5rem;">
              <div style="font-size:2rem;margin-bottom:0.75rem">{icon}</div>
              <div style="font-weight:700;font-size:0.93rem;color:#1e293b;margin-bottom:0.4rem">{title}</div>
              <div style="font-size:0.8rem;color:#64748b;line-height:1.6">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="info-box">📁 <strong>Para comenzar:</strong> suba el Excel con proyectos a contrastar en el panel izquierdo.</div>', unsafe_allow_html=True)
    st.stop()

if bbdd_bytes is None:
    st.error("⚠️ La BBDD CICLOPE no está disponible. Súbala desde el panel izquierdo.")
    st.stop()

# ── Parsear archivos ──────────────────────────────────────────────────────────
try:
    df_anexos, info_cols = parsear_anexo(archivo_subido.read(), archivo_subido.name)
except Exception as e:
    st.error(f"❌ Error al leer el archivo: {e}")
    st.stop()

try:
    df_bbdd = parsear_bbdd(bbdd_bytes)
    st.session_state.df_bbdd = df_bbdd
except Exception as e:
    st.error(f"❌ Error al leer la BBDD: {e}")
    st.stop()

# ── Info de detección ─────────────────────────────────────────────────────────
with st.expander("📋 Columnas detectadas en el archivo", expanded=False):
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Nombre del proyecto", info_cols['col_nombre'] or "⚠️ No detectada")
    cc2.metric("Objetivo general",    info_cols['col_objetivo'] or "⚠️ No detectada")
    cc3.metric("Aportante/Donante",   info_cols['col_aportante'] or "—")
    st.caption(f"Hoja: **{info_cols['hoja']}** · Encabezados en fila {info_cols['header']} · "
               f"{len(df_anexos)} proyectos · Idiomas: {df_anexos['IDIOMA'].value_counts().to_dict()}")

# ── Botón de contraste ────────────────────────────────────────────────────────
col_btn, col_info = st.columns([1, 3])
with col_btn:
    ejecutar = st.button("🚀 Ejecutar contraste", use_container_width=True)
with col_info:
    st.markdown(f"""
    <div class="info-box" style="margin:0">
    <strong>{len(df_anexos)}</strong> proyectos en el archivo subido ·
    <strong>{df_bbdd['NOMBRE INTERVENCION'].nunique()}</strong> proyectos únicos en BBDD CICLOPE
    </div>""", unsafe_allow_html=True)

if ejecutar:
    # Construir índice BBDD
    cols_bbdd = ['NOMBRE INTERVENCION', 'OBJETIVO GENERAL', 'ORIGEN DEL ACTOR', 'NOMBRE ACTOR']
    if 'CODIGO INTERVENCION' in df_bbdd.columns:
        cols_bbdd = ['CODIGO INTERVENCION'] + cols_bbdd

    bbdd_unica = (df_bbdd[cols_bbdd]
                  .drop_duplicates(subset=['NOMBRE INTERVENCION']).copy())
    bbdd_unica = bbdd_unica[bbdd_unica['NOMBRE INTERVENCION'].str.strip() != ''].reset_index(drop=True)
    bbdd_unica['_nombre_limpio'] = bbdd_unica['NOMBRE INTERVENCION'].apply(limpiar_parentesis)
    bbdd_unica['_nombre_norm']   = bbdd_unica['_nombre_limpio'].apply(normalizar)
    bbdd_unica['_objetivo_norm'] = bbdd_unica['OBJETIVO GENERAL'].apply(normalizar)
    st.session_state.bbdd_unica = bbdd_unica

    # Cargar modelo y codificar
    with st.status("🧠 Preparando motor neural…", expanded=True) as status_box:
        st.write("Cargando modelo multilingüe (primera vez: ~2 min, luego instantáneo)…")
        modelo_cargado = cargar_modelo()
        st.write("✅ Modelo listo")
        st.write(f"Codificando {len(bbdd_unica)} entradas de la BBDD…")
        textos_bbdd = bbdd_unica['_nombre_limpio'].tolist()
        bbdd_hash = str(hash(str(textos_bbdd[:5]) + str(len(textos_bbdd))))
        embeddings_bbdd = codificar_bbdd(bbdd_hash, textos_bbdd)
        st.session_state.embeddings_bbdd = embeddings_bbdd
        st.write(f"✅ {embeddings_bbdd.shape[0]} vectores de {embeddings_bbdd.shape[1]} dimensiones")
        status_box.update(label="✅ Motor listo", state="complete")

    # Ejecutar
    pb = st.progress(0, text="Iniciando contraste…")
    def update_pb(done, total):
        pb.progress(done/total, text=f"Contrastando {done}/{total} proyectos…")
    df_resultado = contrastar(df_anexos, bbdd_unica, embeddings_bbdd, update_pb)
    pb.empty()
    st.session_state.df_resultado = df_resultado
    st.rerun()

# ── Mostrar resultados ────────────────────────────────────────────────────────
if st.session_state.df_resultado is None:
    st.stop()

df_resultado = st.session_state.df_resultado
df_bbdd      = st.session_state.df_bbdd
filtros      = st.session_state.filtros

umbral_act  = filtros.get('umbral_es', UMBRAL_SC_ES)
estados_sel = filtros.get('estados_sel', ['✅ Registrado','🔎 Posible (revisar)','❌ No encontrado'])

# Recalcular con umbral actual
def recalc(row):
    if '⚠️' in str(row['ESTADO_MATCH']): return '⚠️ Sin nombre'
    sc   = float(row.get('SCORE_COMBINADO', 0) or 0)
    fuz  = float(row.get('SCORE_FUZZY', 0) or 0)
    lang = str(row.get('IDIOMA_DETECTADO', 'es'))
    if lang == 'es':
        if sc >= umbral_act and fuz >= FUZ_MIN_ES: return '✅ Registrado'
    else:
        if sc >= max(40, umbral_act - 6): return '✅ Registrado'
    if sc >= UMBRAL_POSIBLE: return '🔎 Posible (revisar)'
    return '❌ No encontrado'

df_view = df_resultado.copy()
df_view['ESTADO_MATCH'] = df_view.apply(recalc, axis=1)

# Filtro por actor
tipo_filtro = filtros.get('tipo_filtro','Sin filtro')
nombres_filtrados = None
if tipo_filtro == "Origen del Actor" and filtros.get('origen_sel','-- Todos --') != '-- Todos --':
    nombres_filtrados = set(df_bbdd[df_bbdd['ORIGEN DEL ACTOR']==filtros['origen_sel']]['NOMBRE INTERVENCION'])
elif tipo_filtro == "Nombre del Actor" and filtros.get('nombre_actor_sel','-- Todos --') != '-- Todos --':
    nombres_filtrados = set(df_bbdd[df_bbdd['NOMBRE ACTOR']==filtros['nombre_actor_sel']]['NOMBRE INTERVENCION'])

if nombres_filtrados is not None:
    def recheck(row):
        if row['ESTADO_MATCH']=='✅ Registrado':
            return '✅ Registrado' if row['NOMBRE_MATCH'] in nombres_filtrados else '🔄 Otro actor'
        return row['ESTADO_MATCH']
    df_view['ESTADO_MATCH'] = df_view.apply(recheck, axis=1)

extras = ['🔄 Otro actor'] if '✅ Registrado' in estados_sel else []
if estados_sel:
    df_filtrado = df_view[df_view['ESTADO_MATCH'].isin(estados_sel + extras)]
else:
    df_filtrado = df_view

# Conteos
cv = df_view['ESTADO_MATCH'].value_counts()
reg_n = cv.get('✅ Registrado', 0)
pos_n = cv.get('🔎 Posible (revisar)', 0)
pen_n = cv.get('❌ No encontrado', 0)
sin_n = cv.get('⚠️ Sin nombre', 0)

# ── Métricas ──────────────────────────────────────────────────────────────────
c1,c2,c3,c4,c5 = st.columns(5)
for col, val, label, color in [
    (c1, reg_n, "Ya registrados",      "green"),
    (c2, pos_n, "Posibles (revisar)",  "purple"),
    (c3, pen_n, "Pendientes registro", "red"),
    (c4, sin_n, "Sin nombre",          "yellow"),
    (c5, len(df_resultado), "Total",   "blue"),
]:
    with col:
        st.markdown(f"""
        <div class="metric-card {color}">
          <div class="metric-value">{val}</div>
          <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs de resultados ────────────────────────────────────────────────────────
COLS_TABLA = ['ESTADO_MATCH','NOMBRE_PROYECTO_ANEXO','NOMBRE_APORTANTE',
              'IDIOMA_DETECTADO','SCORE_COMBINADO','SCORE_SEMANTICO','SCORE_FUZZY',
              'CODIGO_MATCH','NOMBRE_MATCH','ORIGEN_ACTOR_MATCH','NOMBRE_ACTOR_MATCH',
              'FECHA_INICIO','FECHA_FIN']
COLS_TABLA = [c for c in COLS_TABLA if c in df_filtrado.columns]

def styled_df(df_in):
    def color_row(row):
        v = str(row['ESTADO_MATCH'])
        if   '✅' in v: bg,tc = '#f0fdf4','#166534'
        elif '🔎' in v: bg,tc = '#faf5ff','#6b21a8'
        elif '❌' in v: bg,tc = '#fef2f2','#991b1b'
        elif '🔄' in v: bg,tc = '#fefce8','#92400e'
        else:            bg,tc = '#f8fafc','#475569'
        return [f'background-color:{bg};color:{tc}' if c=='ESTADO_MATCH' else '' for c in row.index]
    return df_in.style.apply(color_row, axis=1).format(
        {'SCORE_COMBINADO':'{:.1f}%','SCORE_SEMANTICO':'{:.1f}%','SCORE_FUZZY':'{:.1f}%'}, na_rep='')

tab1,tab2,tab3,tab4 = st.tabs([
    f"📋 Todos ({len(df_filtrado)})",
    f"✅ Registrados ({reg_n})",
    f"🔎 Posibles ({pos_n})",
    f"❌ Pendientes ({pen_n})",
])

with tab1:
    st.dataframe(styled_df(df_filtrado[COLS_TABLA]), use_container_width=True, height=520)

with tab2:
    df_r = df_filtrado[df_filtrado['ESTADO_MATCH']=='✅ Registrado'][COLS_TABLA]
    if len(df_r): st.dataframe(styled_df(df_r), use_container_width=True, height=520)
    else: st.info("No hay proyectos registrados con los filtros actuales.")

with tab3:
    df_p = df_filtrado[df_filtrado['ESTADO_MATCH']=='🔎 Posible (revisar)'][COLS_TABLA]
    if len(df_p):
        st.markdown('<div class="warning-box">⚠️ <strong>Revise estos proyectos manualmente</strong> antes de crear registros nuevos en la BBDD.</div>', unsafe_allow_html=True)
        st.dataframe(styled_df(df_p), use_container_width=True, height=480)
    else: st.info("No hay proyectos en zona de revisión.")

with tab4:
    df_n = df_filtrado[df_filtrado['ESTADO_MATCH']=='❌ No encontrado'][COLS_TABLA]
    if len(df_n): st.dataframe(styled_df(df_n), use_container_width=True, height=520)
    else: st.success("🎉 No hay proyectos pendientes de registro.")

# ── Exportar ──────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
col_dl, col_dl_info = st.columns([1,3])
with col_dl:
    excel_bytes = exportar_excel(df_resultado)
    st.download_button(
        label="💾 Descargar Excel",
        data=excel_bytes,
        file_name="Contraste_Proyectos_CICLOPE.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )
with col_dl_info:
    st.markdown('<div class="info-box" style="margin:0">Excel con 4 hojas: <strong>Contraste Completo · Ya Registrados · Posibles - Revisar · Pendientes de Registro</strong></div>', unsafe_allow_html=True)

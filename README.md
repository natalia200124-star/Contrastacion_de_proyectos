# CICLOPE · Contraste Neural de Proyectos

Sistema de identificación de duplicados en bases de datos de cooperación internacional.
Motor: `paraphrase-multilingual-MiniLM-L12-v2` (red neuronal 50+ idiomas) + `rapidfuzz`.

---

## Estructura de archivos

```
ciclope_app/
├── app.py                  ← Aplicación principal
├── BBDD_actual.xlsx        ← ⚠️ DEBE COLOCAR AQUÍ la BBDD CICLOPE
├── requirements.txt        ← Dependencias Python
├── .streamlit/
│   └── config.toml         ← Configuración visual
└── README.md
```

---

## Paso 1 — Colocar la BBDD

Copie el archivo `BBDD_actual.xlsx` (que debe contener la hoja **"BBDD AOD CICLOPE"**)
en la misma carpeta que `app.py`. La app lo cargará automáticamente sin que el usuario
tenga que subirlo cada vez.

---

## Paso 2 — Probar localmente

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar la app
streamlit run app.py
```

La primera vez que se ejecute descargará el modelo neuronal (~500 MB).
Las siguientes ejecuciones usan la caché y son instantáneas.

---

## Paso 3 — Desplegar en Streamlit Community Cloud (gratuito)

1. Cree un repositorio en GitHub con estos archivos
2. Vaya a [share.streamlit.io](https://share.streamlit.io)
3. Conecte su cuenta de GitHub
4. Seleccione el repositorio y el archivo `app.py`
5. Haga clic en **Deploy**

> ⚠️ **BBDD en GitHub**: Si la BBDD contiene datos sensibles, no la suba al repositorio público.
> En ese caso, en Streamlit Cloud use **Secrets** o permita que el usuario la suba manualmente
> (la app lo maneja automáticamente si no encuentra el archivo local).

---

## Paso 4 — Desplegar en servidor propio

```bash
# Con Docker
docker run -p 8501:8501 \
  -v $(pwd):/app \
  -w /app \
  python:3.11-slim \
  bash -c "pip install -r requirements.txt && streamlit run app.py --server.port 8501"

# O con systemd / supervisor para producción
streamlit run app.py --server.port 8501 --server.headless true
```

---

## Uso de la aplicación

1. **Suba** el Excel con proyectos a contrastar (cualquier formato)
2. Haga clic en **🚀 Ejecutar contraste**
3. Explore los resultados en las 4 pestañas
4. Use los **filtros** del panel izquierdo para segmentar por actor u origen
5. **Descargue** el Excel con los resultados completos

### Estados de resultado

| Estado | Significado |
|--------|-------------|
| ✅ Registrado | El proyecto ya existe en la BBDD CICLOPE |
| 🔎 Posible (revisar) | Similitud media — revisar manualmente |
| ❌ No encontrado | Pendiente de registro en la BBDD |
| ⚠️ Sin nombre | Fila sin nombre de proyecto detectado |

### Umbrales calibrados

- **Español**: Score ≥ 78% AND Fuzzy ≥ 76%
- **Inglés/otro**: Score ≥ 72%  
- **Posible**: Score ≥ 55%

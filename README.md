# Mix óptimo de unidades en un desarrollo inmobiliario

Trabajo de Aplicación Final · Optimización

Prototipo que decide **cuántas unidades de cada tipología** (monoambientes, 2, 3 y 4 ambientes,
locales y cocheras) conviene construir en un terreno para **maximizar la ganancia** del
desarrollador, respetando superficie construible, presupuesto de obra, demanda del mercado y
reglas comerciales. Modelo de programación lineal entera mixta (MILP) en **PuLP**, resuelto con
**HiGHS** (o CBC), con interfaz web en **Streamlit**.

## Cómo correrlo

```bash
pip install -r requirements.txt
streamlit run app.py          # abre http://localhost:8501
python experimentos.py        # regenera todas las tablas y figuras del informe en outputs/
```

## Qué hace la app

| Pestaña | Contenido |
| --- | --- |
| 📥 Datos | Carga de Excel/CSV o uso del ejemplo; edición de tipologías y parámetros como formulario; validación |
| ✅ Solución óptima | KPIs, mix de unidades, uso de recursos, restricciones activas y recomendaciones en lenguaje natural; descarga en Excel |
| 📈 Sensibilidad | Precios sombra, costos reducidos y rangos (LP de la configuración óptima); barrido paramétrico del MILP; tornado; puntos de equilibrio |
| 🎲 Robustez | Simulación Monte Carlo y modelo estocástico en dos etapas (media − CVaR); VSS y EVPI |
| 📐 Modelo | Formulación matemática |

## Formato de entrada

Excel con dos hojas (la app ofrece una plantilla: `data/ejemplo_desarrollo.xlsx`):

- **proyecto**: `parametro | valor | unidad | descripcion` (superficie construible, presupuesto, cocheras, precios, % mínimos…).
- **tipologias**: una fila por tipología con `tipologia, categoria (mono|chica|familiar|comercial), sup_propia_m2, factor_comun, precio_m2, costo_m2, demanda_max, lote_min, costo_fijo_diseno, cocheras_req`.

También acepta un CSV sólo con las tipologías (`data/tipologias_ejemplo.csv`).

## Estructura

```
app.py              interfaz Streamlit
core/data.py        carga, validación y plantilla de datos
core/model.py       MILP, relajación LP, análisis post-óptimo (HiGHS ranging)
core/analysis.py    barridos paramétricos, tornado, equilibrio, Monte Carlo, modelo estocástico
core/reporting.py   recomendaciones en lenguaje natural y exportación a Excel
experimentos.py     reproduce los resultados del informe
data/               instancia de ejemplo (CABA, 2026)
outputs/            resultados (CSV, JSON, PNG)
```

## Resultado del caso de ejemplo

29 departamentos de 2 ambientes, 14 de 3 ambientes, 2 locales y 9 cocheras →
**ganancia USD 964.440**, margen 12,3% sobre ventas. Ver el informe para el análisis completo.

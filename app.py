"""Prototipo: Mix óptimo de unidades para un desarrollo inmobiliario.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import analysis as A
from core import data as D
from core import model as M
from core import reporting as R

st.set_page_config(page_title="Mix óptimo de unidades", page_icon="🏢", layout="wide")

COLORES = ["#2F6690", "#3A7CA5", "#81C3D7", "#D9A441", "#9E4770", "#6B8F71", "#555555"]


# ----------------------------------------------------------------------------
# Estado y caché
# ----------------------------------------------------------------------------
def _clave(inst: D.Instancia) -> str:
    return json.dumps(inst.params, sort_keys=True) + inst.tipologias.to_json()


def _desde_clave(clave: str) -> D.Instancia:
    i = clave.index("}") + 1
    params = json.loads(clave[:i])
    tip = pd.read_json(io_str(clave[i:])).reset_index().rename(columns={"index": "tipologia"})
    return D.construir_instancia(params, tip)


def io_str(s):
    import io
    return io.StringIO(s)


@st.cache_data(show_spinner=False)
def resolver_cache(clave: str):
    inst = _desde_clave(clave)
    r = M.resolver(inst)
    if not r.optimo:
        return r.estado, None, None, None
    sens = M.sensibilidad_lp(inst, r.y)
    rel = M.resolver(inst, relajar=True)
    return r.estado, r, sens, rel.z


@st.cache_data(show_spinner=False)
def tornado_cache(clave: str, var: float):
    return A.tornado(_desde_clave(clave), var)


@st.cache_data(show_spinner=False)
def barrido_cache(clave: str, nombre: str, valores: tuple):
    inst = _desde_clave(clave)
    mods = {
        "Superficie construible (m²)": A.mod_param("sup_construible_max"),
        "Presupuesto de obra (USD)": A.mod_param("presupuesto_obra"),
        "Multiplicador de precios de venta": A.mod_mult_precios,
        "Multiplicador de costo de construcción": A.mod_mult_costos,
        "Multiplicador de demanda": A.mod_mult_demanda,
        "Capacidad de cocheras": A.mod_param("cocheras_max"),
    }
    if nombre.startswith("Precio m² · "):
        mod = A.mod_precio_tipologia(nombre.split(" · ", 1)[1])
    elif nombre.startswith("Demanda · "):
        mod = A.mod_demanda_tipologia(nombre.split(" · ", 1)[1])
    else:
        mod = mods[nombre]
    return A.barrido(inst, mod, list(valores))


@st.cache_data(show_spinner=False)
def equilibrio_cache(clave: str):
    inst = _desde_clave(clave)
    return (A.punto_equilibrio(inst, A.mod_mult_precios, 0.3, 1.0),
            A.punto_equilibrio(inst, A.mod_mult_costos, 1.0, 2.5))


@st.cache_data(show_spinner=False)
def robustez_cache(clave: str, cfg_json: str, n_opt: int, lam: float):
    inst = _desde_clave(clave)
    cfg = A.ConfigEscenarios(**json.loads(cfg_json))
    ev = A.generar_escenarios(inst, cfg)                              # evaluación (fuera de muestra)
    opt = A.generar_escenarios(inst, A.ConfigEscenarios(**{**json.loads(cfg_json), "n": n_opt,
                                                            "semilla": 7}))   # misma semilla que experimentos.py
    det = M.resolver(inst)
    sto = A.resolver_estocastico(inst, opt, lam=lam)
    g_det = A.ganancia_en_escenarios(inst, det.x, det.y, det.c, ev)
    g_sto = A.ganancia_en_escenarios(inst, sto.x, sto.y, sto.c, ev) if sto.optimo else None
    ws = A.esperar_y_ver(inst, ev, n=min(300, cfg.n))
    return det, sto, g_det, g_sto, ws


# ----------------------------------------------------------------------------
# Barra lateral: carga de datos
# ----------------------------------------------------------------------------
st.sidebar.title("🏢 Mix óptimo de unidades")
st.sidebar.caption("Optimización · TAF · Programación lineal entera mixta")
fuente = st.sidebar.radio("Datos de entrada", ["Ejemplo incluido", "Subir Excel (.xlsx)", "Subir CSV de tipologías"])

if "inst" not in st.session_state:
    st.session_state.inst = D.ejemplo()
    st.session_state.origen = "ejemplo"

try:
    if fuente == "Subir Excel (.xlsx)":
        f = st.sidebar.file_uploader("Archivo con hojas 'proyecto' y 'tipologias'", type=["xlsx"])
        if f is not None and st.session_state.get("origen") != f.name + str(f.size):
            st.session_state.inst = D.cargar_excel(f)
            st.session_state.origen = f.name + str(f.size)
    elif fuente == "Subir CSV de tipologías":
        f = st.sidebar.file_uploader("CSV de tipologías (parámetros del proyecto en la pestaña Datos)", type=["csv"])
        if f is not None and st.session_state.get("origen") != f.name + str(f.size):
            st.session_state.inst = D.cargar_csv(f, st.session_state.inst.params)
            st.session_state.origen = f.name + str(f.size)
    elif st.session_state.get("origen") != "ejemplo":
        st.session_state.inst = D.ejemplo()
        st.session_state.origen = "ejemplo"
except D.ErrorDeDatos as e:
    st.sidebar.error(f"Error en los datos:\n\n{e}")

st.sidebar.download_button("⬇️ Descargar plantilla Excel",
                           D.a_excel(D.ejemplo_params(), D.ejemplo_tipologias()),
                           "plantilla_mix_unidades.xlsx")
st.sidebar.markdown("---")
st.sidebar.markdown("**Cómo usar**\n1. Cargá o editá los datos.\n2. Mirá la solución óptima.\n"
                    "3. Explorá sensibilidad y robustez.\n4. Descargá el informe en Excel.")

inst: D.Instancia = st.session_state.inst

tab_datos, tab_sol, tab_sens, tab_rob, tab_mod = st.tabs(
    ["📥 Datos", "✅ Solución óptima", "📈 Sensibilidad", "🎲 Robustez", "📐 Modelo"])

# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
with tab_datos:
    st.subheader(inst.params["nombre_proyecto"])
    st.caption("Podés editar cualquier celda; la solución se recalcula automáticamente.")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("**Tipologías**")
        tip_edit = st.data_editor(
            inst.tipologias.reset_index(), num_rows="dynamic", width="stretch",
            column_config={
                "categoria": st.column_config.SelectboxColumn(options=sorted(D.CATEGORIAS)),
                "factor_comun": st.column_config.NumberColumn(format="%.2f"),
            }, key="ed_tip")
    with c2:
        st.markdown("**Parámetros del proyecto**")
        par_df = pd.DataFrame([{"parametro": k, "valor": inst.params[k], "unidad": v[1], "descripcion": v[2]}
                               for k, v in D.PARAMETROS.items() if k != "nombre_proyecto"])
        par_edit = st.data_editor(par_df, disabled=["parametro", "unidad", "descripcion"],
                                  width="stretch", hide_index=True, key="ed_par")
    try:
        nuevos = {**inst.params, **{r.parametro: float(r.valor) for r in par_edit.itertuples()}}
        inst = D.construir_instancia(nuevos, tip_edit)
        st.session_state.inst_actual = inst
    except (D.ErrorDeDatos, ValueError) as e:
        st.error(f"Datos inválidos: {e}")
        st.stop()
    for a in inst.advertencias:
        st.warning(a)
    with st.expander("Coeficientes derivados (lo que ve el modelo)"):
        co = M.coeficientes(inst)
        st.dataframe(co.style.format("{:,.1f}"), width="stretch")
        st.caption(f"Margen por cochera: {R.usd(M.margen_cochera(inst))}")

clave = _clave(inst)
with st.spinner("Optimizando…"):
    estado, res, sens, z_rel = resolver_cache(clave)

# ----------------------------------------------------------------------------
# Solución
# ----------------------------------------------------------------------------
with tab_sol:
    if res is None:
        st.error(f"El modelo no tiene solución óptima (estado: {estado}). Revisá que la superficie y "
                 "el presupuesto alcancen para los lotes mínimos y el % de unidades familiares.")
    else:
        k = res.kpis()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ganancia", R.compacto(k["ganancia"]), help=R.usd(k["ganancia"]))
        m2.metric("Margen s/ventas", R.pct(k["margen_sobre_ventas"]))
        m3.metric("ROI", R.pct(k["roi"]))
        m4.metric("Viviendas", f"{k['unidades_vivienda']:.0f}")
        st.caption(f"Ventas brutas {R.usd(k['ventas_brutas'])} · inversión total {R.usd(k['inversion_total'])} · "
                   f"{R.num(k['m2_vendibles'])} m² vendibles")

        st.markdown("#### Recomendación")
        for msg in R.interpretar(res, sens):
            st.markdown(f"- {msg}")

        c1, c2 = st.columns([1.3, 1])
        with c1:
            st.markdown("#### Mix de unidades")
            mix = res.tabla_mix()
            st.dataframe(mix.style.format({c: R.num for c in mix.columns if c != "Tipología"}),
                         width="stretch", hide_index=True)
        with c2:
            st.markdown("#### Uso de los recursos")
            uso = pd.DataFrame({"Recurso": ["Superficie construible", "Presupuesto de obra", "Cocheras (subsuelo)"],
                                "Uso": [k["uso_area"], k["uso_presupuesto"], res.c / inst.params["cocheras_max"]]})
            fig = px.bar(uso, x="Uso", y="Recurso", orientation="h", range_x=[0, 1.05], text_auto=".1%",
                         color_discrete_sequence=[COLORES[0]])
            fig.update_layout(height=230, margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
            un = mix[mix["Tipología"] != "Cocheras"]
            fig = px.bar(un, x="Tipología", y="Unidades", color="Tipología", color_discrete_sequence=COLORES)
            fig.add_scatter(x=un["Tipología"], y=un["Demanda máx."], mode="markers", name="Demanda máx.",
                            marker=dict(symbol="line-ew-open", size=28, color="#222", line=dict(width=3)))
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
            st.plotly_chart(fig, width="stretch")

        st.markdown("#### Restricciones")
        tr = res.tabla_restricciones()
        st.dataframe(tr.style.format({"Uso": "{:,.1f}", "Límite": "{:,.1f}", "Holgura": "{:,.1f}"})
                     .apply(lambda r: ["background-color:#fde9c8" if r["Activa"] else "" for _ in r], axis=1),
                     width="stretch", hide_index=True)
        gap = (z_rel - res.z) / abs(res.z) if res.z else 0
        st.caption(f"Relajación LP (sin integralidad): {R.usd(z_rel)} → brecha de integralidad {R.pct(gap, 2)}. "
                   f"Resuelto con {type(M.solver_disponible()).__name__} vía PuLP.")
        st.download_button("⬇️ Descargar resultados (Excel)", R.a_excel_resultados(res, sens),
                           "resultado_mix_unidades.xlsx", type="primary")

# ----------------------------------------------------------------------------
# Sensibilidad
# ----------------------------------------------------------------------------
with tab_sens:
    if res is None:
        st.info("Primero hace falta una solución factible.")
    else:
        st.markdown("""
**¿Por qué así?** En un modelo entero no existe el análisis post-óptimo clásico (no hay una base
del simplex que interpretar). Lo resolvemos en dos capas:
1. **Post-óptimo sobre la configuración óptima:** se fijan las binarias $y_t$ del óptimo entero y se
   relajan las cantidades. En ese LP los precios sombra, costos reducidos y rangos son válidos.
2. **Paramétrico sobre el MILP:** se re-optimiza el modelo entero completo variando un parámetro
   *ceteris paribus*; esto captura los saltos discretos del mix que el LP no ve.
""")
        st.markdown("#### 1 · Precios sombra y rangos (LP de la configuración óptima)")
        rs = sens["restricciones"]
        rs = rs[~rs["id"].str.startswith("lote_") | (rs["Precio sombra"].abs() > 1e-6)]
        st.dataframe(rs.drop(columns="id").style.format(
            {"Actividad": "{:,.2f}", "RHS": "{:,.2f}", "Holgura": "{:,.2f}", "Precio sombra": "{:,.2f}",
             "RHS mín. (rango)": "{:,.2f}", "RHS máx. (rango)": "{:,.2f}"}),
            width="stretch", hide_index=True)
        st.dataframe(sens["variables"].style.format(
            {c: "{:,.2f}" for c in sens["variables"].columns if c != "Variable"}),
            width="stretch", hide_index=True)
        st.caption(f"Ganancia del LP de configuración fija: {R.usd(sens['z_lp'])} "
                   f"(vs. {R.usd(res.z)} entera).")

        st.markdown("#### 2 · Análisis paramétrico (re-optimizando el MILP)")
        opciones = ["Superficie construible (m²)", "Presupuesto de obra (USD)", "Multiplicador de precios de venta",
                    "Multiplicador de costo de construcción", "Multiplicador de demanda", "Capacidad de cocheras"] + \
                   [f"Precio m² · {t}" for t in inst.T] + [f"Demanda · {t}" for t in inst.T]
        c1, c2, c3 = st.columns([2, 1, 1])
        nombre = c1.selectbox("Parámetro", opciones)
        if nombre.startswith("Multiplicador"):
            base_v, lo_d, hi_d = 1.0, 0.7, 1.3
        elif nombre.startswith("Precio m² · "):
            base_v = float(inst.tipologias.at[nombre.split(" · ")[1], "precio_m2"]); lo_d, hi_d = 0.85 * base_v, 1.15 * base_v
        elif nombre.startswith("Demanda · "):
            base_v = float(inst.tipologias.at[nombre.split(" · ")[1], "demanda_max"]); lo_d, hi_d = 0.0, 2 * base_v
        else:
            key = {"Superficie construible (m²)": "sup_construible_max", "Presupuesto de obra (USD)": "presupuesto_obra",
                   "Capacidad de cocheras": "cocheras_max"}[nombre]
            base_v = float(inst.params[key]); lo_d, hi_d = 0.6 * base_v, 1.4 * base_v
        lo = c2.number_input("Desde", value=float(lo_d))
        hi = c3.number_input("Hasta", value=float(hi_d))
        pasos = st.slider("Cantidad de puntos", 5, 41, 21)
        vals = tuple(np.round(np.linspace(lo, hi, pasos), 4))
        with st.spinner("Re-optimizando…"):
            b = barrido_cache(clave, nombre, vals)
        ok = b[b["estado"] == "Optimal"]
        fig = go.Figure()
        for i, t in enumerate(inst.T):
            fig.add_bar(x=ok["valor"], y=ok[f"x[{t}]"], name=t, marker_color=COLORES[i % len(COLORES)], yaxis="y2", opacity=0.55)
        fig.add_scatter(x=ok["valor"], y=ok["ganancia"], name="Ganancia (USD)", mode="lines+markers",
                        line=dict(color="#111", width=3))
        fig.add_vline(x=base_v, line_dash="dot", annotation_text="caso base")
        fig.update_layout(barmode="stack", height=430, margin=dict(t=30),
                          yaxis=dict(title="Ganancia (USD)"),
                          yaxis2=dict(title="Unidades", overlaying="y", side="right", showgrid=False),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        cambios = ok[ok.get("cambia_mix", False) == True]  # noqa: E712
        if len(b) > len(ok):
            st.warning(f"Infactible para {len(b) - len(ok)} valores del rango.")
        st.caption(f"El mix óptimo cambia en {len(cambios)} de los {len(ok)} puntos evaluados.")

        st.markdown("#### 3 · Tornado: ¿qué parámetro pesa más?")
        var = st.slider("Variación de cada parámetro (±)", 0.05, 0.30, 0.10, 0.05, format="%.2f")
        tor = tornado_cache(clave, var)
        fig = go.Figure()
        fig.add_bar(y=tor["factor"], x=tor["delta_bajo"], orientation="h", name=f"−{var:.0%}", marker_color=COLORES[4])
        fig.add_bar(y=tor["factor"], x=tor["delta_alto"], orientation="h", name=f"+{var:.0%}", marker_color=COLORES[0])
        fig.update_layout(barmode="overlay", height=380, xaxis_title="Δ ganancia vs. caso base (USD)", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### 4 · Puntos de equilibrio")
        eq_p, eq_c = equilibrio_cache(clave)
        c1, c2 = st.columns(2)
        c1.metric("Caída de precios que lleva la ganancia a 0", R.pct(1 - eq_p) if eq_p else "fuera de rango")
        c2.metric("Suba de costos que lleva la ganancia a 0", R.pct(eq_c - 1) if eq_c else "fuera de rango")

# ----------------------------------------------------------------------------
# Robustez
# ----------------------------------------------------------------------------
with tab_rob:
    if res is None:
        st.info("Primero hace falta una solución factible.")
    else:
        st.markdown("""
El modelo determinístico supone precios, costos y demanda conocidos. Acá simulamos **escenarios de
mercado** y comparamos dos planes:
- **Determinístico**: el óptimo de la pestaña anterior.
- **Estocástico**: elegido maximizando $(1-\\lambda)\\,\\mathbb{E}[G] + \\lambda\\,\\mathrm{CVaR}_{10\\%}[G]$
  sobre escenarios, sabiendo que las unidades no absorbidas se liquidan con descuento.
Los planes se evalúan sobre un conjunto de escenarios **distinto** al usado para optimizar (fuera de muestra).
""")
        c1, c2, c3, c4 = st.columns(4)
        vm = c1.slider("Volatilidad de precios", 0.0, 0.20, 0.08, 0.01)
        vd = c2.slider("Ruido de demanda", 0.0, 0.50, 0.20, 0.05)
        vc = c3.slider("Volatilidad de costos", 0.0, 0.15, 0.06, 0.01)
        lam = c4.slider("Aversión al riesgo λ", 0.0, 1.0, 0.0, 0.1)
        c1, c2, c3 = st.columns(3)
        sc = c1.slider("Sobrecosto esperado", -0.05, 0.15, 0.03, 0.01)
        el = c2.slider("Elasticidad demanda–mercado", 0.0, 4.0, 2.0, 0.5)
        n_opt = c3.select_slider("Escenarios para optimizar", [50, 100, 200, 300], 300)
        cfg = dict(n=2000, vol_mercado=vm, elasticidad_demanda=el, vol_demanda=vd,
                   sesgo_costo=sc, vol_costo=vc, semilla=2026)
        if st.button("▶️ Simular y optimizar bajo incertidumbre", type="primary") or st.session_state.get("rob_ok"):
            st.session_state.rob_ok = True
            with st.spinner("Simulando 2.000 escenarios y resolviendo el modelo estocástico…"):
                det, sto, g_det, g_sto, ws = robustez_cache(clave, json.dumps(cfg), n_opt, lam)
            md, ms = A.metricas_riesgo(g_det), A.metricas_riesgo(g_sto)
            tabla = pd.DataFrame({
                "Determinístico": [md[k] for k in ("media", "desvio", "p05", "cvar10", "p95")] + [md["prob_perdida"]],
                "Estocástico": [ms[k] for k in ("media", "desvio", "p05", "cvar10", "p95")] + [ms["prob_perdida"]],
            }, index=["Ganancia media", "Desvío", "Percentil 5", "CVaR 10% (media del peor 10%)", "Percentil 95",
                      "Probabilidad de pérdida"])
            c1, c2 = st.columns([1, 1.3])
            with c1:
                st.dataframe(tabla.style.format(lambda v: R.pct(v) if abs(v) < 1 else R.usd(v)),
                             width="stretch")
                vss, evpi = ms["media"] - md["media"], ws - ms["media"]
                st.metric("Valor de la solución estocástica (VSS)", R.compacto(vss), help=R.usd(vss))
                st.metric("Valor esperado de la información perfecta (EVPI)", R.compacto(evpi), help=R.usd(evpi))
                planes = pd.DataFrame({"Determinístico": {**det.x, "Cocheras": det.c},
                                       "Estocástico": {**sto.x, "Cocheras": sto.c}})
                st.dataframe(planes, width="stretch")
            with c2:
                h = pd.DataFrame({"Ganancia": np.concatenate([g_det, g_sto]),
                                  "Plan": ["Determinístico"] * len(g_det) + ["Estocástico"] * len(g_sto)})
                fig = px.histogram(h, x="Ganancia", color="Plan", barmode="overlay", nbins=60, opacity=0.6,
                                   color_discrete_sequence=[COLORES[6], COLORES[0]],
                                   labels={"Ganancia": "Ganancia realizada (USD)"})
                fig.update_yaxes(title="Escenarios")
                fig.add_vline(x=0, line_dash="dash", line_color="#900")
                fig.update_layout(height=420, margin=dict(t=10), legend=dict(orientation="h", y=1.08))
                st.plotly_chart(fig, width="stretch")
            st.info(f"La ganancia nominal del plan determinístico ({R.usd(det.z)}) supone que todo se vende al "
                    f"precio previsto. Con incertidumbre su media realizada es {R.usd(md['media'])}: "
                    "cuando la demanda viene baja se liquidan unidades con descuento y cuando viene alta "
                    "no hay más unidades para vender (efecto de Jensen).")

# ----------------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------------
with tab_mod:
    st.markdown("#### Formulación (MILP)")
    st.markdown("**Conjuntos:** $T$ tipologías; $R\\subseteq T$ residenciales; $F\\subseteq R$ familiares; "
                "$M\\subseteq R$ monoambientes.")
    st.markdown("**Variables:** $x_t\\in\\mathbb{Z}_+$ unidades de la tipología $t$; "
                "$y_t\\in\\{0,1\\}$ se incluye la tipología $t$; $c\\in\\mathbb{Z}_+$ cocheras.")
    st.latex(r"\max\ Z=\sum_{t\in T} g_t\,x_t + g_c\,c-\sum_{t\in T} f_t\,y_t-(C_{terr}+C_{fijo})")
    st.latex(r"g_t = (1-\gamma)\,p_t\,s_t - k_t\,s_t(1+\phi_t),\qquad g_c=(1-\gamma)\,p_c-k_c")
    st.latex(r"\begin{aligned}"
             r"&\textstyle\sum_t s_t(1+\phi_t)\,x_t \le S_{max} && \text{(superficie)}\\"
             r"&\textstyle\sum_t k_t s_t(1+\phi_t)\,x_t + k_c c + \sum_t f_t y_t \le B && \text{(presupuesto)}\\"
             r"&\textstyle c \ge \sum_t r_t x_t,\quad c\le C_{max} && \text{(cocheras)}\\"
             r"&\textstyle\sum_{t\in F} x_t \ge \alpha \sum_{t\in R} x_t && \text{(mín. familiares)}\\"
             r"&\textstyle\sum_{t\in M} x_t \le \beta \sum_{t\in R} x_t && \text{(máx. monoambientes)}\\"
             r"&m_t\,y_t \le x_t \le D_t\,y_t \quad \forall t && \text{(lote mínimo y demanda)}\\"
             r"&\textstyle\sum_t y_t \le K && \text{(estandarización)}"
             r"\end{aligned}")

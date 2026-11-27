"""Modelo MILP de mix óptimo de unidades para un desarrollo inmobiliario.

Notación (ver informe, sección 3):
  T            tipologías;  F ⊂ T familiares, M ⊂ T monoambientes, R ⊂ T residenciales
  x_t ∈ Z+     unidades de la tipología t
  y_t ∈ {0,1}  1 si la tipología t se incluye en el proyecto
  c   ∈ Z+     cocheras
  max Z = Σ_t g_t x_t + g_c c − Σ_t f_t y_t − (terreno + costos fijos)
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field

import pandas as pd
import pulp

from .data import Instancia

TOL = 1e-6


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
def solver_disponible(msg: bool = False, tiempo: float | None = 60):
    """HiGHS (pip install highspy) y, si no está, CBC."""
    disponibles = pulp.listSolvers(onlyAvailable=True)
    if "HiGHS" in disponibles:
        return pulp.HiGHS(msg=msg, timeLimit=tiempo)
    if "HiGHS_CMD" in disponibles:
        return pulp.HiGHS_CMD(msg=msg, timeLimit=tiempo)
    if "PULP_CBC_CMD" in disponibles:
        return pulp.PULP_CBC_CMD(msg=msg, timeLimit=tiempo)
    raise RuntimeError("No hay solver disponible. Instalar con: pip install highspy")


# ----------------------------------------------------------------------------
# Coeficientes derivados
# ----------------------------------------------------------------------------
def coeficientes(inst: Instancia) -> pd.DataFrame:
    """Por tipología: m2 construidos, ingreso neto, costo de obra y margen por unidad."""
    t, p = inst.tipologias, inst.params
    df = pd.DataFrame(index=t.index)
    df["m2_construidos"] = t["sup_propia_m2"] * (1 + t["factor_comun"])
    df["ingreso_neto"] = t["precio_m2"] * t["sup_propia_m2"] * (1 - p["gastos_venta_pct"])
    df["costo_obra"] = t["costo_m2"] * df["m2_construidos"]
    df["margen_unidad"] = df["ingreso_neto"] - df["costo_obra"]
    df["margen_por_m2_construido"] = df["margen_unidad"] / df["m2_construidos"]
    return df


def margen_cochera(inst: Instancia) -> float:
    p = inst.params
    return p["precio_cochera"] * (1 - p["gastos_venta_pct"]) - p["costo_cochera"]


# ----------------------------------------------------------------------------
# Construcción del modelo
# ----------------------------------------------------------------------------
NOMBRES_RESTRICCIONES = {
    "area": "Superficie construible (m²)",
    "presupuesto": "Presupuesto de obra (USD)",
    "coch_min": "Cocheras mínimas exigidas",
    "coch_max": "Capacidad del subsuelo (cocheras)",
    "familiares": "Mínimo de unidades familiares",
    "mono_max": "Máximo de monoambientes",
    "max_tip": "Máximo de tipologías distintas",
}


def construir(inst: Instancia, y_fijo: dict | None = None, relajar: bool = False,
              x_max: dict | None = None, forzar: list | None = None):
    """Devuelve (prob, x, y, c).

    y_fijo  : si se da, las binarias se reemplazan por constantes (modelo de la
              configuración fija, usado para el análisis post-óptimo).
    relajar : si True, x y c son continuas (relajación LP).
    x_max   : cota superior física alternativa para x (modelo estocástico).
    """
    T, tip, p = inst.T, inst.tipologias, inst.params
    co = coeficientes(inst)
    idx = {t: i for i, t in enumerate(T)}
    cat = "Continuous" if relajar else "Integer"

    prob = pulp.LpProblem("mix_unidades", pulp.LpMaximize)
    x = {t: pulp.LpVariable(f"x_{idx[t]}", lowBound=0, cat=cat) for t in T}
    c = pulp.LpVariable("c", lowBound=0, cat=cat)
    if y_fijo is None:
        y = {t: pulp.LpVariable(f"y_{idx[t]}", cat="Binary") for t in T}
    else:
        y = {t: int(round(y_fijo[t])) for t in T}

    fijos = p["costo_terreno"] + p["costos_fijos_proyecto"]
    prob += (pulp.lpSum(co.at[t, "margen_unidad"] * x[t] for t in T)
             + margen_cochera(inst) * c
             - pulp.lpSum(tip.at[t, "costo_fijo_diseno"] * y[t] for t in T)
             - fijos), "ganancia"

    R = [t for t in T if tip.at[t, "categoria"] != "comercial"]
    F = [t for t in T if tip.at[t, "categoria"] == "familiar"]
    M = [t for t in T if tip.at[t, "categoria"] == "mono"]

    prob += pulp.lpSum(co.at[t, "m2_construidos"] * x[t] for t in T) <= p["sup_construible_max"], "area"
    if y_fijo is None:
        prob += (pulp.lpSum(co.at[t, "costo_obra"] * x[t] for t in T) + p["costo_cochera"] * c
                 + pulp.lpSum(tip.at[t, "costo_fijo_diseno"] * y[t] for t in T)
                 <= p["presupuesto_obra"]), "presupuesto"
    else:
        f_y = sum(tip.at[t, "costo_fijo_diseno"] * y[t] for t in T)
        prob += (pulp.lpSum(co.at[t, "costo_obra"] * x[t] for t in T) + p["costo_cochera"] * c
                 <= p["presupuesto_obra"] - f_y), "presupuesto"
    prob += c >= pulp.lpSum(tip.at[t, "cocheras_req"] * x[t] for t in T), "coch_min"
    prob += c <= p["cocheras_max"], "coch_max"
    if F:
        prob += (pulp.lpSum(x[t] for t in F)
                 >= p["pct_min_familiares"] * pulp.lpSum(x[t] for t in R)), "familiares"
    if M:
        prob += (pulp.lpSum(x[t] for t in M)
                 <= p["pct_max_mono"] * pulp.lpSum(x[t] for t in R)), "mono_max"
    if y_fijo is None:
        prob += pulp.lpSum(y.values()) <= p["max_tipologias"], "max_tip"
    for t in T:
        i = idx[t]
        ub = tip.at[t, "demanda_max"] if x_max is None else x_max[t]
        prob += x[t] <= ub * y[t], f"dem_{i}"
        prob += x[t] >= tip.at[t, "lote_min"] * y[t], f"lote_{i}"
    for t in (forzar or []):
        prob += y[t] == 1, f"forzar_{idx[t]}"
    return prob, x, y, c


# ----------------------------------------------------------------------------
# Resolución
# ----------------------------------------------------------------------------
@dataclass
class Resultado:
    estado: str
    z: float | None
    x: dict = field(default_factory=dict)
    y: dict = field(default_factory=dict)
    c: float = 0.0
    tiempo: float = 0.0
    inst: Instancia | None = None

    @property
    def optimo(self) -> bool:
        return self.estado == "Optimal"

    # ---- tablas para el usuario -------------------------------------------
    def tabla_mix(self) -> pd.DataFrame:
        co, tip = coeficientes(self.inst), self.inst.tipologias
        filas = []
        for t in self.inst.T:
            n = self.x.get(t, 0)
            filas.append({
                "Tipología": t, "Unidades": n,
                "m² vendibles": n * tip.at[t, "sup_propia_m2"],
                "m² construidos": n * co.at[t, "m2_construidos"],
                "Ingreso neto (USD)": n * co.at[t, "ingreso_neto"],
                "Costo de obra (USD)": n * co.at[t, "costo_obra"],
                "Margen (USD)": n * co.at[t, "margen_unidad"],
                "Demanda máx.": tip.at[t, "demanda_max"],
            })
        p = self.inst.params
        filas.append({
            "Tipología": "Cocheras", "Unidades": self.c, "m² vendibles": 0, "m² construidos": 0,
            "Ingreso neto (USD)": self.c * p["precio_cochera"] * (1 - p["gastos_venta_pct"]),
            "Costo de obra (USD)": self.c * p["costo_cochera"],
            "Margen (USD)": self.c * margen_cochera(self.inst), "Demanda máx.": p["cocheras_max"],
        })
        return pd.DataFrame(filas)

    def kpis(self) -> dict:
        p, tip = self.inst.params, self.inst.tipologias
        m = self.tabla_mix()
        ventas_brutas = (sum(self.x[t] * tip.at[t, "precio_m2"] * tip.at[t, "sup_propia_m2"] for t in self.inst.T)
                         + self.c * p["precio_cochera"])
        gastos_venta = ventas_brutas * p["gastos_venta_pct"]
        obra = m["Costo de obra (USD)"].sum()
        diseno = sum(tip.at[t, "costo_fijo_diseno"] * self.y[t] for t in self.inst.T)
        inversion = obra + diseno + p["costo_terreno"] + p["costos_fijos_proyecto"]
        viviendas = sum(self.x[t] for t in self.inst.T if tip.at[t, "categoria"] != "comercial")
        return {
            "ganancia": self.z,
            "ventas_brutas": ventas_brutas,
            "gastos_venta": gastos_venta,
            "costo_obra": obra,
            "costo_diseno": diseno,
            "inversion_total": inversion,
            "margen_sobre_ventas": self.z / ventas_brutas if ventas_brutas else 0,
            "roi": self.z / (inversion + gastos_venta) if inversion else 0,
            "unidades_vivienda": viviendas,
            "m2_construidos": m["m² construidos"].sum(),
            "m2_vendibles": m["m² vendibles"].sum(),
            "uso_area": m["m² construidos"].sum() / p["sup_construible_max"],
            "uso_presupuesto": (obra + diseno) / p["presupuesto_obra"],
        }

    def tabla_restricciones(self) -> pd.DataFrame:
        """Actividad, límite y holgura de cada restricción en la solución entera."""
        inst, tip, p = self.inst, self.inst.tipologias, self.inst.params
        co = coeficientes(inst)
        X, Y, C, T = self.x, self.y, self.c, inst.T
        R = [t for t in T if tip.at[t, "categoria"] != "comercial"]
        F = [t for t in T if tip.at[t, "categoria"] == "familiar"]
        M = [t for t in T if tip.at[t, "categoria"] == "mono"]
        viv = sum(X[t] for t in R)
        filas = [
            ("Superficie construible (m²)", sum(co.at[t, "m2_construidos"] * X[t] for t in T), "≤", p["sup_construible_max"]),
            ("Presupuesto de obra (USD)", sum(co.at[t, "costo_obra"] * X[t] for t in T) + p["costo_cochera"] * C
             + sum(tip.at[t, "costo_fijo_diseno"] * Y[t] for t in T), "≤", p["presupuesto_obra"]),
            ("Cocheras ≥ exigidas", C, "≥", sum(tip.at[t, "cocheras_req"] * X[t] for t in T)),
            ("Capacidad del subsuelo", C, "≤", p["cocheras_max"]),
        ]
        if F:
            filas.append(("Unidades familiares", sum(X[t] for t in F), "≥", p["pct_min_familiares"] * viv))
        if M:
            filas.append(("Monoambientes", sum(X[t] for t in M), "≤", p["pct_max_mono"] * viv))
        filas.append(("Tipologías distintas", sum(Y.values()), "≤", p["max_tipologias"]))
        for t in T:
            filas.append((f"Demanda {t}", X[t], "≤", tip.at[t, "demanda_max"] * Y[t]))
        df = pd.DataFrame(filas, columns=["Restricción", "Uso", "Sentido", "Límite"])
        df["Holgura"] = (df["Límite"] - df["Uso"]).where(df["Sentido"] == "≤", df["Uso"] - df["Límite"])
        df["Activa"] = df["Holgura"].abs() < 1e-6
        return df


def resolver(inst: Instancia, y_fijo: dict | None = None, relajar: bool = False,
             tiempo: float | None = 60, forzar: list | None = None) -> Resultado:
    prob, x, y, c = construir(inst, y_fijo=y_fijo, relajar=relajar, forzar=forzar)
    prob.solve(solver_disponible(tiempo=tiempo))
    estado = pulp.LpStatus[prob.status]
    if estado != "Optimal":
        return Resultado(estado, None, inst=inst)
    val = (lambda v: v.value()) if relajar else (lambda v: int(round(v.value())))
    xs = {t: val(x[t]) for t in inst.T}
    ys = {t: (int(round(y[t].value())) if y_fijo is None else int(y[t])) for t in inst.T}
    return Resultado(estado, pulp.value(prob.objective), xs, ys, val(c),
                     getattr(prob, "solutionTime", 0.0), inst)


# ----------------------------------------------------------------------------
# Análisis post-óptimo: LP de la configuración óptima
# ----------------------------------------------------------------------------
def sensibilidad_lp(inst: Instancia, y_fijo: dict) -> dict:
    """Fija las binarias del óptimo entero y resuelve la relajación LP de las cantidades.

    Sobre ese LP el análisis post-óptimo clásico es válido: precios sombra,
    costos reducidos y rangos de RHS / coeficientes (vía HiGHS getRanging).
    """
    import highspy

    prob, x, y, c = construir(inst, y_fijo=y_fijo, relajar=True)
    with tempfile.TemporaryDirectory() as d:
        ruta = os.path.join(d, "lp.mps")
        prob.writeMPS(ruta)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.readModel(ruta)
        # PuLP deja el sentido "Maximize" sólo como comentario en el MPS:
        # se lo indicamos explícitamente a HiGHS.
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        h.run()
        sol = h.getSolution()
        lp = h.getLp()
        _, rng = h.getRanging()
        signo = 1.0
        # Valores de la solución LP, para devolverlos al modelo PuLP
        valores = dict(zip(lp.col_names_, sol.col_value))

        col_names = list(lp.col_names_)
        row_names = list(lp.row_names_)
        nombres_x = {f"x_{i}": t for i, t in enumerate(inst.T)}
        nombres_x["c"] = "Cocheras"
        filas_v = []
        for j, n in enumerate(col_names):
            filas_v.append({
                "Variable": nombres_x.get(n, n),
                "Valor LP": sol.col_value[j],
                "Coef. funcional": signo * lp.col_cost_[j],
                "Costo reducido": signo * sol.col_dual[j],
                "Coef. mín. (rango)": _rango_coef(signo, rng.col_cost_dn.value_[j], rng.col_cost_up.value_[j])[0],
                "Coef. máx. (rango)": _rango_coef(signo, rng.col_cost_dn.value_[j], rng.col_cost_up.value_[j])[1],
            })
        desc = dict(NOMBRES_RESTRICCIONES)
        for i, t in enumerate(inst.T):
            desc[f"dem_{i}"] = f"Demanda {t}"
            desc[f"lote_{i}"] = f"Lote mínimo {t}"
        filas_r = []
        for i, n in enumerate(row_names):
            act = sol.row_value[i]
            lo, up = lp.row_lower_[i], lp.row_upper_[i]
            rhs = up if up < 1e30 else lo
            filas_r.append({
                "Restricción": desc.get(n, n),
                "id": n,
                "Actividad": act,
                "RHS": rhs,
                "Holgura": (up - act) if up < 1e30 else (act - lo),
                "Precio sombra": signo * sol.row_dual[i],
                "RHS mín. (rango)": _limpiar(rng.row_bound_dn.value_[i]),
                "RHS máx. (rango)": _limpiar(rng.row_bound_up.value_[i]),
            })
    vars_df = pd.DataFrame(filas_v)
    rows_df = pd.DataFrame(filas_r)
    # Precio sombra en unidades de "ganancia por unidad de RHS" (signo económico)
    rows_df.loc[rows_df["Holgura"].abs() > 1e-7, "Precio sombra"] = 0.0
    for v in prob.variables():
        v.varValue = valores.get(v.name, 0.0)
    return {"z_lp": pulp.value(prob.objective), "variables": vars_df, "restricciones": rows_df,
            "x_lp": {t: x[t].varValue for t in inst.T}, "c_lp": c.varValue}


def costo_de_incluir(inst: Instancia, base: Resultado) -> dict:
    """Para cada tipología descartada: cuánto baja la ganancia óptima si se obliga a incluirla
    (con su lote mínimo), re-optimizando el MILP. Es el costo de oportunidad entero."""
    out = {}
    for t in inst.T:
        if base.y[t] == 0:
            r = resolver(inst, forzar=[t])
            out[t] = (base.z - r.z) if r.optimo else None
    return out


def verificar_precio_sombra(inst: Instancia, y_fijo: dict, param: str, delta: float = 1.0) -> float:
    """Valor marginal empírico de un parámetro del proyecto en el LP de configuración fija:
    (Z_LP(param + delta) − Z_LP(param)) / delta. Sirve para validar los duales."""
    base = sensibilidad_lp(inst, y_fijo)["z_lp"]
    otra = inst.copia()
    otra.params[param] = otra.params[param] + delta
    return (sensibilidad_lp(otra, y_fijo)["z_lp"] - base) / delta


def _limpiar(v):
    if v is None or abs(v) >= 1e29 or (isinstance(v, float) and math.isinf(v)):
        return float("inf") if (v or 0) > 0 else float("-inf")
    return v


def _rango_coef(signo, dn, up):
    dn, up = _limpiar(dn), _limpiar(up)
    if signo > 0:
        return dn, up
    a, b = -up, -dn
    return a, b

"""Análisis de sensibilidad (paramétrico, tornado, punto de equilibrio) y robustez
(simulación Monte Carlo y programación estocástica en dos etapas con CVaR)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from .data import Instancia
from .model import (Resultado, coeficientes, construir, margen_cochera, resolver,
                    solver_disponible)


# ============================================================================
# Modificadores de la instancia (ceteris paribus)
# ============================================================================
def mod_param(nombre):
    def f(inst: Instancia, v):
        inst.params[nombre] = v
    f.__name__ = nombre
    return f


def mod_mult_precios(inst: Instancia, m):
    inst.tipologias["precio_m2"] *= m
    inst.params["precio_cochera"] *= m


def mod_mult_costos(inst: Instancia, m):
    inst.tipologias["costo_m2"] *= m
    inst.params["costo_cochera"] *= m


def mod_mult_demanda(inst: Instancia, m):
    inst.tipologias["demanda_max"] = np.floor(inst.tipologias["demanda_max"] * m + 1e-9)


def mod_precio_tipologia(tipologia):
    def f(inst: Instancia, v):
        inst.tipologias.loc[tipologia, "precio_m2"] = v
    return f


def mod_demanda_tipologia(tipologia):
    def f(inst: Instancia, v):
        inst.tipologias.loc[tipologia, "demanda_max"] = v
    return f


# ============================================================================
# Barrido paramétrico
# ============================================================================
def barrido(inst: Instancia, modificador, valores) -> pd.DataFrame:
    """Re-resuelve el MILP para cada valor del parámetro (todo lo demás constante)."""
    filas = []
    for v in valores:
        otra = inst.copia()
        modificador(otra, v)
        r = resolver(otra)
        fila = {"valor": v, "estado": r.estado, "ganancia": r.z}
        if r.optimo:
            fila.update({f"x[{t}]": r.x[t] for t in inst.T})
            fila["cocheras"] = r.c
            fila["mix"] = " / ".join(f"{r.x[t]}" for t in inst.T) + f" | {r.c}c"
        filas.append(fila)
    df = pd.DataFrame(filas)
    if "mix" in df:
        df["cambia_mix"] = df["mix"].ne(df["mix"].shift()) & df.index.to_series().gt(0)
    return df


# ============================================================================
# Diagrama tornado
# ============================================================================
FACTORES_TORNADO = [
    ("Precios de venta", mod_mult_precios, "mult"),
    ("Costo de construcción", mod_mult_costos, "mult"),
    ("Superficie construible", "sup_construible_max", "param"),
    ("Presupuesto de obra", "presupuesto_obra", "param"),
    ("Demanda (todas)", mod_mult_demanda, "mult"),
    ("Gastos de venta", "gastos_venta_pct", "param"),
    ("Costo del terreno", "costo_terreno", "param"),
    ("% mínimo familiares", "pct_min_familiares", "param"),
]


def tornado(inst: Instancia, variacion: float = 0.10) -> pd.DataFrame:
    base = resolver(inst).z
    filas = []
    for nombre, mod, tipo in FACTORES_TORNADO:
        zs = []
        for s in (-1, 1):
            otra = inst.copia()
            if tipo == "mult":
                mod(otra, 1 + s * variacion)
            else:
                otra.params[mod] = inst.params[mod] * (1 + s * variacion)
            r = resolver(otra)
            zs.append(r.z if r.optimo else np.nan)
        filas.append({"factor": nombre, "z_bajo": zs[0], "z_alto": zs[1],
                      "delta_bajo": zs[0] - base, "delta_alto": zs[1] - base,
                      "rango": abs(zs[1] - zs[0])})
    return pd.DataFrame(filas).sort_values("rango", ascending=True).reset_index(drop=True)


# ============================================================================
# Punto de equilibrio
# ============================================================================
def punto_equilibrio(inst: Instancia, modificador, lo: float, hi: float, tol: float = 1e-4) -> float | None:
    """Valor del multiplicador en que la ganancia óptima se hace cero (bisección)."""
    def z(m):
        o = inst.copia()
        modificador(o, m)
        r = resolver(o)
        return r.z if r.optimo else -math.inf

    zlo, zhi = z(lo), z(hi)
    if np.sign(zlo) == np.sign(zhi):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        zm = z(mid)
        if np.sign(zm) == np.sign(zlo):
            lo, zlo = mid, zm
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


# ============================================================================
# Robustez: escenarios
# ============================================================================
@dataclass
class ConfigEscenarios:
    n: int = 1000
    vol_mercado: float = 0.08      # desvío del factor de mercado en precios
    elasticidad_demanda: float = 2.0  # cuánto se mueve la demanda ante el factor de mercado
    vol_demanda: float = 0.20      # ruido idiosincrático de demanda por tipología
    sesgo_costo: float = 0.03      # sobrecosto esperado de obra
    vol_costo: float = 0.06        # desvío del costo de obra
    semilla: int = 2026


def generar_escenarios(inst: Instancia, cfg: ConfigEscenarios) -> dict:
    rng = np.random.default_rng(cfg.semilla)
    nT = len(inst.T)
    M = rng.normal(0, cfg.vol_mercado, size=cfg.n)
    precio = 1 + M[:, None] + rng.normal(0, 0.02, size=(cfg.n, nT))
    demanda = np.maximum(0, 1 + cfg.elasticidad_demanda * M[:, None]
                         + rng.normal(0, cfg.vol_demanda, size=(cfg.n, nT)))
    costo = 1 + rng.normal(cfg.sesgo_costo, cfg.vol_costo, size=cfg.n)
    D = inst.tipologias["demanda_max"].to_numpy()
    return {"mercado": M, "precio": precio, "demanda": demanda * D, "costo": costo,
            "precio_cochera": 1 + M}


def ganancia_en_escenarios(inst: Instancia, x: dict, y: dict, c: float, esc: dict) -> np.ndarray:
    """Ganancia realizada de un plan fijo (x, y, c) en cada escenario.
    Las unidades que el mercado no absorbe se liquidan con descuento."""
    tip, p = inst.tipologias, inst.params
    co = coeficientes(inst)
    X = np.array([x[t] for t in inst.T], dtype=float)
    vend = np.minimum(X[None, :], esc["demanda"])
    no_vend = X[None, :] - vend
    ing_unit = (tip["precio_m2"] * tip["sup_propia_m2"]).to_numpy() * (1 - p["gastos_venta_pct"])
    ingresos = ((vend + (1 - p["descuento_liquidacion"]) * no_vend) * ing_unit[None, :] * esc["precio"]).sum(1)
    ingresos += c * p["precio_cochera"] * (1 - p["gastos_venta_pct"]) * esc["precio_cochera"]
    costos = esc["costo"] * ((co["costo_obra"].to_numpy() * X).sum() + p["costo_cochera"] * c)
    fijos = sum(tip.at[t, "costo_fijo_diseno"] * y[t] for t in inst.T) + p["costo_terreno"] + p["costos_fijos_proyecto"]
    return ingresos - costos - fijos


def metricas_riesgo(g: np.ndarray, alfa: float = 0.10) -> dict:
    q = np.quantile(g, alfa)
    return {"media": g.mean(), "desvio": g.std(), "p05": np.quantile(g, 0.05), "p10": q,
            "p50": np.median(g), "p95": np.quantile(g, 0.95),
            "cvar10": g[g <= q].mean(), "prob_perdida": (g < 0).mean()}


# ============================================================================
# Programación estocástica en dos etapas (media − CVaR)
# ============================================================================
def resolver_estocastico(inst: Instancia, esc: dict, lam: float = 0.0, alfa: float = 0.10,
                         holgura_demanda: float = 1.5, tiempo: float = 120) -> Resultado:
    """1ª etapa: x, y, c (antes de conocer el mercado).
    2ª etapa: unidades vendidas v_ts ≤ min(x_t, D_ts); el resto se liquida.
    Objetivo: (1−λ)·E[G] + λ·CVaR_α[G]."""
    tip, p = inst.tipologias, inst.params
    co = coeficientes(inst)
    T = inst.T
    S = len(esc["costo"])
    # Las viviendas pueden superar la demanda esperada (se liquida el excedente);
    # los locales quedan acotados físicamente por el frente en planta baja.
    x_max = {t: (tip.at[t, "demanda_max"] if tip.at[t, "categoria"] == "comercial"
                 else math.ceil(holgura_demanda * tip.at[t, "demanda_max"])) for t in T}
    prob, x, y, c = construir(inst, x_max=x_max)

    ing_unit = {t: tip.at[t, "precio_m2"] * tip.at[t, "sup_propia_m2"] * (1 - p["gastos_venta_pct"]) for t in T}
    d = p["descuento_liquidacion"]
    v = {(t, s): pulp.LpVariable(f"v_{i}_{s}", lowBound=0) for i, t in enumerate(T) for s in range(S)}
    G = {}
    fijos = pulp.lpSum(tip.at[t, "costo_fijo_diseno"] * y[t] for t in T) + p["costo_terreno"] + p["costos_fijos_proyecto"]
    for s in range(S):
        for i, t in enumerate(T):
            prob += v[t, s] <= x[t], f"vx_{i}_{s}"
            prob += v[t, s] <= float(esc["demanda"][s, i]), f"vd_{i}_{s}"
        ingresos = pulp.lpSum(ing_unit[t] * float(esc["precio"][s, i]) * (d * v[t, s] + (1 - d) * x[t])
                              for i, t in enumerate(T))
        ingresos += c * p["precio_cochera"] * (1 - p["gastos_venta_pct"]) * float(esc["precio_cochera"][s])
        costos = float(esc["costo"][s]) * (pulp.lpSum(co.at[t, "costo_obra"] * x[t] for t in T) + p["costo_cochera"] * c)
        G[s] = ingresos - costos - fijos
    media = (1.0 / S) * pulp.lpSum(G.values())
    if lam > 0:
        eta = pulp.LpVariable("eta")
        u = {s: pulp.LpVariable(f"u_{s}", lowBound=0) for s in range(S)}
        for s in range(S):
            prob += u[s] >= eta - G[s], f"cvar_{s}"
        cvar = eta - (1.0 / (alfa * S)) * pulp.lpSum(u.values())
        prob.setObjective((1 - lam) * media + lam * cvar)
    else:
        prob.setObjective(media)
    prob.solve(solver_disponible(tiempo=tiempo))
    estado = pulp.LpStatus[prob.status]
    if estado != "Optimal":
        return Resultado(estado, None, inst=inst)
    return Resultado(estado, pulp.value(prob.objective),
                     {t: int(round(x[t].value())) for t in T},
                     {t: int(round(y[t].value())) for t in T},
                     int(round(c.value())), 0.0, inst)


def esperar_y_ver(inst: Instancia, esc: dict, n: int = 60) -> float:
    """WS: ganancia media si se conociera el escenario antes de decidir (información perfecta)."""
    zs = []
    for s in range(n):
        o = inst.copia()
        o.tipologias["precio_m2"] = o.tipologias["precio_m2"] * esc["precio"][s]
        o.tipologias["demanda_max"] = np.floor(esc["demanda"][s] + 1e-9)
        o.tipologias["lote_min"] = np.minimum(o.tipologias["lote_min"], o.tipologias["demanda_max"])
        o.tipologias["costo_m2"] = o.tipologias["costo_m2"] * esc["costo"][s]
        o.params["costo_cochera"] *= esc["costo"][s]
        o.params["precio_cochera"] *= esc["precio_cochera"][s]
        r = resolver(o)
        zs.append(r.z if r.optimo else -(o.params["costo_terreno"] + o.params["costos_fijos_proyecto"]))
    return float(np.mean(zs))


def sub_escenarios(esc: dict, idx) -> dict:
    return {k: v[idx] for k, v in esc.items()}

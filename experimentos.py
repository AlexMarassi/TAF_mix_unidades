"""Reproduce todos los resultados del informe.

Uso:  python experimentos.py          (escribe outputs/resultados.json, CSVs y figuras PNG)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core import analysis as A  # noqa: E402
from core import data as D  # noqa: E402
from core import model as M  # noqa: E402

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)


def f(v):
    return None if v is None else float(v)


def main():
    res = {}
    # ------------------------------------------------------------ datos
    (DATA / "ejemplo_desarrollo.xlsx").write_bytes(D.a_excel(D.ejemplo_params(), D.ejemplo_tipologias()))
    D.ejemplo_tipologias().to_csv(DATA / "tipologias_ejemplo.csv", index=False)
    inst = D.cargar_excel(DATA / "ejemplo_desarrollo.xlsx")           # se usa la ruta real de carga
    co = M.coeficientes(inst)
    co.to_csv(OUT / "coeficientes.csv")
    res["coeficientes"] = co.round(2).reset_index().to_dict("records")
    res["margen_cochera"] = M.margen_cochera(inst)

    # ------------------------------------------------------------ óptimo
    t0 = time.perf_counter()
    r = M.resolver(inst)
    res["tiempo_milp_s"] = time.perf_counter() - t0
    rel = M.resolver(inst, relajar=True)
    res["base"] = {"z": r.z, "x": r.x, "y": r.y, "c": r.c, "kpis": {k: f(v) for k, v in r.kpis().items()},
                   "z_relajacion": rel.z, "x_relajacion": rel.x, "c_relajacion": rel.c,
                   "gap_integralidad": (rel.z - r.z) / r.z}
    r.tabla_mix().to_csv(OUT / "mix_optimo.csv", index=False)
    r.tabla_restricciones().to_csv(OUT / "restricciones.csv", index=False)
    res["restricciones"] = r.tabla_restricciones().round(2).to_dict("records")

    # ------------------------------------------------------------ post-óptimo LP
    s = M.sensibilidad_lp(inst, r.y)
    s["restricciones"].to_csv(OUT / "precios_sombra.csv", index=False)
    s["variables"].to_csv(OUT / "costos_reducidos.csv", index=False)
    res["lp_fijo"] = {"z": s["z_lp"], "x": s["x_lp"], "c": s["c_lp"],
                      "restricciones": s["restricciones"].replace([np.inf, -np.inf], None).round(4).to_dict("records"),
                      "variables": s["variables"].replace([np.inf, -np.inf], None).round(4).to_dict("records")}
    res["verificacion_duales"] = {
        "area_numerico": M.verificar_precio_sombra(inst, r.y, "sup_construible_max", 1.0),
        "presupuesto_numerico": M.verificar_precio_sombra(inst, r.y, "presupuesto_obra", 1.0),
    }
    # valor marginal en el MILP (saltos discretos)
    marg = []
    for nombre, clave, deltas in [("Superficie", "sup_construible_max", [50, 100, 200, 400]),
                                  ("Presupuesto", "presupuesto_obra", [50_000, 100_000, 200_000, 400_000])]:
        for d in deltas:
            o = inst.copia(); o.params[clave] += d
            z2 = M.resolver(o).z
            marg.append({"recurso": nombre, "delta": d, "dZ": z2 - r.z, "dZ_por_unidad": (z2 - r.z) / d})
    res["marginal_milp"] = marg
    # combinado: más superficie Y más presupuesto en la proporción del costo medio
    combo = []
    for dS in [100, 200, 400]:
        o = inst.copia(); o.params["sup_construible_max"] += dS; o.params["presupuesto_obra"] += dS * 1450
        combo.append({"dS": dS, "dB": dS * 1450, "dZ": M.resolver(o).z - r.z})
    res["marginal_combinado"] = combo

    # ------------------------------------------------------------ paramétricos
    barridos = {
        "superficie": (A.mod_param("sup_construible_max"), np.arange(2400, 4401, 100)),
        "presupuesto": (A.mod_param("presupuesto_obra"), np.arange(3_400_000, 6_000_001, 100_000)),
        "mult_precios": (A.mod_mult_precios, np.round(np.arange(0.80, 1.201, 0.02), 2)),
        "mult_costos": (A.mod_mult_costos, np.round(np.arange(0.85, 1.251, 0.02), 2)),
        "precio_mono": (A.mod_precio_tipologia("Monoambiente"), np.arange(2900, 3501, 25)),
        "demanda_3amb": (A.mod_demanda_tipologia("3 ambientes"), np.arange(6, 31, 1)),
        "precio_4amb": (A.mod_precio_tipologia("4 ambientes"), np.arange(2600, 3101, 25)),
    }
    res["barridos"] = {}
    for nombre, (mod, vals) in barridos.items():
        b = A.barrido(inst, mod, vals)
        b.to_csv(OUT / f"barrido_{nombre}.csv", index=False)
        res["barridos"][nombre] = b.replace({np.nan: None}).to_dict("records")

    # ------------------------------------------------------------ tornado + equilibrio
    tor = A.tornado(inst, 0.10)
    tor.to_csv(OUT / "tornado.csv", index=False)
    res["tornado"] = tor.to_dict("records")
    res["equilibrio"] = {"mult_precios": A.punto_equilibrio(inst, A.mod_mult_precios, 0.5, 1.0),
                         "mult_costos": A.punto_equilibrio(inst, A.mod_mult_costos, 1.0, 2.0)}

    # ------------------------------------------------------------ robustez
    cfg = A.ConfigEscenarios(n=2000, semilla=2026)
    ev = A.generar_escenarios(inst, cfg)
    rob = {"config": cfg.__dict__}
    g_det = A.ganancia_en_escenarios(inst, r.x, r.y, r.c, ev)
    rob["det"] = {"plan": {**r.x, "cocheras": r.c}, "metricas": A.metricas_riesgo(g_det)}
    planes = {}
    for lam in (0.0, 0.5):
        opt = A.generar_escenarios(inst, A.ConfigEscenarios(n=300, semilla=7))
        t0 = time.perf_counter()
        st = A.resolver_estocastico(inst, opt, lam=lam)
        dt = time.perf_counter() - t0
        g = A.ganancia_en_escenarios(inst, st.x, st.y, st.c, ev)
        planes[lam] = g
        rob[f"sto_lam{lam}"] = {"plan": {**st.x, "cocheras": st.c}, "metricas": A.metricas_riesgo(g),
                                "z_en_muestra": st.z, "tiempo_s": dt}
    rob["ws"] = A.esperar_y_ver(inst, ev, n=300)
    rob["vss"] = rob["sto_lam0.0"]["metricas"]["media"] - rob["det"]["metricas"]["media"]
    rob["evpi"] = rob["ws"] - rob["sto_lam0.0"]["metricas"]["media"]
    # estabilidad del SAA: 5 réplicas con semillas distintas
    rep = []
    for sem in range(7, 17):
        opt = A.generar_escenarios(inst, A.ConfigEscenarios(n=100, semilla=sem))
        st = A.resolver_estocastico(inst, opt, lam=0.0)
        g = A.ganancia_en_escenarios(inst, st.x, st.y, st.c, ev)
        rep.append({"semilla": sem, "plan": {**st.x, "cocheras": st.c}, "en_muestra": st.z, "fuera_muestra": g.mean()})
    rob["replicas_saa"] = rep
    res["robustez"] = rob
    pd.DataFrame({"det": g_det, "sto": planes[0.0], "sto_cvar": planes[0.5]}).to_csv(OUT / "simulacion.csv", index=False)
    # histograma resumido para el informe (bins comunes)
    bins = np.arange(-1_600_000, 2_800_001, 200_000)
    hd, _ = np.histogram(g_det, bins); hs, _ = np.histogram(planes[0.0], bins)
    res["histograma"] = [{"desde": int(bins[i]), "hasta": int(bins[i + 1]), "det": int(hd[i]), "sto": int(hs[i])}
                         for i in range(len(hd))]

    (OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    figuras(res, g_det, planes[0.0])
    return res


def figuras(res, g_det, g_sto):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    b = pd.DataFrame(res["barridos"]["superficie"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(b["valor"], b["ganancia"] / 1e3, marker="o", color="#2F6690")
    ax.axvline(3200, ls=":", color="grey"); ax.set_xlabel("Superficie construible (m²)"); ax.set_ylabel("Ganancia (miles USD)")
    ax.set_title("Ganancia óptima vs. superficie construible"); fig.tight_layout(); fig.savefig(OUT / "fig_superficie.png", dpi=150)
    t = pd.DataFrame(res["tornado"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(t["factor"], t["delta_bajo"] / 1e3, color="#9E4770", label="−10%")
    ax.barh(t["factor"], t["delta_alto"] / 1e3, color="#2F6690", label="+10%")
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Δ ganancia (miles USD)"); ax.legend(); ax.set_title("Tornado ±10%")
    fig.tight_layout(); fig.savefig(OUT / "fig_tornado.png", dpi=150)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(g_det / 1e3, bins=60, alpha=0.55, label="Determinístico", color="#9E4770")
    ax.hist(g_sto / 1e3, bins=60, alpha=0.55, label="Estocástico", color="#2F6690")
    ax.axvline(0, ls="--", color="darkred"); ax.set_xlabel("Ganancia realizada (miles USD)"); ax.legend()
    ax.set_title("Distribución de la ganancia en 2000 escenarios"); fig.tight_layout(); fig.savefig(OUT / "fig_robustez.png", dpi=150)


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("base", "verificacion_duales", "equilibrio")}, indent=1, default=float)[:3000])

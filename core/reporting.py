"""Traducción de los resultados del solver a recomendaciones en lenguaje natural
y exportación a Excel."""
from __future__ import annotations

import io

import pandas as pd

from .data import Instancia
from .model import Resultado, costo_de_incluir


def usd(v: float) -> str:
    return f"USD {v:,.0f}".replace(",", ".")


def compacto(v: float) -> str:
    """USD 964 mil / USD 7,84 M: entra en una tarjeta de métrica."""
    a = abs(v)
    signo = "−" if v < 0 else ""
    if a >= 1e6:
        return f"{signo}USD {a / 1e6:.2f} M".replace(".", ",")
    if a >= 1e3:
        return f"{signo}USD {a / 1e3:.0f} mil"
    return f"{signo}USD {a:.0f}"


def pct(v: float, dec: int = 1) -> str:
    return f"{v * 100:.{dec}f}%".replace(".", ",")


def num(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".")


def interpretar(res: Resultado, sens: dict | None) -> list[str]:
    """Mensajes accionables para el desarrollador."""
    msgs = []
    k = res.kpis()
    inst = res.inst
    elegidas = [f"{res.x[t]} × {t}" for t in inst.T if res.x[t] > 0]
    if not elegidas:
        return [f"Con estos datos **no conviene construir nada**: ninguna combinación de unidades cubre sus "
                f"costos dentro de la superficie y el presupuesto disponibles. La pérdida sería solo el costo "
                f"hundido del terreno y los costos fijos ({usd(-k['ganancia'])}). Revisá presupuesto, precios y costos."]
    if k["ganancia"] < 0:
        msgs.append(f"⚠️ Aun con el mejor mix el proyecto **pierde {usd(-k['ganancia'])}**: el mix minimiza la pérdida, "
                    "pero conviene revisar el precio del terreno o los costos antes de avanzar.")
    msgs.append(f"Construir {', '.join(elegidas)} y {res.c} cocheras. Ganancia esperada: "
                f"**{usd(k['ganancia'])}** (margen {pct(k['margen_sobre_ventas'])} sobre ventas, "
                f"ROI {pct(k['roi'])}).")
    descartadas = [t for t in inst.T if res.y[t] == 0]
    if descartadas:
        msgs.append(f"No conviene incluir: {', '.join(descartadas)}.")
    if sens is None:
        return msgs
    r = sens["restricciones"].set_index("id")
    if "area" in r.index and r.at["area", "Precio sombra"] > 1e-6:
        ps = r.at["area", "Precio sombra"]
        msgs.append(f"Cada m² construible adicional vale ≈ **{usd(ps)}** (precio sombra). "
                    f"Pagar más que eso por mayor capacidad constructiva (p. ej. plusvalía o compra de "
                    f"capacidad) no conviene. Válido mientras la superficie esté entre "
                    f"{num(r.at['area', 'RHS mín. (rango)'])} y {num(r.at['area', 'RHS máx. (rango)'])} m².")
    if "presupuesto" in r.index and r.at["presupuesto", "Precio sombra"] > 1e-6:
        ps = r.at["presupuesto", "Precio sombra"]
        msgs.append(f"Cada dólar extra de presupuesto de obra rinde ≈ **{ps:.2f} USD** de ganancia adicional: ".replace(".", ",") +
                    f"financiarse conviene si el costo total del financiamiento es menor a {pct(ps, 0)}.")
    for i, t in enumerate(inst.T):
        rid = f"dem_{i}"
        if rid in r.index and res.y[t] == 1 and r.at[rid, "Precio sombra"] > 1e-6:
            msgs.append(f"La demanda de **{t}** limita el proyecto: una unidad más vendible vale "
                        f"≈ {usd(r.at[rid, 'Precio sombra'])}. Conviene estudiar si el mercado absorbe más.")
    for t, delta in costo_de_incluir(inst, res).items():
        lote = int(inst.tipologias.at[t, "lote_min"])
        if delta is None:
            msgs.append(f"Incluir {t} no es factible con estos datos.")
        else:
            msgs.append(f"Obligarse a incluir {t} (al menos {lote} unidades) bajaría la ganancia en "
                        f"{usd(delta)}: es su costo de oportunidad.")
    return msgs


def a_excel_resultados(res: Resultado, sens: dict | None, extras: dict | None = None) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        k = res.kpis()
        pd.DataFrame(list(k.items()), columns=["indicador", "valor"]).to_excel(w, sheet_name="resumen", index=False)
        res.tabla_mix().to_excel(w, sheet_name="mix", index=False)
        res.tabla_restricciones().to_excel(w, sheet_name="restricciones", index=False)
        if sens:
            sens["restricciones"].drop(columns="id").to_excel(w, sheet_name="precios_sombra", index=False)
            sens["variables"].to_excel(w, sheet_name="costos_reducidos", index=False)
        for nombre, df in (extras or {}).items():
            df.to_excel(w, sheet_name=nombre[:31], index=False)
    return buf.getvalue()

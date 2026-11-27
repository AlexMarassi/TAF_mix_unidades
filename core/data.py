"""Carga, validación y plantilla de datos del problema de mix de unidades.

Formato de entrada (Excel .xlsx con dos hojas, o CSV de tipologías + parámetros):
  - Hoja "proyecto":   columnas  parametro | valor | unidad | descripcion
  - Hoja "tipologias": una fila por tipología de unidad (ver COLUMNAS_TIPOLOGIAS)
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd

# ----------------------------------------------------------------------------
# Esquema
# ----------------------------------------------------------------------------
PARAMETROS = {
    # nombre: (valor por defecto, unidad, descripción)
    "nombre_proyecto": ("Proyecto sin nombre", "-", "Nombre del desarrollo"),
    "sup_construible_max": (3200.0, "m2", "Superficie cubierta máxima construible sobre rasante (código urbanístico)"),
    "presupuesto_obra": (4_600_000.0, "USD", "Capital disponible para obra y diseño (sin terreno)"),
    "cocheras_max": (26.0, "un", "Cocheras que entran en el subsuelo proyectado"),
    "precio_cochera": (30_000.0, "USD/un", "Precio de venta de una cochera"),
    "costo_cochera": (22_000.0, "USD/un", "Costo de construcción de una cochera (excavación, rampa, estructura)"),
    "costo_terreno": (1_300_000.0, "USD", "Costo del terreno (ya adquirido, costo hundido)"),
    "costos_fijos_proyecto": (350_000.0, "USD", "Honorarios, permisos, plusvalía, aprobaciones"),
    "gastos_venta_pct": (0.08, "fracción", "Comisiones, impuestos y marketing sobre el precio de venta"),
    "pct_min_familiares": (0.25, "fracción", "Mínimo de unidades familiares sobre el total de viviendas"),
    "pct_max_mono": (0.35, "fracción", "Máximo de monoambientes sobre el total de viviendas"),
    "max_tipologias": (4.0, "un", "Cantidad máxima de tipologías distintas (estandarización de obra)"),
    "descuento_liquidacion": (0.25, "fracción", "Descuento para liquidar unidades no absorbidas (análisis de robustez)"),
}

COLUMNAS_TIPOLOGIAS = {
    "tipologia": "Nombre de la tipología",
    "categoria": "mono | chica | familiar | comercial",
    "sup_propia_m2": "m2 vendibles por unidad",
    "factor_comun": "m2 comunes por m2 propio (circulaciones, palier, hall)",
    "precio_m2": "Precio de venta USD por m2 vendible",
    "costo_m2": "Costo de construcción USD por m2 construido",
    "demanda_max": "Unidades que el mercado absorbe en el horizonte de venta",
    "lote_min": "Mínimo de unidades si se decide incluir la tipología",
    "costo_fijo_diseno": "Costo fijo USD de incluir la tipología (proyecto, ingeniería)",
    "cocheras_req": "Cocheras exigidas comercialmente por unidad",
}
CATEGORIAS = {"mono", "chica", "familiar", "comercial"}


@dataclass
class Instancia:
    params: dict
    tipologias: pd.DataFrame
    advertencias: list = field(default_factory=list)

    @property
    def T(self):
        return list(self.tipologias.index)

    def copia(self) -> "Instancia":
        return Instancia(dict(self.params), self.tipologias.copy(), list(self.advertencias))


class ErrorDeDatos(ValueError):
    pass


# ----------------------------------------------------------------------------
# Validación
# ----------------------------------------------------------------------------
def _validar(params: dict, tip: pd.DataFrame) -> list[str]:
    errores, adv = [], []
    faltan = [c for c in COLUMNAS_TIPOLOGIAS if c not in tip.columns]
    if faltan:
        raise ErrorDeDatos(f"Faltan columnas en 'tipologias': {', '.join(faltan)}")
    if tip.empty:
        raise ErrorDeDatos("La hoja 'tipologias' no tiene filas.")
    if tip["tipologia"].duplicated().any():
        errores.append("Hay nombres de tipología repetidos.")
    bad = set(tip["categoria"]) - CATEGORIAS
    if bad:
        errores.append(f"Categorías inválidas: {bad}. Usar: {sorted(CATEGORIAS)}")
    num = [c for c in COLUMNAS_TIPOLOGIAS if c not in ("tipologia", "categoria")]
    for c in num:
        if tip[c].isna().any():
            errores.append(f"La columna '{c}' tiene celdas vacías o no numéricas.")
        elif (tip[c] < 0).any():
            errores.append(f"La columna '{c}' tiene valores negativos.")
    if not errores:
        if (tip["sup_propia_m2"] <= 0).any():
            errores.append("sup_propia_m2 debe ser > 0.")
        if (tip["lote_min"] > tip["demanda_max"]).any():
            n = tip.loc[tip["lote_min"] > tip["demanda_max"], "tipologia"].tolist()
            adv.append(f"lote_min > demanda_max en {n}: esas tipologías nunca podrán incluirse.")
        if (tip["precio_m2"] * (1 - params["gastos_venta_pct"]) <
                tip["costo_m2"] * (1 + tip["factor_comun"])).any():
            n = tip.loc[tip["precio_m2"] * (1 - params["gastos_venta_pct"]) <
                        tip["costo_m2"] * (1 + tip["factor_comun"]), "tipologia"].tolist()
            adv.append(f"Tipologías con margen unitario negativo (no convienen): {n}")
    for k in ("gastos_venta_pct", "pct_min_familiares", "pct_max_mono", "descuento_liquidacion"):
        if not 0 <= params[k] <= 1:
            errores.append(f"'{k}' debe estar entre 0 y 1 (es {params[k]}).")
    if params["pct_min_familiares"] > 0 and not (tip["categoria"] == "familiar").any():
        errores.append("pct_min_familiares > 0 pero no hay tipologías 'familiar'.")
    for k in ("sup_construible_max", "presupuesto_obra"):
        if params[k] <= 0:
            errores.append(f"'{k}' debe ser positivo.")
    if errores:
        raise ErrorDeDatos("\n".join(errores))
    return adv


def _params_desde_df(df: pd.DataFrame) -> dict:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"parametro", "valor"} <= set(df.columns):
        raise ErrorDeDatos("La hoja 'proyecto' debe tener columnas 'parametro' y 'valor'.")
    dado = {str(r.parametro).strip(): r.valor for r in df.itertuples()}
    params = {}
    for k, (defecto, _, _) in PARAMETROS.items():
        v = dado.get(k, defecto)
        if k == "nombre_proyecto":
            params[k] = str(v)
        else:
            try:
                params[k] = float(v)
            except (TypeError, ValueError):
                raise ErrorDeDatos(f"El parámetro '{k}' no es numérico: {v!r}")
    return params


def construir_instancia(params: dict, tipologias: pd.DataFrame) -> Instancia:
    tip = tipologias.copy()
    tip.columns = [str(c).strip().lower() for c in tip.columns]
    if "tipologia" in tip:
        tip["tipologia"] = tip["tipologia"].astype(str).str.strip()
    if "categoria" in tip:
        tip["categoria"] = tip["categoria"].astype(str).str.strip().str.lower()
    for c in COLUMNAS_TIPOLOGIAS:
        if c not in ("tipologia", "categoria") and c in tip:
            tip[c] = pd.to_numeric(tip[c], errors="coerce").astype(float)
    p = {k: params.get(k, PARAMETROS[k][0]) for k in PARAMETROS}
    adv = _validar(p, tip)
    tip = tip[list(COLUMNAS_TIPOLOGIAS)].set_index("tipologia")
    return Instancia(p, tip, adv)


def cargar_excel(fuente) -> Instancia:
    try:
        hojas = pd.read_excel(fuente, sheet_name=None)
    except Exception as e:  # noqa: BLE001
        raise ErrorDeDatos(f"No se pudo leer el Excel: {e}")
    hojas = {k.strip().lower(): v for k, v in hojas.items()}
    if "tipologias" not in hojas:
        raise ErrorDeDatos("El Excel debe tener una hoja llamada 'tipologias'.")
    params = _params_desde_df(hojas["proyecto"]) if "proyecto" in hojas else \
        {k: v[0] for k, v in PARAMETROS.items()}
    return construir_instancia(params, hojas["tipologias"])


def cargar_csv(fuente_tipologias, params: dict | None = None) -> Instancia:
    tip = pd.read_csv(fuente_tipologias)
    return construir_instancia(params or {k: v[0] for k, v in PARAMETROS.items()}, tip)


# ----------------------------------------------------------------------------
# Instancia de ejemplo (valores de referencia CABA, 2026) y plantilla
# ----------------------------------------------------------------------------
def ejemplo_tipologias() -> pd.DataFrame:
    return pd.DataFrame([
        # tipologia, cat, m2, comun, precio, costo, dem, lote, fijo, coch
        ["Monoambiente", "mono", 38, 0.22, 3050, 1500, 24, 4, 15000, 0.0],
        ["2 ambientes", "chica", 50, 0.22, 2950, 1420, 30, 4, 15000, 0.0],
        ["3 ambientes", "familiar", 72, 0.22, 2850, 1350, 14, 4, 15000, 0.5],
        ["4 ambientes", "familiar", 95, 0.22, 2750, 1300, 6, 2, 20000, 1.0],
        ["Local PB", "comercial", 80, 0.05, 2600, 1100, 2, 1, 10000, 0.0],
    ], columns=list(COLUMNAS_TIPOLOGIAS))


def ejemplo_params() -> dict:
    p = {k: v[0] for k, v in PARAMETROS.items()}
    p["nombre_proyecto"] = "Edificio de ejemplo – Villa Crespo (CABA)"
    return p


def ejemplo() -> Instancia:
    return construir_instancia(ejemplo_params(), ejemplo_tipologias())


def a_excel(inst_params: dict, tipologias: pd.DataFrame) -> bytes:
    """Serializa una instancia al formato de entrada (sirve de plantilla)."""
    buf = io.BytesIO()
    filas = [[k, inst_params.get(k, v[0]), v[1], v[2]] for k, v in PARAMETROS.items()]
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame(filas, columns=["parametro", "valor", "unidad", "descripcion"]).to_excel(
            w, sheet_name="proyecto", index=False)
        t = tipologias.reset_index() if tipologias.index.name == "tipologia" else tipologias
        t.to_excel(w, sheet_name="tipologias", index=False)
        pd.DataFrame(list(COLUMNAS_TIPOLOGIAS.items()), columns=["columna", "significado"]).to_excel(
            w, sheet_name="ayuda", index=False)
    return buf.getvalue()

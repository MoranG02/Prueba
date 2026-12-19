# -*- coding: utf-8 -*-
"""
Simulador de planta de metanol (CO2 + H2) · 3 casos · Streamlit + BioSTEAM + Gemini.

Secciones:
  1. Constantes y configuración
  2. Termodinámica y equilibrio químico (portado del notebook)
  3. Simulación BioSTEAM de los 3 casos (devuelve dicts estructurados)
  4. JSON de Lucidchart: carga, parseo, PFD y validación
  5. Barridos de sensibilidad
  6. Gráficas Plotly
  7. Textos dinámicos (resumen y análisis técnico)
  8. Chatbot Gemini
  9. Interfaz (sidebar, KPIs, pestañas)
"""
from __future__ import annotations

import json
import threading
import uuid
import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import biosteam as bst
import thermosteam as tmo
from biosteam.exceptions import CostWarning
from google import genai
from google.genai import types
from thermo.eos_mix import PRMIX, SRKMIX

warnings.filterwarnings("ignore", category=CostWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ======================================================================
# 1. CONSTANTES Y CONFIGURACIÓN
# ======================================================================
st.set_page_config(page_title="Planta de Metanol · 3 casos", page_icon="⚗️",
                   layout="wide", initial_sidebar_state="expanded")

MODEL_ID = "gemini-3.6-flash"           # identificador del modelo (editable en la sidebar)
SPECIES = ["CO2", "H2", "Methanol", "Water", "CO", "N2"]
MW_MEOH = 32.042                          # kg/kmol
BASE_DIR = Path(__file__).resolve().parent

CASE_NAMES = {1: "Caso 1 · Reciclo tras flash de baja presión",
              2: "Caso 2 · Flash de alta presión + reciclo",
              3: "Caso 3 · Dos reactores en serie (sin reciclo)"}
CASE_SHORT = {1: "Caso 1", 2: "Caso 2", 3: "Caso 3"}
CASE_COLORS = {1: "#22D3EE", 2: "#FBBF24", 3: "#F472B6"}

# Valores por defecto (los del notebook). Temperaturas en °C y presiones en bar.
DEFAULTS = {
    "F_CO2": 120.0, "ratio13": 3.0, "ratio2": 3.1,
    "T1": 220.0, "P1": 15.0, "T2": 220.0, "P2": 50.0,
    "purga": 10.0, "eos": "PR", "show_vals": True, "show_flows": True, "show_conv": True,
    "npts": 6, "model_id": MODEL_ID,
    "rng_F": (60.0, 180.0), "rng_ratio": (2.5, 3.5),
    "rng_purga": (2.0, 40.0), "rng_P2": (30.0, 80.0),
}

# Equivalencias de nombres JSON (Lucidchart) -> ID en BioSTEAM, por caso.
# El resto se resuelve cambiando '-' por '_' (p. ej. "K-100" -> "K_100").
EQUIV_JSON_A_BIOSTEAM = {
    1: {"V-100": "T_100", "T-100": "T_101"},   # en el JSON el flash es V-100 y la columna T-100
    2: {},
    3: {"E-101P": "E_102_pre"},
}

CLASES = {  # clase Lucidchart -> (tipo, símbolo Plotly, color)
    "PEAxialCompressor": ("Compresor", "triangle-right", "#60A5FA"),
    "PEHeatExchangerBlock": ("Intercambiador", "diamond", "#FBBF24"),
    "PETankEquipmentBlock": ("Reactor / Tanque / Flash", "square", "#34D399"),
    "PEPlateTowerBlock": ("Columna", "hexagon", "#F472B6"),
    "PEGateValveBlock": ("Válvula", "bowtie", "#A78BFA"),
    "PETriangleSeparator": ("Mezclador / Divisor", "triangle-up", "#94A3B8"),
}

st.markdown("""
<style>
div[data-testid="stMetric"]{background:linear-gradient(145deg,#161B22,#1C2430);
  border:1px solid #2A3441;border-radius:12px;padding:14px 16px;}
div[data-testid="stMetricValue"]{font-size:1.6rem;}
.block-container{padding-top:2.2rem;}
.small-note{color:#8B98A9;font-size:0.85rem;}
</style>""", unsafe_allow_html=True)


# ======================================================================
# 2. TERMODINÁMICA Y EQUILIBRIO QUÍMICO
# ======================================================================
@st.cache_resource(show_spinner="Inicializando termodinámica…")
def init_thermo():
    """Crea los químicos y propiedades críticas una sola vez."""
    chems = tmo.Chemicals(SPECIES)
    bst.settings.set_thermo(chems)
    props = {"Tc": [chems[c].Tc for c in SPECIES],
             "Pc": [chems[c].Pc for c in SPECIES],
             "w": [chems[c].omega for c in SPECIES]}
    return chems, props


@st.cache_resource
def get_lock() -> threading.Lock:
    """BioSTEAM usa un flowsheet global: una simulación a la vez."""
    return threading.Lock()


CHEMS, PROPS = init_thermo()

# Matriz estequiométrica [síntesis de metanol, RWGS]
NU = np.array([[-1.0, -3.0, 1.0, 1.0, 0.0, 0.0],
               [-1.0, -1.0, 0.0, 1.0, 1.0, 0.0]]).T
SUM_NU = NU.sum(axis=0)
N_MIN = 1e-300


def lnK(T: float) -> np.ndarray:
    """Constantes de equilibrio (Vanden Bussche & Froment), P en bar."""
    return np.array([np.log(10.0) * (3066.0 / T - 10.592),
                     -np.log(10.0) * (2073.0 / T - 2.029)])


def phis(y: np.ndarray, T: float, P_pa: float, eos: str = "PR") -> np.ndarray:
    """Coeficientes de fugacidad en fase gas (PR o SRK)."""
    y = np.maximum(y, 1e-12)
    y = y / y.sum()
    cls = PRMIX if eos.upper() == "PR" else SRKMIX
    try:
        m = cls(Tcs=PROPS["Tc"], Pcs=PROPS["Pc"], omegas=PROPS["w"], zs=y.tolist(), T=T, P=P_pa)
        return np.array(m.phis_g, dtype=float)
    except Exception:
        return np.ones(len(SPECIES))


def _newton_xi(n0n, K, phi, P_bar, xi, tol=1e-8, maxit=100):
    """Newton 2x2 amortiguado sobre los avances de reacción (con búsqueda lineal Armijo)."""
    def terms(x):
        n = np.maximum(n0n + NU @ x, N_MIN)
        N = n.sum()
        return n, N, np.log(phi * n / N * P_bar)

    def G(x):
        n, _, a = terms(x)
        return n @ a - x @ K

    for _ in range(maxit):
        n, N, a = terms(xi)
        f = NU.T @ a - K
        if np.max(np.abs(f)) < tol:
            return xi, True
        J = (NU.T / n) @ NU - np.outer(SUM_NU, SUM_NU) / N
        try:
            dxi = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            dxi = np.linalg.lstsq(J, -f, rcond=None)[0]
        dn = NU @ dxi
        neg = dn < 0
        alpha = 1.0
        if neg.any():
            alpha = min(1.0, 0.95 * np.min(n[neg] / (-dn[neg])))
        G0, gd = G(xi), f @ dxi
        for _ls in range(40):
            if G(xi + alpha * dxi) <= G0 + 1e-4 * alpha * gd:
                break
            alpha *= 0.5
        xi = xi + alpha * dxi
    return xi, False


def equilibrio(n0, T, P_pa, eos="PR", xi_init=None):
    """Equilibrio químico simultáneo. Devuelve (n_eq en kmol/h, xi normalizado)."""
    N0 = float(n0.sum())
    if N0 <= 0.0 or n0[0] <= 1e-12 or n0[1] <= 1e-12:
        return n0.copy(), np.array([1e-4, 1e-4])
    P_bar = P_pa / 1e5
    n0n = n0 / N0
    K = lnK(T)
    phi = np.ones(len(SPECIES))
    if xi_init is not None and np.all(n0n + NU @ xi_init > 1e-14):
        xi = np.array(xi_init, dtype=float)
    else:
        s = 1e-6 * min(n0n[0], n0n[1] / 3.0)
        xi = np.array([s, s])
    for _ in range(30):
        xi, _ok = _newton_xi(n0n, K, phi, P_bar, xi)
        n_final = np.maximum(n0n + NU @ xi, 1e-13)
        phi_new = phis(n_final / n_final.sum(), T, P_pa, eos)
        if np.max(np.abs(np.log(phi_new / phi))) < 1e-8:
            phi = phi_new
            break
        phi = phi_new
    return np.maximum((n0n + NU @ xi) * N0, 0.0), xi


@st.cache_resource
def get_reactor_cls():
    """Define la unidad de reactor de equilibrio de BioSTEAM (una sola vez por proceso)."""
    class EquilibriumMethanolReactor(bst.Unit):
        """Reactor isotérmico de equilibrio CO2 + H2 -> CH3OH (+ RWGS)."""
        _N_ins = 1
        _N_outs = 1

        def __init__(self, ID="", ins=None, outs=(), thermo=None, *, T=493.15, P=15e5, eos="PR"):
            super().__init__(ID, ins, outs, thermo)
            self.T, self.P, self.eos = T, P, eos
            self._xi_cache = None

        def _run(self):
            feed, = self.ins
            out, = self.outs
            out.copy_like(feed)
            n0 = np.array(feed.imol[SPECIES], dtype=float)
            n, xi = equilibrio(n0, self.T, self.P, self.eos, self._xi_cache)
            self._xi_cache = xi
            out.imol[SPECIES] = n
            out.T, out.P, out.phase = self.T, self.P, "g"

        def _design(self):
            feed, = self.ins
            out, = self.outs
            self.add_heat_utility(out.H - feed.H, T_in=self.T)

        @property
        def X_CO2(self) -> float:
            f, o = self.ins[0].imol["CO2"], self.outs[0].imol["CO2"]
            return (1.0 - o / f) if f > 0 else 0.0

    return EquilibriumMethanolReactor


def _converger(sistema) -> str:
    """Prueba varios métodos de convergencia del reciclo."""
    errores = []
    for metodo, maxiter in (("fixedpoint", 800), ("wegstein", 400), ("anderson", 400)):
        sistema.set_tolerance(mol=0.01, rmol=1e-5, maxiter=maxiter, method=metodo, subsystems=True)
        try:
            sistema.simulate()
            return metodo
        except RuntimeError as e:
            errores.append(f"{metodo}: {str(e).splitlines()[0]}")
    raise RuntimeError("El reciclo no convergió. " + " | ".join(errores))


# ======================================================================
# 3. SIMULACIÓN DE LOS 3 CASOS
# ======================================================================
def _tabla_corrientes(sys) -> pd.DataFrame:
    """DataFrame con todas las corrientes no vacías del sistema simulado."""
    rows = []
    for s in sys.streams:
        if s.F_mol <= 1e-9:
            continue
        fila = {"Corriente": s.ID,
                "Origen": s.source.ID if s.source else "Frontera",
                "Destino": s.sink.ID if s.sink else "Frontera",
                "T (°C)": s.T - 273.15, "P (bar)": s.P / 1e5, "Fase": s.phase,
                "Flujo (kmol/h)": s.F_mol, "Flujo (kg/h)": s.F_mass}
        for sp in SPECIES:
            fila[f"y_{sp}"] = s.imol[sp] / s.F_mol
        rows.append(fila)
    return pd.DataFrame(rows)


def _simular(caso: int, F_CO2: float, ratio: float, T1: float, P1: float, T2: float,
             P2: float, purga: float, eos: str) -> dict:
    """Corre un caso. T en °C, P en bar, purga en % (casos 1 y 2). Devuelve dict estructurado."""
    fail = lambda msg: {"ok": False, "error": msg, "caso": caso}
    if F_CO2 <= 0 or ratio <= 0:
        return fail("F_CO2 y la relación H2/CO2 deben ser mayores que 0.")
    recir = 1.0 - purga / 100.0
    if not (0.0 <= recir < 1.0):
        return fail("La purga debe estar entre 0 % (excluido) y 100 %.")
    T_rxn, P_rxn = T1 + 273.15, P1 * 1e5
    T_rxn_2, P_rxn_2 = T2 + 273.15, P2 * 1e5
    P_T100 = 2e5
    Reactor = get_reactor_cls()

    with get_lock():
        try:
            bst.settings.set_thermo(CHEMS)
            name = f"planta_metanol_caso_{caso}_{uuid.uuid4().hex[:8]}"
            bst.main_flowsheet.clear()
            fs = bst.Flowsheet(name)
            bst.main_flowsheet.set_flowsheet(fs)

            co2 = bst.Stream("CO2_feed", CO2=F_CO2, units="kmol/hr", T=293.15, P=101325, phase="g")
            h2 = bst.Stream("H2_feed", H2=ratio * 0.98 * F_CO2, units="kmol/hr", T=298.15, P=101325, phase="g")
            X2 = None
            recycle = None

            if caso == 1:
                T_cool = 300.15
                recycle = bst.Stream("recycle", CO2=0.8 * F_CO2, H2=2.4 * F_CO2, units="kmol/hr",
                                     T=T_cool, P=P_T100, phase="g")
                MIX100 = bst.Mixer("MIX_100", ins=(co2, h2, recycle))
                K100 = bst.IsentropicCompressor("K_100", ins=MIX100 - 0, P=P_rxn, eta=0.75)
                E100 = bst.HXutility("E_100", ins=K100 - 0, T=T_rxn)
                R1 = Reactor("ERV_100", ins=E100 - 0, T=T_rxn, P=P_rxn, eos=eos)
                E101 = bst.HXutility("E_101", ins=R1 - 0, T=T_cool)
                T100 = bst.Flash("T_100", ins=E101 - 0, outs=("light_components", "methanol_water"),
                                 T=T_cool, P=P_T100)
                S100 = bst.Splitter("S_100", ins=T100 - 0, outs=("purge", recycle), split=1.0 - recir)
                T101 = bst.BinaryDistillation("T_101", ins=T100 - 1, outs=("methanol_product", "water"),
                                              LHK=("Methanol", "Water"), y_top=0.995, x_bot=0.001,
                                              k=2, P=101325, is_divided=True)
                sys = bst.main_flowsheet.create_system(name)
                _converger(sys)
                F_purge = S100.outs[0].F_mol

            elif caso == 2:
                T_cool = 308.15
                recycle = bst.Stream("recycle", CO2=0.8 * F_CO2, H2=2.4 * F_CO2, units="kmol/hr",
                                     T=T_cool, P=P_rxn, phase="g")
                MIX100 = bst.Mixer("MIX_100", ins=(co2, h2))
                K100 = bst.IsentropicCompressor("K_100", ins=MIX100 - 0, P=P_rxn, eta=0.75)
                MIX101 = bst.Mixer("MIX_101", ins=(K100 - 0, recycle))
                E100 = bst.HXutility("E_100", ins=MIX101 - 0, T=T_rxn)
                R1 = Reactor("ERV_100", ins=E100 - 0, T=T_rxn, P=P_rxn, eos=eos)
                E101 = bst.HXutility("E_101", ins=R1 - 0, T=T_cool)
                V100 = bst.Flash("V_100", ins=E101 - 0, outs=("vapor_product", "liquid_product"),
                                 T=T_cool, P=P_rxn)
                TEE100 = bst.Splitter("TEE_100", ins=V100 - 0, outs=(recycle, "to_mixer"), split=recir)
                VLV101 = bst.IsenthalpicValve("VLV_101", ins=TEE100 - 1, P=P_T100)
                VLV100 = bst.IsenthalpicValve("VLV_100", ins=V100 - 1, P=P_T100)
                MIX102 = bst.Mixer("MIX_102", ins=(VLV101 - 0, VLV100 - 0), outs="combined_product")
                T100 = bst.Flash("T_100", ins=MIX102 - 0, outs=("light_components", "methanol_water"),
                                 T=T_cool, P=P_T100)
                T101 = bst.BinaryDistillation("T_101", ins=T100 - 1, outs=("methanol_product", "water"),
                                              LHK=("Methanol", "Water"), y_top=0.995, x_bot=0.001,
                                              k=2, P=101325, is_divided=True)
                sys = bst.main_flowsheet.create_system(name)
                _converger(sys)
                F_purge = T100.outs[0].F_mol

            else:
                T_cool = 308.15
                MIX100 = bst.Mixer("MIX_100", ins=(co2, h2))
                K100 = bst.IsentropicCompressor("K_100", ins=MIX100 - 0, P=P_rxn, eta=0.75)
                E100 = bst.HXutility("E_100", ins=K100 - 0, T=T_rxn)
                R1 = Reactor("ERV_100", ins=E100 - 0, T=T_rxn, P=P_rxn, eos=eos)
                E101 = bst.HXutility("E_101", ins=R1 - 0, T=T_cool)
                V100 = bst.Flash("V_100", ins=E101 - 0, outs=("vapor_product1", "liquid_product1"),
                                 T=T_cool, P=P_rxn)
                VLV100 = bst.IsenthalpicValve("VLV_100", ins=V100 - 1, P=P_T100)
                K102 = bst.IsentropicCompressor("K_102", ins=V100 - 0, P=P_rxn_2, eta=0.75)
                E1022 = bst.HXutility("E_102_pre", ins=K102 - 0, T=T_rxn_2)
                R2 = Reactor("ERV_101", ins=E1022 - 0, T=T_rxn_2, P=P_rxn_2, eos=eos)
                SPL = bst.Splitter("SPL_101", ins=R2 - 0, split=0.5)
                E102 = bst.HXutility("E_102", ins=SPL - 0, T=T_cool)
                V101 = bst.Flash("V_101", ins=E102 - 0, outs=("vapor3", "liquid_product3"), T=T_cool, P=P_rxn_2)
                E103 = bst.HXutility("E_103", ins=SPL - 1, T=T_cool)
                V102 = bst.Flash("V_102", ins=E103 - 0, outs=("vapor4", "liquid_product4"), T=T_cool, P=P_rxn_2)
                VLV101 = bst.IsenthalpicValve("VLV_101", ins=V101 - 1, P=P_T100)
                VLV102 = bst.IsenthalpicValve("VLV_102", ins=V102 - 1, P=P_T100)
                MIX102 = bst.Mixer("MIX_102", ins=(V101 - 0, V102 - 0), outs="purge")
                MIX101 = bst.Mixer("MIX_101", ins=(VLV100 - 0, VLV101 - 0, VLV102 - 0), outs="mixed_product")
                T100 = bst.Flash("T_100", ins=MIX101 - 0, outs=("light_components", "methanol_water"),
                                 T=T_cool, P=P_T100)
                T101 = bst.BinaryDistillation("T_101", ins=T100 - 1, outs=("methanol_product", "water"),
                                              LHK=("Methanol", "Water"), y_top=0.995, x_bot=0.001,
                                              k=2, P=101325, is_divided=True)
                sys = bst.main_flowsheet.create_system(name)
                _converger(sys)
                X2 = R2.X_CO2 * 100
                F_purge = MIX102.outs[0].F_mol

            prod = T101.outs[0]
            pureza = (prod.imass["Methanol"] / prod.F_mass * 100) if prod.F_mass > 0 else 0.0
            m_in = sum(s.F_mass for s in sys.ins)
            m_out = sum(s.F_mass for s in sys.outs)
            co2_out = sum(s.imol["CO2"] for s in sys.outs)
            return {
                "ok": True, "error": "", "caso": caso,
                "F_prod": float(prod.F_mass), "pureza": float(pureza), "T_prod": float(prod.T - 273.15),
                "X1": float(R1.X_CO2 * 100), "X2": None if X2 is None else float(X2),
                "X_global": float((1 - co2_out / F_CO2) * 100),
                "F_purge": float(F_purge), "F_ligeros": float(T100.outs[0].F_mol), "F_agua": float(T101.outs[1].F_mass),
                "F_CO2": float(F_CO2), "F_H2": float(h2.F_mol),
                "F_rec": float(recycle.F_mol) if recycle is not None else 0.0,
                "err_bm": float(100 * (m_out - m_in) / m_in) if m_in else 0.0,
                "streams": _tabla_corrientes(sys),
                "units": [u.ID for u in sys.units],
                "rendimiento": float(prod.F_mass / (F_CO2 * MW_MEOH) * 100),
            }
        except Exception as e:  # noqa: BLE001
            return fail(f"{type(e).__name__}: {e}")


@st.cache_data(show_spinner=False, max_entries=600)
def simular_cached(caso, F_CO2, ratio, T1, P1, T2, P2, purga, eos) -> dict:
    """Versión cacheada de la simulación (argumentos hashables)."""
    return _simular(caso, F_CO2, ratio, T1, P1, T2, P2, purga, eos)


def params_caso(caso: int, ss=None) -> dict:
    """Parámetros del caso leídos de la sesión (la relación H2/CO2 del Caso 2 es independiente)."""
    ss = ss or st.session_state
    return {"F_CO2": float(ss["F_CO2"]), "ratio": float(ss["ratio2" if caso == 2 else "ratio13"]),
            "T1": float(ss["T1"]), "P1": float(ss["P1"]), "T2": float(ss["T2"]),
            "P2": float(ss["P2"]), "purga": float(ss["purga"]), "eos": ss["eos"]}


def correr(caso: int, p: dict, **over) -> dict:
    q = {**p, **over}
    return simular_cached(caso, q["F_CO2"], q["ratio"], q["T1"], q["P1"], q["T2"], q["P2"], q["purga"], q["eos"])


# ======================================================================
# 4. JSON DE LUCIDCHART
# ======================================================================
def _norm(t: str) -> str:
    return (t or "").strip().replace("_", "-").upper()


@st.cache_data(show_spinner=False)
def leer_json_repo(caso: int) -> tuple[dict | None, str]:
    """Lee data/Caso_N.json del repositorio (acepta variantes de nombre)."""
    candidatos = [f"Caso_{caso}.json", f"caso_{caso}.json", f"Caso {caso}.json", f"caso {caso}.json"]
    for carpeta in (BASE_DIR / "data", BASE_DIR):
        for nombre in candidatos:
            ruta = carpeta / nombre
            if ruta.exists():
                try:
                    return json.loads(ruta.read_text(encoding="utf-8")), ""
                except json.JSONDecodeError as e:
                    return None, f"{ruta.name} no es un JSON válido: {e}"
    return None, f"No se encontró Caso_{caso}.json en data/ ni en la raíz del repositorio."


@st.cache_data(show_spinner=False)
def leer_json_bytes(contenido: bytes) -> tuple[dict | None, str]:
    """Parsea un JSON subido por el usuario."""
    try:
        return json.loads(contenido.decode("utf-8")), ""
    except Exception as e:  # noqa: BLE001
        return None, f"El archivo subido no es un JSON válido: {e}"


def obtener_json(caso: int) -> tuple[dict | None, str, str]:
    """Devuelve (json, error, origen). Prioriza el archivo subido."""
    up = st.session_state.get(f"up{caso}")
    if up is not None:
        data, err = leer_json_bytes(up.getvalue())
        return data, err, "archivo subido"
    data, err = leer_json_repo(caso)
    return data, err, "repositorio"


def parsear_pfd(data: dict) -> dict:
    """Extrae equipos, conexiones y corrientes de frontera del JSON de Lucidchart."""
    items = data["pages"][0]["items"]
    nodes, libres = {}, []
    for s in items.get("shapes", []):
        txt = next((t["text"] for t in s.get("textAreas", [])
                    if t.get("label") == "Text" and t.get("text", "").strip()), "")
        if s["class"] == "AutoGrowTextBlock":      # etiquetas sueltas (sin conexión)
            if txt.strip():
                libres.append(_norm(txt))
            continue
        lab = _norm(txt)
        # En Caso 1 el intercambiador está rotulado "ERV-100" (duplicado): se interpreta como E-100.
        if s["class"] == "PEHeatExchangerBlock" and lab.startswith("ERV"):
            lab = "E-" + lab.split("-")[-1]
        nodes[s["id"]] = {"id": s["id"], "class": s["class"], "label": lab or None}
    edges, inlets, outlets = [], [], []
    for ln in items.get("lines", []):
        e1, e2 = ln["endpoint1"]["connectedTo"], ln["endpoint2"]["connectedTo"]
        lab = next((t["text"] for t in ln.get("textAreas", []) if t.get("text", "").strip()), "")
        if e1 in nodes and e2 in nodes:
            edges.append((e1, e2, lab))
        elif e1 is None and e2 in nodes:
            inlets.append((e2, lab or "Entrada"))
        elif e1 in nodes and e2 is None:
            outlets.append((e1, lab or "Salida"))
    indeg, outdeg = defaultdict(int), defaultdict(int)
    for a, b, _ in edges:
        outdeg[a] += 1
        indeg[b] += 1
    for n, _ in inlets:
        indeg[n] += 1
    for n, _ in outlets:
        outdeg[n] += 1
    k_mix = k_spl = k_nodo = 0
    for nid, n in nodes.items():                   # triángulos sin rótulo: se nombran por topología
        if n["label"] is None:
            if indeg[nid] >= 2:
                k_mix += 1
                n["label"] = f"MEZCLA-{k_mix}"
            elif outdeg[nid] >= 2:
                k_spl += 1
                n["label"] = f"DIVISOR-{k_spl}"
            else:
                k_nodo += 1
                n["label"] = f"NODO-{k_nodo}"
    return {"nodes": nodes, "edges": edges, "inlets": inlets, "outlets": outlets, "libres": libres,
            "titulo": data.get("title", "")}


def _posiciones(pfd: dict) -> dict:
    """Disposición por niveles (BFS desde las entradas); no hay coordenadas en el JSON."""
    adj = defaultdict(list)
    for a, b, _ in pfd["edges"]:
        adj[a].append(b)
    nivel, cola = {}, deque()
    for n, _ in pfd["inlets"]:
        if n not in nivel:
            nivel[n] = 0
            cola.append(n)
    while cola:
        u = cola.popleft()
        for v in adj[u]:
            if v not in nivel:
                nivel[v] = nivel[u] + 1
                cola.append(v)
    for n in pfd["nodes"]:
        nivel.setdefault(n, 0)
    cols = defaultdict(list)
    for n in pfd["nodes"]:
        cols[nivel[n]].append(n)
    pos = {}
    for lv, ns in cols.items():
        for i, n in enumerate(ns):
            pos[n] = (lv * 1.5, -(i - (len(ns) - 1) / 2) * 1.3)
    return pos


def _valores_frontera(res: dict) -> dict:
    """Texto con el valor simulado de cada corriente de frontera (clave en mayúsculas)."""
    if not res or not res.get("ok"):
        return {}
    return {"ALIM-H2": f"{res['F_H2']:,.1f} kmol/h", "ALIM-CO2": f"{res['F_CO2']:,.1f} kmol/h",
            "METANOL": f"<b>{res['F_prod']:,.1f} kg/h</b> · {res['pureza']:.1f} % p/p",
            "AGUA": f"{res['F_agua']:,.1f} kg/h", "PURGA": f"{res['F_purge']:,.1f} kmol/h",
            "COMP-LIG": f"{res['F_ligeros']:,.1f} kmol/h",
            "RECIRCULACIÓN": f"{res['F_rec']:,.1f} kmol/h"}


# ---------- Diagrama de proceso (SVG) ----------
TAM = {"PEAxialCompressor": (64, 50), "PEHeatExchangerBlock": (44, 44), "PETankEquipmentBlock": (36, 76),
       "PEPlateTowerBlock": (40, 118), "PEGateValveBlock": (40, 28), "PETriangleSeparator": (40, 44)}

# Disposición manual (el JSON de Lucidchart no exporta coordenadas). Claves = etiquetas normalizadas del JSON.
#  pos: centro de cada equipo · ids: nodo sin rótulo -> ID BioSTEAM · route: estilo de cada conexión
#  out: salida de frontera -> (dirección, distancia) · extra: conexiones que faltan en el JSON
DIAGRAMA = {
    1: dict(W=1300, H=520, lab={},
            pos={"MEZCLA-1": (215, 300), "K-100": (380, 325), "E-100": (520, 285), "ERV-100": (650, 310),
                 "E-101": (795, 240), "V-100": (915, 255), "T-100": (1075, 295), "DIVISOR-1": (655, 125)},
            ids={"MEZCLA-1": "MIX_100", "DIVISOR-1": "S_100"},
            route={("DIVISOR-1", "MEZCLA-1"): "back", ("V-100", "DIVISOR-1"): "vh"},
            out={"Purga": ("up", 55), "Metanol": ("right", -45), "Agua": ("right", 45)}, extra=[], drop=[]),
    2: dict(W=1560, H=600, lab={"DIVISOR-1": "top"},
            pos={"MEZCLA-1": (200, 300), "K-100": (320, 325), "MEZCLA-2": (430, 300), "E-100": (560, 285),
                 "ERV-100": (690, 310), "E-101": (820, 240), "V-100": (950, 255), "DIVISOR-1": (950, 100),
                 "MEZCLA-3": (1060, 440), "T-100": (1190, 440), "T-101": (1340, 440)},
            ids={"MEZCLA-1": "MIX_100", "MEZCLA-2": "MIX_101", "MEZCLA-3": "MIX_102", "DIVISOR-1": "TEE_100"},
            route={("V-100", "DIVISOR-1"): "vv", ("DIVISOR-1", "MEZCLA-2"): "bktop",
                   ("DIVISOR-1", "MEZCLA-3"): "hv", ("V-100", "MEZCLA-3"): "vh"},
            out={"Comp-Lig": ("up", 40), "Metanol": ("right", -45), "Agua": ("right", 45)}, extra=[], drop=[]),
    3: dict(W=1850, H=780, lab={"MEZCLA-3": "bl"},
            pos={"MEZCLA-1": (200, 330), "K-100": (320, 355), "E-100": (400, 315), "ERV-100": (520, 340),
                 "E-101": (640, 270), "V-100": (760, 285), "K-102": (900, 120), "E-101P": (1020, 120),
                 "ERV-101": (1140, 125), "E-102": (1270, 60), "E-103": (1270, 200), "V-101": (1400, 60),
                 "V-102": (1560, 200), "MEZCLA-2": (1690, 130), "VLV-100": (900, 520), "VLV-101": (1400, 330),
                 "VLV-102": (1560, 700), "MEZCLA-3": (1100, 520), "T-100": (1230, 520), "T-101": (1350, 520)},
            ids={"MEZCLA-1": "MIX_100", "MEZCLA-2": "MIX_102", "MEZCLA-3": "MIX_101"},
            route={("V-100", "K-102"): "vh", ("V-100", "VLV-100"): "vh", ("V-101", "VLV-101"): "vv",
                   ("V-102", "VLV-102"): "vv", ("VLV-101", "MEZCLA-3"): "bktop", ("VLV-102", "MEZCLA-3"): "bkbot"},
            out={"Purga": ("right", 0), "Comp-Lig": ("up", 35), "Metanol": ("right", -45), "Agua": ("right", 45)},
            extra=[("VLV-101", "MEZCLA-3", "")], drop=[("VLV-101", "Salida")]),
}
COL_ARROW = {"gris": "#8B98A9", "cian": "#22D3EE", "magenta": "#F472B6", "ambar": "#FBBF24"}


def _simbolo(cls: str, x: float, y: float, col: str) -> str:
    s = f'stroke="{col}" stroke-width="2.2" fill="#161B22" stroke-linejoin="round"'
    if cls == "PEAxialCompressor":
        return f'<polygon points="{x-32},{y-25} {x+32},{y-11} {x+32},{y+11} {x-32},{y+25}" {s}/>'
    if cls == "PEHeatExchangerBlock":
        z = f"{x-13},{y+4} {x-7},{y-7} {x},{y+7} {x+7},{y-7} {x+13},{y+4}"
        return f'<circle cx="{x}" cy="{y}" r="22" {s}/><polyline points="{z}" fill="none" stroke="{col}" stroke-width="2"/>'
    if cls == "PETankEquipmentBlock":
        return f'<rect x="{x-18}" y="{y-38}" width="36" height="76" rx="18" {s}/>'
    if cls == "PEPlateTowerBlock":
        trays = "".join(f'<line x1="{x-20}" y1="{y-40+k*20}" x2="{x+(8 if k % 2 else -8)}" y2="{y-40+k*20}" '
                        f'stroke="{col}" stroke-width="1.6"/>' for k in range(5))
        return f'<rect x="{x-20}" y="{y-59}" width="40" height="118" rx="10" {s}/>{trays}'
    if cls == "PEGateValveBlock":
        return (f'<polygon points="{x-20},{y-14} {x},{y} {x-20},{y+14}" {s}/>'
                f'<polygon points="{x+20},{y-14} {x},{y} {x+20},{y+14}" {s}/>')
    return f'<polygon points="{x-18},{y-22} {x-18},{y+22} {x+22},{y}" {s}/>'


def _puertos(cls: str, x: float, y: float) -> dict:
    w, h = TAM.get(cls, (40, 40))
    return {"C": (x, y), "L": (x - w / 2, y), "R": (x + w / 2, y), "T": (x, y - h / 2), "B": (x, y + h / 2)}


def _ruta(style: str, a: dict, b: dict) -> list:
    """Polilínea ortogonal entre los puertos de dos equipos."""
    if style == "hvh":
        S, E = a["R"], b["L"]
        if abs(S[1] - E[1]) < 2:
            return [S, E]
        xm = (S[0] + E[0]) / 2
        return [S, (xm, S[1]), (xm, E[1]), E]
    if style == "vh":
        S = a["T"] if b["C"][1] < a["C"][1] else a["B"]
        E = b["L"] if b["C"][0] > a["C"][0] else b["R"]
        return [S, (S[0], E[1]), E]
    if style == "hv":
        S = a["R"] if b["C"][0] > a["C"][0] else a["L"]
        E = b["T"] if b["C"][1] > a["C"][1] else b["B"]
        return [S, (E[0], S[1]), E]
    if style == "vv":
        abajo = b["C"][1] > a["C"][1]
        S, E = (a["B"], b["T"]) if abajo else (a["T"], b["B"])
        if abs(S[0] - E[0]) < 2:
            return [S, E]
        ym = (S[1] + E[1]) / 2
        return [S, (S[0], ym), (E[0], ym), E]
    if style == "back":
        S, E = a["L"], b["L"]
        xo = E[0] - 40
        return [S, (xo, S[1]), (xo, E[1]), E]
    if style == "bktop":
        S, E = a["L"], b["T"]
        return [S, (E[0], S[1]), E]
    if style == "bkbot":
        S, E = a["L"], b["B"]
        return [S, (E[0], S[1]), E]
    return [a["R"], b["L"]]


def _stream_entre(df: pd.DataFrame, ba: str, bb: str):
    """Corriente simulada entre dos equipos (admite pasar por válvula o divisor intermedio)."""
    cand = df[df["Origen"] == ba]
    directa = cand[cand["Destino"] == bb]
    if not directa.empty:
        return directa.iloc[0]
    for _, s in cand.iterrows():
        if str(s["Destino"]).startswith(("VLV", "SPL")):
            nxt = df[(df["Origen"] == s["Destino"]) & (df["Destino"] == bb)]
            if not nxt.empty:
                return nxt.iloc[0]
    return None


def _esc(t: str) -> str:
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _texto(x, y, lineas: list, anchor="middle") -> str:
    """Bloque de texto multilínea: lineas = [(texto, color, tamaño, negrita)]."""
    out, yy = [], y
    for t, col, sz, bold in lineas:
        out.append(f'<text x="{x:.0f}" y="{yy:.0f}" text-anchor="{anchor}" fill="{col}" font-size="{sz}" '
                   f'font-weight="{700 if bold else 400}" font-family="Inter,Segoe UI,Arial,sans-serif">{_esc(t)}</text>')
        yy += sz + 3
    return "".join(out)


def svg_pfd(pfd: dict, caso: int, res: dict | None, valores: bool = True, flujos_corrientes: bool = True) -> tuple[str, int, int]:
    """Diagrama de proceso en SVG con la estructura del JSON y los valores simulados. Devuelve (svg, W, H)."""
    L = DIAGRAMA[caso]
    W, H = L["W"], L["H"]
    pos = dict(L["pos"])
    nodes = pfd["nodes"]
    pa = _posiciones(pfd)                                 # respaldo si el JSON trae etiquetas nuevas
    for nid, n in nodes.items():
        if n["label"] not in pos:
            pos[n["label"]] = (60 + pa[nid][0] * 70, 120 + (pa[nid][1] + 2) * 80)
    ok = bool(valores and res and res.get("ok"))
    df = res["streams"] if ok else None
    vf = _valores_frontera(res) if ok else {}
    equiv = EQUIV_JSON_A_BIOSTEAM.get(caso, {})

    def bid(label):  # ID BioSTEAM
        return L["ids"].get(label) or equiv.get(label, label.replace("-", "_"))

    box = {n["label"]: _puertos(n["class"], *pos[n["label"]]) for n in nodes.values()}
    nm = {k: v["label"] for k, v in nodes.items()}
    g = [f'<defs>' + "".join(
        f'<marker id="a_{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for k, c in COL_ARROW.items()) +
        '<pattern id="grid" width="30" height="30" patternUnits="userSpaceOnUse">'
        '<path d="M30 0H0V30" fill="none" stroke="#1A2230" stroke-width="1"/></pattern></defs>',
        f'<rect width="{W}" height="{H}" fill="#0E1117"/><rect width="{W}" height="{H}" fill="url(#grid)"/>']

    def linea(pts, color):
        p = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        g.append(f'<polyline points="{p}" fill="none" stroke="{COL_ARROW[color]}" stroke-width="2" '
                 f'stroke-linejoin="round" marker-end="url(#a_{color})"/>')

    def segmento_largo(pts):
        mejor = max(zip(pts[:-1], pts[1:]), key=lambda s: abs(s[0][0] - s[1][0]) + abs(s[0][1] - s[1][1]))
        return (mejor[0][0] + mejor[1][0]) / 2, (mejor[0][1] + mejor[1][1]) / 2, abs(mejor[0][0] - mejor[1][0]) + abs(mejor[0][1] - mejor[1][1])

    # --- conexiones internas
    conex = [(nm[a], nm[b], lab) for a, b, lab in pfd["edges"]] + list(L["extra"])
    for a, b, lab in conex:
        if a not in box or b not in box:
            continue
        estilo = L["route"].get((a, b))
        if estilo is None:
            ax, bx = box[a]["C"][0], box[b]["C"][0]
            estilo = "hvh" if bx > ax + 10 else ("vv" if abs(bx - ax) <= 10 else "back")
        pts = _ruta(estilo, box[a], box[b])
        linea(pts, "ambar" if (estilo in ("back", "bktop") or lab) else "gris")
        txt = []
        if lab:
            txt.append((lab, "#FBBF24", 12, True))
        if ok and flujos_corrientes and segmento_largo(pts)[2] >= 95:
            s = _stream_entre(df, bid(a), bid(b))
            if s is not None:
                txt.append((f"{s['Flujo (kmol/h)']:,.1f} kmol/h", "#7DD3FC", 11, False))
        if txt:
            mx, my, _ = segmento_largo(pts)
            horiz = abs(pts[-1][0] - pts[0][0]) >= abs(pts[-1][1] - pts[0][1])
            g.append(_texto(mx + (0 if horiz else 8), my - 8 * len(txt) if horiz else my, txt,
                            "middle" if horiz else "start"))

    # --- entradas de frontera
    por_nodo = defaultdict(list)
    for n, lab in pfd["inlets"]:
        por_nodo[nm[n]].append(lab)
    for nodo, labs in por_nodo.items():
        b = box[nodo]
        for i, lab in enumerate(labs):
            dy = (i - (len(labs) - 1) / 2) * 34
            y = b["L"][1] + dy
            x0 = b["L"][0] - 150
            g.append(f'<line x1="{x0}" y1="{y-9}" x2="{x0}" y2="{y+9}" stroke="#22D3EE" stroke-width="2.5"/>')
            linea([(x0, y), (b["L"][0] - 3, y)], "cian")
            tx = [(lab, "#22D3EE", 12, True)]
            if lab.upper() in vf:
                tx.append((vf[lab.upper()].replace("<b>", "").replace("</b>", ""), "#E6EDF3", 11, False))
            g.append(_texto(x0 + 60, y - 6 - 14 * (len(tx) - 1), tx))

    # --- salidas de frontera
    cont = defaultdict(int)
    for n, lab in pfd["outlets"]:
        nodo = nm[n]
        if (nodo, lab) in L["drop"]:
            continue
        b = box[nodo]
        tipo, d = L["out"].get(lab, ("right", cont[nodo] * 40))
        cont[nodo] += 1
        if tipo == "up":
            S = b["T"]
            pts = [S, (S[0], S[1] - d), (S[0] + 95, S[1] - d)]
        else:
            S = (b["R"][0], b["R"][1] + d)
            pts = [S, (S[0] + 100, S[1])]
        if tipo == "right" and d != 0:   # sale por el lateral a otra altura: conector corto horizontal
            pts = [(b["R"][0], b["R"][1] + d), (b["R"][0] + 100, b["R"][1] + d)]
        linea(pts, "magenta")
        tx = [(lab, "#F472B6", 12, True)]
        if lab.upper() in vf:
            tx.append((vf[lab.upper()].replace("<b>", "").replace("</b>", ""), "#E6EDF3", 11, False))
        ex, ey = pts[-1]
        g.append(_texto(pts[-2][0] + 8, ey - 8 - 14 * (len(tx) - 1), tx, "start"))

    # --- equipos y sus etiquetas con T, P y caudales
    for n in nodes.values():
        lab, cls = n["label"], n["class"]
        x, y = pos[lab]
        col = CLASES.get(cls, ("", "", "#94A3B8"))[2]
        sid = bid(lab)
        nombre = sid.replace("_", "-") if cls == "PETriangleSeparator" else lab
        tip = f"{nombre} · {CLASES.get(cls, ('Equipo',))[0]}"
        lineas = [(nombre, "#E6EDF3", 13, True)]
        if ok:
            sal = df[df["Origen"] == sid]
            if not sal.empty:
                s = sal.iloc[0]
                lineas.append((f"T {s['T (°C)']:.0f} °C · P {s['P (bar)']:.1f} bar", "#FBBF24", 11, False))
                lineas.append((f"F {sal['Flujo (kmol/h)'].sum():,.1f} kmol/h", "#7DD3FC", 11, False))
                tip += f" | T {s['T (°C)']:.1f} °C | P {s['P (bar)']:.2f} bar | F {sal['Flujo (kmol/h)'].sum():,.2f} kmol/h"
            if sid == "ERV_100":
                lineas.append((f"X CO2 = {res['X1']:.1f} %", "#34D399", 12, True))
            elif sid == "ERV_101" and res.get("X2") is not None:
                lineas.append((f"X CO2 = {res['X2']:.1f} %", "#34D399", 12, True))
        w, h = TAM.get(cls, (40, 40))
        g.append(f"<g><title>{_esc(tip)}</title>{_simbolo(cls, x, y, col)}</g>")
        modo = L.get("lab", {}).get(lab, "below")
        if modo == "top":
            g.append(_texto(x, y - h / 2 - 8 - 14 * (len(lineas) - 1), lineas))
        elif modo == "bl":
            g.append(_texto(x - 14, y + h / 2 + 26, lineas, "end"))
        else:
            g.append(_texto(x, y + h / 2 + 16, lineas))
    g.append(_texto(14, 24, [(f"{CASE_NAMES[caso]}", "#E6EDF3", 15, True)], "start"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" '
            f'style="background:#0E1117;border-radius:10px">' + "".join(g) + "</svg>"), W, H


def tabla_equipos(pfd: dict, caso: int, res: dict) -> pd.DataFrame:
    """Equipos del JSON y su correspondencia en el simulador BioSTEAM."""
    equiv = EQUIV_JSON_A_BIOSTEAM.get(caso, {})
    units = set(res.get("units", [])) if res.get("ok") else set()
    filas = []
    for n in pfd["nodes"].values():
        if n["class"] == "PETriangleSeparator":
            filas.append({"Etiqueta JSON": n["label"], "Tipo": "Mezclador / Divisor",
                          "ID BioSTEAM": "—", "¿En simulador?": "n/a (nodo sin rótulo)"})
            continue
        bid = equiv.get(n["label"], n["label"].replace("-", "_"))
        filas.append({"Etiqueta JSON": n["label"], "Tipo": CLASES.get(n["class"], ("Otro",))[0],
                      "ID BioSTEAM": bid, "¿En simulador?": "✅" if bid in units else "⚠️ no encontrado"})
    for lab in pfd["libres"]:
        bid = equiv.get(lab, lab.replace("-", "_"))
        filas.append({"Etiqueta JSON": lab, "Tipo": "Etiqueta suelta", "ID BioSTEAM": bid,
                      "¿En simulador?": "✅" if bid in units else "⚠️ sin equivalente"})
    return pd.DataFrame(filas)


# ======================================================================
# 5. BARRIDOS DE SENSIBILIDAD
# ======================================================================
def var_tercera(caso: int) -> str:
    """Tercera variable de barrido: purga (casos 1-2) o presión del reactor 2 (caso 3)."""
    return "P2" if caso == 3 else "purga"


def rangos_barrido(var: str) -> np.ndarray:
    lo, hi = st.session_state[{"F_CO2": "rng_F", "ratio": "rng_ratio", "purga": "rng_purga", "P2": "rng_P2"}[var]]
    return np.linspace(lo, hi, int(st.session_state["npts"]))


def barrido(caso: int, var: str, xs: np.ndarray, base: dict) -> pd.DataFrame:
    filas = []
    for x in xs:
        r = correr(caso, base, **{var: float(x)})
        filas.append({"x": float(x), "F_prod": r.get("F_prod", np.nan), "X1": r.get("X1", np.nan),
                      "X_global": r.get("X_global", np.nan), "pureza": r.get("pureza", np.nan)})
    return pd.DataFrame(filas)


def firma_estado() -> str:
    keys = [k for k in DEFAULTS if k not in ("show_vals", "show_flows", "show_conv", "model_id")]
    return json.dumps({k: st.session_state[k] for k in keys}, default=str, sort_keys=True)


def calcular_barridos(casos: list[int]) -> None:
    """Ejecuta los 3 barridos de cada caso indicado (con barra de progreso)."""
    total = len(casos) * 3
    barra = st.progress(0.0, text="Calculando barridos…")
    hechos = 0
    sweeps = st.session_state.setdefault("sweeps", {})
    for c in casos:
        base = params_caso(c)
        for var in ("F_CO2", "ratio", var_tercera(c)):
            barra.progress(hechos / total, text=f"{CASE_SHORT[c]} · barrido de {var}…")
            sweeps[(c, var)] = barrido(c, var, rangos_barrido(var), base)
            hechos += 1
    barra.empty()
    st.session_state["sweep_sig"] = firma_estado()


# ======================================================================
# 6. GRÁFICAS PLOTLY
# ======================================================================
XLAB = {"F_CO2": "Alimentación de CO2 (kmol/h)", "ratio": "Relación H2/CO2 de diseño (mol/mol)",
        "purga": "Fracción de purga (%)", "P2": "Presión del reactor 2 (bar)"}


def fig_barrido(series: list[tuple[int, pd.DataFrame]], var: str, titulo: str, conv: bool) -> go.Figure:
    """Curvas de caudal de metanol (kg/h) vs variable; opcionalmente conversión en eje secundario."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for caso, df in series:
        fig.add_trace(go.Scatter(
            x=df["x"], y=df["F_prod"], mode="lines+markers", name=f"{CASE_SHORT[caso]} · metanol",
            line=dict(color=CASE_COLORS[caso], width=3), marker=dict(size=8),
            customdata=np.stack([df["X1"], df["X_global"], df["pureza"]], axis=-1),
            hovertemplate=("<b>" + CASE_SHORT[caso] + "</b><br>" + XLAB[var] + ": %{x:.2f}"
                           "<br>Metanol: %{y:,.1f} kg/h<br>Conversión por paso R1: %{customdata[0]:.2f} %"
                           "<br>Conversión global CO2: %{customdata[1]:.2f} %"
                           "<br>Pureza: %{customdata[2]:.2f} % p/p<extra></extra>")),
            secondary_y=False)
        if conv:
            fig.add_trace(go.Scatter(
                x=df["x"], y=df["X1"], mode="lines", name=f"{CASE_SHORT[caso]} · X CO2 (R1)",
                line=dict(color=CASE_COLORS[caso], width=1.5, dash="dot"),
                hovertemplate=CASE_SHORT[caso] + " X R1: %{y:.2f} %<extra></extra>"), secondary_y=True)
    fig.update_layout(template="plotly_dark", title=titulo, height=400, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.25), margin=dict(l=10, r=10, t=50, b=10))
    fig.update_xaxes(title_text=XLAB[var], gridcolor="#243040")
    fig.update_yaxes(title_text="Caudal de metanol (kg/h)", gridcolor="#243040", secondary_y=False)
    fig.update_yaxes(title_text="Conversión de CO2 por paso (%)", showgrid=False, secondary_y=True,
                     visible=conv)
    return fig


def barrido_vigente() -> bool:
    return st.session_state.get("sweep_sig") == firma_estado() and bool(st.session_state.get("sweeps"))


# ======================================================================
# 7. TEXTOS DINÁMICOS
# ======================================================================
def fmt(x, nd=1, suf=""):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{nd}f}{suf}"


def resumen_ejecutivo(res: dict) -> str:
    ok = {c: r for c, r in res.items() if r.get("ok")}
    if not ok:
        return "No hay simulaciones válidas con los parámetros actuales."
    mejor = max(ok, key=lambda c: ok[c]["F_prod"])
    peor = min(ok, key=lambda c: ok[c]["F_prod"])
    lineas = [f"**Mayor producción:** {CASE_NAMES[mejor]} con **{ok[mejor]['F_prod']:,.1f} kg/h** de metanol "
              f"(pureza {ok[mejor]['pureza']:.2f} % p/p, rendimiento {ok[mejor]['rendimiento']:.1f} % del máximo "
              f"estequiométrico)."]
    if mejor != peor:
        dif = ok[mejor]["F_prod"] - ok[peor]["F_prod"]
        lineas.append(f"**Diferencia frente al menor ({CASE_SHORT[peor]}):** {dif:,.1f} kg/h "
                      f"({dif / ok[peor]['F_prod'] * 100:.1f} %).")
    for c, r in ok.items():
        conv = f"R1 {r['X1']:.1f} % / R2 {r['X2']:.1f} %" if r["X2"] is not None else f"R1 {r['X1']:.1f} %"
        lineas.append(f"- {CASE_SHORT[c]}: conversión por paso {conv}; conversión global de CO2 "
                      f"{r['X_global']:.1f} %; flujo de purga/gases {r['F_purge']:.1f} kmol/h; "
                      f"error de balance {r['err_bm']:.3f} %.")
    return "\n\n".join(lineas)


def pendiente(caso: int, var: str):
    df = st.session_state.get("sweeps", {}).get((caso, var))
    if df is None or not barrido_vigente():
        return None
    d = df.dropna()
    if len(d) < 2 or d["x"].iloc[-1] == d["x"].iloc[0]:
        return None
    return (d["F_prod"].iloc[-1] - d["F_prod"].iloc[0]) / (d["x"].iloc[-1] - d["x"].iloc[0])


def analisis_tecnico(res: dict) -> list[tuple[str, str]]:
    """Conclusiones que dependen de los valores actuales de los controles y resultados."""
    ss = st.session_state
    out = []
    purga, T1, P1, F = ss["purga"], ss["T1"], ss["P1"], ss["F_CO2"]

    # --- Purga
    r1, r2 = res.get(1, {}), res.get(2, {})
    t = f"Con una purga de **{purga:.0f} %** (reciclo {100 - purga:.0f} %): "
    if purga >= 25:
        t += ("la purga es alta: sale del lazo una parte grande de CO2/H2 sin reaccionar, así que la conversión "
              "**global** cae aunque la conversión por paso (limitada por el equilibrio) cambie poco. "
              "Se pierde materia prima y disminuye el metanol obtenido.")
    elif purga <= 5:
        t += ("la purga es muy baja: casi todo regresa al reactor, lo que maximiza la conversión global pero "
              "acumula CO (por RWGS) y trazas de inertes/agua en el lazo, elevando el flujo que se recomprime "
              "y diluyendo los reactivos en el reactor.")
    else:
        t += ("es un compromiso razonable: se retira suficiente gas para evitar acumulación de CO/inertes y se "
              "recupera la mayor parte de los reactivos.")
    if r1.get("ok") and r2.get("ok"):
        t += (f"\n\nResultados: Caso 1 → X por paso {r1['X1']:.1f} %, X global {r1['X_global']:.1f} %, "
              f"metanol {r1['F_prod']:,.1f} kg/h. Caso 2 → X por paso {r2['X1']:.1f} %, X global "
              f"{r2['X_global']:.1f} %, metanol {r2['F_prod']:,.1f} kg/h.")
    sl = pendiente(1, "purga")
    if sl is not None:
        t += f"\n\nEn el barrido calculado, el Caso 1 cambia ~{sl:,.1f} kg/h de metanol por cada 1 % más de purga."
    out.append(("♻️ Fracción de purga", t))

    # --- Temperatura y presión
    t = f"Reactor 1 a **{T1:.0f} °C y {P1:.0f} bar**. La síntesis de metanol es exotérmica y reduce moles (4 → 2), " \
        "por lo que el equilibrio la favorece a **baja T y alta P**; la RWGS (endotérmica, sin cambio de moles) " \
        "gana peso al subir T y produce CO en lugar de metanol. "
    if T1 > 250:
        t += "A esta temperatura la RWGS domina y la selectividad a metanol baja."
    elif T1 < 200:
        t += "A esta temperatura el equilibrio es muy favorable, pero el modelo es de equilibrio y no refleja la limitación cinética real."
    if P1 < 20:
        t += f" Con {P1:.0f} bar el límite termodinámico es bajo; subir la presión aumenta la conversión y el caudal de metanol."
    out.append(("🌡️ Temperatura y presión", t))

    # --- Relación H2/CO2 y alimentación
    rt = ss["ratio13"]
    h2c = rt * 0.98
    t = (f"La relación de diseño {rt:.2f} implica H2/CO2 real ≈ **{h2c:.2f}** (el H2 se alimenta al 98 % del valor de diseño). "
         "La estequiometría de síntesis requiere 3.")
    if h2c < 2.9:
        t += " Hay déficit de H2: el H2 limita y parte del CO2 sale sin convertir."
    elif h2c > 3.1:
        t += " Hay exceso de H2: ayuda al equilibrio, pero el sobrante circula por el reciclo/purga y se pierde en la purga."
    else:
        t += " Está cerca de la estequiometría, óptimo para aprovechar ambos reactivos."
    t += (f"\n\nCon F_CO2 = {F:.0f} kmol/h, el máximo estequiométrico de metanol es {F * MW_MEOH:,.0f} kg/h; "
          "el modelo no tiene límites de capacidad, por lo que el caudal escala casi linealmente con la alimentación.")
    s = pendiente(1, "F_CO2")
    if s is not None:
        t += f" En el barrido, el Caso 1 produce ~{s:.2f} kg/h por cada kmol/h adicional de CO2."
    out.append(("⚖️ Relación H2/CO2 y alimentación", t))

    # --- Caso 3
    r3 = res.get(3, {})
    if r3.get("ok"):
        t = (f"El Caso 3 usa dos etapas sin reciclo: R1 convierte {r3['X1']:.1f} % y R2 ({ss['T2']:.0f} °C, {ss['P2']:.0f} bar) "
             f"eleva la conversión por paso a {r3['X2']:.1f} %; la conversión global de CO2 es {r3['X_global']:.1f} %. "
             "Retirar el metanol líquido entre etapas desplaza el equilibrio en R2, y la mayor presión de la segunda etapa también lo favorece. "
             "Su costo es la recompresión (K-102) y las purgas de V-101/V-102.")
        out.append(("🔗 Caso 3 · dos etapas", t))
    return out


# ======================================================================
# 8. CHATBOT GEMINI
# ======================================================================
def obtener_api_key() -> str:
    """Prioriza st.secrets; si no existe, usa el campo de la sidebar."""
    try:
        k = st.secrets["GEMINI_API_KEY"]
        if k:
            return str(k).strip()
    except Exception:  # noqa: BLE001 (sin secrets.toml o sin clave)
        pass
    return (st.session_state.get("api_key_sidebar") or "").strip()


def contexto_simulacion(res: dict, caso_activo: int) -> str:
    """Serializa el estado actual de la simulación para el system prompt."""
    ss = st.session_state
    L = ["ESTADO ACTUAL DE LA SIMULACIÓN (fuente de verdad):",
         f"- Controles: F_CO2={ss['F_CO2']} kmol/h; H2/CO2 (casos 1 y 3)={ss['ratio13']}; H2/CO2 (caso 2)={ss['ratio2']}; "
         f"R1={ss['T1']} °C y {ss['P1']} bar; R2 (caso 3)={ss['T2']} °C y {ss['P2']} bar; purga={ss['purga']} % "
         f"(solo casos 1 y 2); EOS={ss['eos']}."]
    for c, r in res.items():
        if r.get("ok"):
            L.append(f"- {CASE_NAMES[c]}: metanol={r['F_prod']:.2f} kg/h, pureza={r['pureza']:.2f} % p/p, "
                     f"X_R1={r['X1']:.2f} %, X_R2={fmt(r['X2'], 2)}, X_global={r['X_global']:.2f} %, "
                     f"purga/gases={r['F_purge']:.2f} kmol/h, rendimiento={r['rendimiento']:.1f} %, error balance={r['err_bm']:.3f} %.")
        else:
            L.append(f"- {CASE_NAMES[c]}: sin resultado ({r.get('error')}).")
    ra = res.get(caso_activo, {})
    if ra.get("ok"):
        L.append(f"\nCORRIENTES DEL CASO ACTIVO ({CASE_SHORT[caso_activo]}):")
        cols = ["Corriente", "Origen", "Destino", "T (°C)", "P (bar)", "Flujo (kmol/h)", "Flujo (kg/h)"]
        L.append(ra["streams"][cols].round(2).to_string(index=False))
    if barrido_vigente():
        L.append("\nBARRIDOS CALCULADOS (metanol kg/h):")
        for (c, v), df in st.session_state["sweeps"].items():
            L.append(f"- {CASE_SHORT[c]} vs {v}: " + "; ".join(f"{x:.1f}→{y:.0f}" for x, y in zip(df['x'], df['F_prod'])))
    return "\n".join(L)


def system_prompt(res: dict, caso_activo: int) -> str:
    return ("Eres un experto en ingeniería química de producción de metanol por hidrogenación de CO2 "
            "(equilibrio de síntesis + RWGS, reciclos, purgas, flash y destilación). Responde siempre en español, "
            "de forma concisa y técnica, usando únicamente los datos del estado de la simulación cuando se te "
            "pregunte por los resultados en pantalla; si un dato no está en el contexto, dilo en lugar de inventarlo. "
            "El modelo es de equilibrio (sin cinética), con ecuación de estado PR/SRK.\n\n"
            + contexto_simulacion(res, caso_activo))


def stream_gemini(client, model: str, contents: list, system: str):
    cfg = types.GenerateContentConfig(system_instruction=system)
    for chunk in client.models.generate_content_stream(model=model, contents=contents, config=cfg):
        if chunk.text:
            yield chunk.text


def render_chat(res: dict, caso_activo: int) -> None:
    key = obtener_api_key()
    c1, c2 = st.columns([4, 1])
    c1.caption(f"Modelo: `{st.session_state['model_id']}` · Contexto: simulación actual + corrientes de {CASE_SHORT[caso_activo]}")
    if c2.button("🗑 Limpiar chat", width="stretch"):
        st.session_state["messages"] = []
        st.rerun()
    st.session_state.setdefault("messages", [])
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if not key:
        st.warning("Falta `GEMINI_API_KEY`. Agrégala en Streamlit Secrets o pégala en la barra lateral (🤖 Gemini).")
    prompt = st.chat_input("Pregunta sobre los resultados, las corrientes o el proceso…", disabled=not key)
    if not prompt:
        return
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            client = genai.Client(api_key=key)
            contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                      parts=[types.Part.from_text(text=m["content"])])
                        for m in st.session_state["messages"]]
            sp = system_prompt(res, caso_activo)
            try:
                texto = st.write_stream(stream_gemini(client, st.session_state["model_id"], contents, sp))
            except Exception:  # fallback sin streaming
                r = client.models.generate_content(
                    model=st.session_state["model_id"], contents=contents,
                    config=types.GenerateContentConfig(system_instruction=sp))
                texto = r.text or ""
                st.markdown(texto)
        except Exception as e:  # noqa: BLE001
            texto = f"Ocurrió un error al procesar tu solicitud: {e}"
            st.error(texto)
    st.session_state["messages"].append({"role": "assistant", "content": texto})


# ======================================================================
# 9. INTERFAZ
# ======================================================================
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def restablecer():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.pop("sweeps", None)
    st.session_state.pop("sweep_sig", None)


with st.sidebar:
    st.title("⚗️ Planta de metanol")
    st.caption("CO2 + H2 → CH3OH · 3 topologías")
    st.button("↺ Restablecer valores por defecto", on_click=restablecer, width="stretch")
    with st.expander("🧪 Alimentación", expanded=True):
        st.number_input("CO2 fresco (kmol/h)", 10.0, 1000.0, step=10.0, key="F_CO2")
        st.slider("H2/CO2 de diseño · Casos 1 y 3", 2.0, 4.0, step=0.05, key="ratio13")
        st.slider("H2/CO2 de diseño · Caso 2", 2.0, 4.0, step=0.05, key="ratio2")
        st.selectbox("Ecuación de estado", ["PR", "SRK"], key="eos")
    with st.expander("🔥 Reactor 1", expanded=True):
        st.number_input("Temperatura (°C)", 150.0, 320.0, step=5.0, key="T1")
        st.number_input("Presión (bar)", 5.0, 100.0, step=1.0, key="P1")
    with st.expander("🔗 Reactor 2 (solo Caso 3)"):
        st.number_input("Temperatura R2 (°C)", 150.0, 320.0, step=5.0, key="T2")
        st.number_input("Presión R2 (bar)", 10.0, 120.0, step=5.0, key="P2")
    with st.expander("♻️ Reciclo / purga (Casos 1 y 2)", expanded=True):
        st.slider("Fracción de purga (%)", 1.0, 50.0, step=1.0, key="purga")
    with st.expander("📈 Barridos de sensibilidad"):
        st.number_input("Puntos por barrido", 3, 12, step=1, key="npts")
        st.slider("Rango CO2 (kmol/h)", 20.0, 300.0, step=10.0, key="rng_F")
        st.slider("Rango H2/CO2", 2.0, 4.0, step=0.05, key="rng_ratio")
        st.slider("Rango purga (%)", 1.0, 50.0, step=1.0, key="rng_purga")
        st.slider("Rango P reactor 2 (bar)", 10.0, 120.0, step=5.0, key="rng_P2")
        st.caption("Cada punto es una simulación BioSTEAM (varios segundos). Se cachean.")
    with st.expander("⚙️ Opciones"):
        st.toggle("Valores simulados sobre el diagrama", key="show_vals")
        st.toggle("Caudal en cada corriente", key="show_flows")
        st.toggle("Conversión en eje secundario", key="show_conv")
    with st.expander("🤖 Gemini"):
        st.text_input("API key (respaldo local)", type="password", key="api_key_sidebar",
                      help="En producción usa st.secrets['GEMINI_API_KEY'].")
        st.text_input("Modelo", key="model_id")

# ---- Simulación del punto actual (cacheada) -------------------------------
with st.spinner("Simulando los 3 casos…"):
    RES = {c: correr(c, params_caso(c)) for c in (1, 2, 3)}
    BASE = {c: correr(c, params_caso(c, DEFAULTS | {"ratio2": DEFAULTS["ratio2"]})) for c in (1, 2, 3)}

st.title("⚗️ Producción de metanol · comparación de 3 casos")
for c, r in RES.items():
    if not r.get("ok"):
        st.error(f"{CASE_NAMES[c]}: {r.get('error')}")

# ---- Hero metrics ------------------------------------------------------------
st.subheader("Caudal de metanol producto")
cols = st.columns(3)
for c, col in zip((1, 2, 3), cols):
    r = RES[c]
    if r.get("ok"):
        if c == 1:
            b = BASE[1].get("F_prod")
            delta = f"{r['F_prod'] - b:+,.1f} kg/h vs valores por defecto" if b is not None else None
        else:
            d = r["F_prod"] - RES[1].get("F_prod", np.nan)
            delta = f"{d:+,.1f} kg/h vs Caso 1 (base)" if not np.isnan(d) else None
        col.metric(CASE_NAMES[c].split(" · ")[0], f"{r['F_prod']:,.1f} kg/h", delta)
    else:
        col.metric(CASE_SHORT[c], "—")
st.subheader(f"Conversión de CO2 por paso en reactores (purga actual: {st.session_state['purga']:.0f} %)")
cols = st.columns(3)
for c, col in zip((1, 2, 3), cols):
    r, b = RES[c], BASE[c]
    if r.get("ok"):
        if c == 3:
            col.metric("Caso 3 · R1 / R2", f"{r['X1']:.1f} % / {r['X2']:.1f} %",
                       f"{r['X2'] - b['X2']:+.2f} pp R2 vs defecto" if b.get("ok") else None)
        else:
            col.metric(f"{CASE_SHORT[c]} · Reactor 1", f"{r['X1']:.2f} %",
                       f"{r['X1'] - b['X1']:+.2f} pp vs defecto" if b.get("ok") else None)
    else:
        col.metric(CASE_SHORT[c], "—")

# ---- Pestañas ---------------------------------------------------------------------
t_comp, t_pfd, t_det, t_flu, t_ana, t_ai = st.tabs(["📊 Panel Comparativo", "🗺️ Diagrama de Proceso", "🔬 Detalle por Caso",
                                              "🌊 Flujos y Corrientes (JSON)", "🧠 Análisis Técnico",
                                              "🤖 Asistente Gemini"])

# ===== 1. Panel comparativo =========================================================
with t_comp:
    st.markdown("### Resumen ejecutivo")
    st.markdown(resumen_ejecutivo(RES))
    st.divider()
    cA, cB = st.columns([1, 3])
    if cA.button("▶ Calcular barridos (3 casos)", type="primary", width="stretch"):
        calcular_barridos([1, 2, 3])
    if st.session_state.get("sweeps") and not barrido_vigente():
        cB.warning("Los barridos corresponden a otros parámetros. Vuelve a calcularlos.")
    elif not st.session_state.get("sweeps"):
        cB.info("Pulsa el botón para generar las curvas de sensibilidad (cada punto es una simulación).")
    S = st.session_state.get("sweeps", {})
    s1, s2, s3 = st.tabs(["🧪 Alimentación de CO2", "⚖️ Relación H2/CO2", "♻️ Purga / Presión R2"])
    with s1:
        ser = [(c, S[(c, "F_CO2")]) for c in (1, 2, 3) if (c, "F_CO2") in S]
        if ser:
            st.plotly_chart(fig_barrido(ser, "F_CO2", "Metanol vs alimentación de CO2 · 3 casos",
                                        st.session_state["show_conv"]), width="stretch")
    with s2:
        ser = [(c, S[(c, "ratio")]) for c in (1, 2, 3) if (c, "ratio") in S]
        if ser:
            st.plotly_chart(fig_barrido(ser, "ratio", "Metanol vs relación H2/CO2 · 3 casos",
                                        st.session_state["show_conv"]), width="stretch")
    with s3:
        g1, g2 = st.columns(2)
        ser = [(c, S[(c, "purga")]) for c in (1, 2) if (c, "purga") in S]
        if ser:
            g1.plotly_chart(fig_barrido(ser, "purga", "Casos 1 y 2 · metanol vs purga",
                                        st.session_state["show_conv"]), width="stretch")
        if (3, "P2") in S:
            g2.plotly_chart(fig_barrido([(3, S[(3, "P2")])], "P2", "Caso 3 · metanol vs presión de R2",
                                        st.session_state["show_conv"]), width="stretch")
        st.caption("El Caso 3 no tiene reciclo ni purga ajustable; su tercera variable es la presión del reactor 2.")

# ===== 1b. Diagrama de proceso =====================================================
with t_pfd:
    vista = st.radio("Vista", ["Un caso", "Los 3 casos"], horizontal=True, key="vista_pfd")
    casos_v = [st.selectbox("Caso", [1, 2, 3], format_func=lambda c: CASE_NAMES[c], key="caso_pfd")] \
        if vista == "Un caso" else [1, 2, 3]
    for c in casos_v:
        data, err, origen = obtener_json(c)
        if not data:
            st.warning(err)
            continue
        try:
            svg, W, H = svg_pfd(parsear_pfd(data), c, RES[c], st.session_state["show_vals"],
                                st.session_state["show_flows"])
            st.iframe(f'<div style="overflow-x:auto">{svg}</div>', width="stretch", height=int(H * 0.92) + 30)
            st.download_button(f"⬇ Diagrama Caso {c} (SVG)", svg.encode("utf-8"), f"pfd_caso_{c}.svg",
                               "image/svg+xml", key=f"dl_pfd_{c}")
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo dibujar el diagrama del Caso {c}: {e}")
    st.caption("Cian = alimentaciones · magenta = salidas · ámbar = reciclos. Pasa el cursor sobre un equipo para ver T, P y flujo. Estructura tomada de los JSON de Lucidchart "
               "(se actualiza si subes otra versión en 🌊 Flujos y Corrientes); la disposición es automática "
               "porque el JSON no trae coordenadas.")

# ===== 2. Detalle por caso ============================================================
with t_det:
    caso_d = st.selectbox("Caso", [1, 2, 3], format_func=lambda c: CASE_NAMES[c], key="caso_det")
    if st.button(f"▶ Calcular barridos de {CASE_SHORT[caso_d]}"):
        calcular_barridos([caso_d])
    S = st.session_state.get("sweeps", {})
    if not barrido_vigente() and S:
        st.warning("Los barridos guardados son de otros parámetros; recalcula.")
    gcols = st.columns(3)
    for col, var, tit in zip(gcols, ("F_CO2", "ratio", var_tercera(caso_d)),
                             ("vs alimentación de CO2", "vs relación H2/CO2",
                              "vs presión de R2" if caso_d == 3 else "vs fracción de purga")):
        if (caso_d, var) in S:
            col.plotly_chart(fig_barrido([(caso_d, S[(caso_d, var)])], var, f"{CASE_SHORT[caso_d]} · metanol {tit}",
                                         st.session_state["show_conv"]), width="stretch")
        else:
            col.info(f"Gráfica «metanol {tit}» pendiente de cálculo.")
    st.caption("El diagrama de proceso está en la pestaña 🗺️ Diagrama de Proceso.")

# ===== 3. Flujos y corrientes ===================================================================
with t_flu:
    caso_f = st.selectbox("Caso", [1, 2, 3], format_func=lambda c: CASE_NAMES[c], key="caso_flu")
    st.file_uploader(f"Subir una versión actualizada de Caso_{caso_f}.json (opcional)", type=["json"], key=f"up{caso_f}")
    data, err, origen = obtener_json(caso_f)
    r = RES[caso_f]
    st.markdown("#### Corrientes simuladas")
    if r.get("ok"):
        df = r["streams"]
        fcfg = {c: st.column_config.NumberColumn(c, format="%.4f") for c in df.columns if c.startswith("y_")}
        fcfg.update({"T (°C)": st.column_config.NumberColumn(format="%.1f"),
                     "P (bar)": st.column_config.NumberColumn(format="%.2f"),
                     "Flujo (kmol/h)": st.column_config.NumberColumn(format="%.2f"),
                     "Flujo (kg/h)": st.column_config.NumberColumn(format="%.2f")})
        st.dataframe(df, width="stretch", hide_index=True, column_config=fcfg)
        ent = df[df["Origen"] == "Frontera"]["Flujo (kg/h)"].sum()
        sal = df[df["Destino"] == "Frontera"]["Flujo (kg/h)"].sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Entradas (kg/h)", f"{ent:,.2f}")
        m2.metric("Salidas (kg/h)", f"{sal:,.2f}")
        m3.metric("Error de balance de materia", f"{r['err_bm']:.4f} %")
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Corrientes (CSV)", df.to_csv(index=False).encode("utf-8"),
                           f"corrientes_caso_{caso_f}.csv", "text/csv", width="stretch")
        resumen = {k: v for k, v in r.items() if k not in ("streams", "units")}
        resumen["corrientes"] = df.round(6).to_dict(orient="records")
        d2.download_button("⬇ Resultados (JSON)", json.dumps(resumen, indent=2, ensure_ascii=False).encode("utf-8"),
                           f"resultados_caso_{caso_f}.json", "application/json", width="stretch")
    else:
        st.error(r.get("error"))
    st.markdown(f"#### Equipos y conexiones del JSON ({origen})")
    if data:
        try:
            pfd = parsear_pfd(data)
            c1, c2 = st.columns([3, 2])
            c1.dataframe(tabla_equipos(pfd, caso_f, r), width="stretch", hide_index=True)
            nm = {k: v["label"] for k, v in pfd["nodes"].items()}
            cx = [{"De": nm[a], "A": nm[b], "Corriente": lab or "—"} for a, b, lab in pfd["edges"]]
            cx += [{"De": "Frontera", "A": nm[n], "Corriente": lab} for n, lab in pfd["inlets"]]
            cx += [{"De": nm[n], "A": "Frontera", "Corriente": lab} for n, lab in pfd["outlets"]]
            c2.dataframe(pd.DataFrame(cx), width="stretch", hide_index=True)
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo interpretar el JSON: {e}")
    else:
        st.warning(err)

# ===== 4. Análisis técnico ====================================================================
with t_ana:
    st.caption("Conclusiones generadas con los valores actuales de la barra lateral.")
    for titulo, texto in analisis_tecnico(RES):
        with st.expander(titulo, expanded=True):
            st.markdown(texto)

# ===== 5. Gemini ==================================================================================
with t_ai:
    caso_ai = st.selectbox("Caso activo para el contexto de corrientes", [1, 2, 3],
                           format_func=lambda c: CASE_NAMES[c], key="caso_ai")
    render_chat(RES, caso_ai)

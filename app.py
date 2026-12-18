import json
import os
import threading
import warnings
from typing import Any

import biosteam as bst
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import thermosteam as tmo
from biosteam.exceptions import CostWarning
from google import genai
from google.genai import types
from thermo.eos_mix import PRMIX, SRKMIX

warnings.filterwarnings("ignore", category=CostWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS UI/UX
# ==============================================================================
st.set_page_config(
    page_title="Simulador e-Metanol | 3 Topologías",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2f6 100%);
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetricValue"] {
        font-weight: 700;
        color: #0f172a;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 1. TERMODINÁMICA Y EQUILIBRIO QUÍMICO (DEL NOTEBOOK)
# ==============================================================================
SPECIES = ["CO2", "H2", "Methanol", "Water", "CO", "N2"]
_LOCK = threading.Lock()
_CONT = iter(range(1, 10**9))


@st.cache_resource
def init_chemicals():
    chems = tmo.Chemicals(SPECIES)
    bst.settings.set_thermo(chems)
    tc = [chems[c].Tc for c in SPECIES]
    pc = [chems[c].Pc for c in SPECIES]
    w = [chems[c].omega for c in SPECIES]
    return chems, tc, pc, w


chemicals, Tc, Pc, w = init_chemicals()

# Matriz estequiométrica [Síntesis de metanol, RWGS]
Nu = np.array(
    [
        [-1.0, -3.0, 1.0, 1.0, 0.0, 0.0],  # CO2 + 3H2 <-> CH3OH + H2O
        [-1.0, -1.0, 0.0, 1.0, 1.0, 0.0],  # CO2 + H2  <-> CO + H2O
    ]
).T
SUM_NU = Nu.sum(axis=0)  # [-2.0, 0.0]
N_MIN = 1e-300


def lnK(T: float) -> np.ndarray:
    """Constantes de equilibrio (Vanden Bussche & Froment), P en bar."""
    lnK_met = np.log(10.0) * (3066.0 / T - 10.592)
    lnK_rwgs = -np.log(10.0) * (2073.0 / T - 2.029)
    return np.array([lnK_met, lnK_rwgs])


def phis(y: np.ndarray, T: float, P_pa: float, eos: str = "PR") -> np.ndarray:
    """Coeficientes de fugacidad en fase gas con PR o SRK."""
    y = np.maximum(y, 1e-12)
    y = y / y.sum()
    cls = PRMIX if eos.upper() == "PR" else SRKMIX
    try:
        m = cls(Tcs=Tc, Pcs=Pc, omegas=w, zs=y.tolist(), T=T, P=P_pa)
        return np.array(m.phis_g, dtype=float)
    except Exception:
        return np.ones(len(SPECIES))


def _newton_xi(n0n, K, phi, P_bar, xi, tol=1e-8, maxit=100):
    def terms(x):
        n = np.maximum(n0n + Nu @ x, N_MIN)
        N = n.sum()
        return n, N, np.log(phi * n / N * P_bar)

    def G(x):
        n, N, a = terms(x)
        return n @ a - x @ K

    for _ in range(maxit):
        n, N, a = terms(xi)
        f = Nu.T @ a - K
        if np.max(np.abs(f)) < tol:
            return xi, True
        J = (Nu.T / n) @ Nu - np.outer(SUM_NU, SUM_NU) / N
        try:
            dxi = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            dxi = np.linalg.lstsq(J, -f, rcond=None)[0]
        dn = Nu @ dxi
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


def equilibrio(
    n0: np.ndarray,
    T: float,
    P_pa: float,
    eos: str = "PR",
    xi_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    N0 = float(n0.sum())
    if N0 <= 0.0 or n0[0] <= 1e-12 or n0[1] <= 1e-12:
        return n0.copy(), np.array([1e-4, 1e-4])

    P_bar = P_pa / 1e5
    n0n = n0 / N0
    K = lnK(T)
    phi = np.ones(len(SPECIES))

    if xi_init is not None and np.all(n0n + Nu @ xi_init > 1e-14):
        xi = np.array(xi_init, dtype=float)
    else:
        s = 1e-6 * min(n0n[0], n0n[1] / 3.0)
        xi = np.array([s, s])

    for _ in range(30):
        xi, _ok = _newton_xi(n0n, K, phi, P_bar, xi)
        n_final = np.maximum(n0n + Nu @ xi, 1e-13)
        phi_new = phis(n_final / n_final.sum(), T, P_pa, eos)
        if np.max(np.abs(np.log(phi_new / phi))) < 1e-8:
            phi = phi_new
            break
        phi = phi_new

    return np.maximum((n0n + Nu @ xi) * N0, 0.0), xi


class EquilibriumMethanolReactor(bst.Unit):
    _N_ins = 1
    _N_outs = 1

    def __init__(self, ID="", ins=None, outs=(), thermo=None, *, T=493.15, P=15e5, eos="PR"):
        super().__init__(ID, ins, outs, thermo)
        self.T, self.P, self.eos = T, P, eos
        self._xi_cache = None

    def _run(self):
        (feed,) = self.ins
        (out,) = self.outs
        out.copy_like(feed)
        n0 = np.array(feed.imol[SPECIES], dtype=float)
        n, xi = equilibrio(n0, self.T, self.P, self.eos, self._xi_cache)
        self._xi_cache = xi
        out.imol[SPECIES] = n
        out.T, out.P, out.phase = self.T, self.P, "g"

    def _design(self):
        (feed,) = self.ins
        (out,) = self.outs
        self.add_heat_utility(out.H - feed.H, T_in=self.T)

    @property
    def X_CO2(self) -> float:
        f, o = self.ins[0].imol["CO2"], self.outs[0].imol["CO2"]
        return (1.0 - o / f) if f > 0 else 0.0


def _converger(sistema) -> str:
    errores = []
    for metodo, maxiter in (("fixedpoint", 800), ("wegstein", 400), ("anderson", 400)):
        sistema.set_tolerance(mol=0.01, rmol=1e-5, maxiter=maxiter, method=metodo, subsystems=True)
        try:
            sistema.simulate()
            return metodo
        except RuntimeError as e:
            errores.append(f"{metodo}: {str(e).splitlines()[0]}")
    raise RuntimeError("El reciclo no convergió. " + " | ".join(errores))


# ==============================================================================
# 2. MOTOR DE SIMULACIÓN (DEVUELVE MÉTRICAS Y TODAS LAS CORRIENTES)
# ==============================================================================
@st.cache_data(show_spinner=False)
def simular_caso_estructurado(
    caso: int,
    F_CO2: float,
    ratio_H2_CO2: float,
    T_rxn_C: float,
    P_rxn_bar: float,
    T_rxn_2_C: float,
    P_rxn_2_bar: float,
    purga_pct: float,
    eos: str = "PR",
) -> dict[str, Any]:
    T_rxn = T_rxn_C + 273.15
    P_rxn = P_rxn_bar * 1e5
    T_rxn_2 = T_rxn_2_C + 273.15
    P_rxn_2 = P_rxn_2_bar * 1e5
    Porcen_Recir = np.clip(1.0 - purga_pct / 100.0, 0.0, 0.99)
    P_T100 = 2e5

    with _LOCK:
        try:
            bst.settings.set_thermo(chemicals)
            name = f"planta_metanol_caso_{caso}_{next(_CONT)}"
            bst.main_flowsheet.clear()
            fs = bst.Flowsheet(name)
            bst.main_flowsheet.set_flowsheet(fs)

            co2 = bst.Stream("CO2_feed", CO2=F_CO2, units="kmol/hr", T=293.15, P=101325, phase="g")
            h2 = bst.Stream(
                "H2_feed",
                H2=ratio_H2_CO2 * 0.98 * F_CO2,
                units="kmol/hr",
                T=298.15,
                P=101325,
                phase="g",
            )

            X2_pct = None
            F_rec = 0.0
            F_purge = 0.0

            if caso == 1:
                T_cool = 300.15
                recycle = bst.Stream(
                    "recycle", CO2=0.8 * F_CO2, H2=2.4 * F_CO2, units="kmol/hr", T=T_cool, P=P_T100, phase="g"
                )
                MIX100 = bst.Mixer("MIX_100", ins=(co2, h2, recycle))
                K100 = bst.IsentropicCompressor("K_100", ins=MIX100 - 0, P=P_rxn, eta=0.75)
                E100 = bst.HXutility("E_100", ins=K100 - 0, T=T_rxn)
                ERV100 = EquilibriumMethanolReactor("ERV_100", ins=E100 - 0, T=T_rxn, P=P_rxn, eos=eos)
                E101 = bst.HXutility("E_101", ins=ERV100 - 0, T=T_cool)
                T100 = bst.Flash(
                    "T_100", ins=E101 - 0, outs=("light_components", "methanol_water"), T=T_cool, P=P_T100
                )
                S100 = bst.Splitter("S_100", ins=T100 - 0, outs=("purge", recycle), split=1.0 - Porcen_Recir)
                T101 = bst.BinaryDistillation(
                    "T_101",
                    ins=T100 - 1,
                    outs=("methanol_product", "water"),
                    LHK=("Methanol", "Water"),
                    y_top=0.995,
                    x_bot=0.001,
                    k=2,
                    P=101325,
                    is_divided=True,
                )
                sys = bst.main_flowsheet.create_system(name)
                metodo = _converger(sys)
                X1_pct = ERV100.X_CO2 * 100.0
                F_rec = float(recycle.F_mol)
                F_purge = float(S100.outs[0].F_mol)

            elif caso == 2:
                T_cool = 308.15
                recycle = bst.Stream(
                    "recycle", CO2=0.8 * F_CO2, H2=2.4 * F_CO2, units="kmol/hr", T=T_cool, P=P_rxn, phase="g"
                )
                MIX100 = bst.Mixer("MIX_100", ins=(co2, h2))
                K100 = bst.IsentropicCompressor("K_100", ins=MIX100 - 0, P=P_rxn, eta=0.75)
                MIX101 = bst.Mixer("MIX_101", ins=(K100 - 0, recycle))
                E100 = bst.HXutility("E_100", ins=MIX101 - 0, T=T_rxn)
                ERV100 = EquilibriumMethanolReactor("ERV_100", ins=E100 - 0, T=T_rxn, P=P_rxn, eos=eos)
                E101 = bst.HXutility("E_101", ins=ERV100 - 0, T=T_cool)
                V100 = bst.Flash(
                    "V_100", ins=E101 - 0, outs=("vapor_product", "liquid_product"), T=T_cool, P=P_rxn
                )
                TEE100 = bst.Splitter("TEE_100", ins=V100 - 0, outs=(recycle, "to_mixer"), split=Porcen_Recir)
                VLV101 = bst.IsenthalpicValve("VLV_101", ins=TEE100 - 1, P=P_T100)
                VLV100 = bst.IsenthalpicValve("VLV_100", ins=V100 - 1, P=P_T100)
                MIX102 = bst.Mixer("MIX_102", ins=(VLV101 - 0, VLV100 - 0), outs="combined_product")
                T100 = bst.Flash(
                    "T_100", ins=MIX102 - 0, outs=("light_components", "methanol_water"), T=T_cool, P=P_T100
                )
                T101 = bst.BinaryDistillation(
                    "T_101",
                    ins=T100 - 1,
                    outs=("methanol_product", "water"),
                    LHK=("Methanol", "Water"),
                    y_top=0.995,
                    x_bot=0.001,
                    k=2,
                    P=101325,
                    is_divided=True,
                )
                sys = bst.main_flowsheet.create_system(name)
                metodo = _converger(sys)
                X1_pct = ERV100.X_CO2 * 100.0
                F_rec = float(recycle.F_mol)
                F_purge = float(T100.outs[0].F_mol)

            else:  # Caso 3
                T_cool = 308.15
                MIX100 = bst.Mixer("MIX_100", ins=(co2, h2))
                K100 = bst.IsentropicCompressor("K_100", ins=MIX100 - 0, P=P_rxn, eta=0.75)
                E100 = bst.HXutility("E_100", ins=K100 - 0, T=T_rxn)
                ERV100 = EquilibriumMethanolReactor("ERV_100", ins=E100 - 0, T=T_rxn, P=P_rxn, eos=eos)
                E101 = bst.HXutility("E_101", ins=ERV100 - 0, T=T_cool)
                V100 = bst.Flash(
                    "V_100", ins=E101 - 0, outs=("vapor_product1", "liquid_product1"), T=T_cool, P=P_rxn
                )
                VLV100 = bst.IsenthalpicValve("VLV_100", ins=V100 - 1, P=P_T100)

                K102 = bst.IsentropicCompressor("K_102", ins=V100 - 0, P=P_rxn_2, eta=0.75)
                E1022 = bst.HXutility("E_102_pre", ins=K102 - 0, T=T_rxn_2)
                ERV101 = EquilibriumMethanolReactor("ERV_101", ins=E1022 - 0, T=T_rxn_2, P=P_rxn_2, eos=eos)

                SPL = bst.Splitter("SPL_101", ins=ERV101 - 0, split=0.5)
                E102 = bst.HXutility("E_102", ins=SPL - 0, T=T_cool)
                V101 = bst.Flash("V_101", ins=E102 - 0, outs=("vapor3", "liquid_product3"), T=T_cool, P=P_rxn_2)
                E103 = bst.HXutility("E_103", ins=SPL - 1, T=T_cool)
                V102 = bst.Flash("V_102", ins=E103 - 0, outs=("vapor4", "liquid_product4"), T=T_cool, P=P_rxn_2)

                VLV101 = bst.IsenthalpicValve("VLV_101", ins=V101 - 1, P=P_T100)
                VLV102 = bst.IsenthalpicValve("VLV_102", ins=V102 - 1, P=P_T100)
                MIX102 = bst.Mixer("MIX_102", ins=(V101 - 0, V102 - 0), outs="purge")

                MIX101 = bst.Mixer("MIX_101", ins=(VLV100 - 0, VLV101 - 0, VLV102 - 0), outs="mixed_product")
                T100 = bst.Flash(
                    "T_100", ins=MIX101 - 0, outs=("light_components", "methanol_water"), T=T_cool, P=P_T100
                )
                T101 = bst.BinaryDistillation(
                    "T_101",
                    ins=T100 - 1,
                    outs=("methanol_product", "water"),
                    LHK=("Methanol", "Water"),
                    y_top=0.995,
                    x_bot=0.001,
                    k=2,
                    P=101325,
                    is_divided=True,
                )
                sys = bst.main_flowsheet.create_system(name)
                sys.simulate()
                metodo = "directo (sin reciclo)"
                X1_pct = ERV100.X_CO2 * 100.0
                X2_pct = ERV101.X_CO2 * 100.0
                F_rec = 0.0
                F_purge = float(MIX102.outs[0].F_mol)

            prod = T101.outs[0]
            pureza = (prod.imass["Methanol"] / prod.F_mass) * 100.0 if prod.F_mass > 0 else 0.0
            m_in = sum(s.F_mass for s in sys.ins)
            m_out = sum(s.F_mass for s in sys.outs)
            err_bm = 100.0 * (m_out - m_in) / m_in if m_in else 0.0

            corrientes = []
            for s in sys.streams:
                if s.F_mol == 0 and s.F_mass == 0:
                    continue
                corrientes.append(
                    {
                        "Corriente": s.ID,
                        "Fase": str(s.phase),
                        "T (°C)": round(s.T - 273.15, 2),
                        "P (bar)": round(s.P / 1e5, 2),
                        "Flujo Molar (kmol/h)": round(float(s.F_mol), 2),
                        "Flujo Másico (kg/h)": round(float(s.F_mass), 2),
                        "CO2 (kmol/h)": round(float(s.imol["CO2"]), 2),
                        "H2 (kmol/h)": round(float(s.imol["H2"]), 2),
                        "CH3OH (kmol/h)": round(float(s.imol["Methanol"]), 2),
                        "H2O (kmol/h)": round(float(s.imol["Water"]), 2),
                        "CO (kmol/h)": round(float(s.imol["CO"]), 2),
                    }
                )

            return {
                "ok": True,
                "caso": caso,
                "metodo": metodo,
                "F_CO2": F_CO2,
                "F_H2": float(h2.F_mol),
                "F_prod_kg_h": float(prod.F_mass),
                "F_prod_kmol_h": float(prod.F_mol),
                "pureza_pct": float(pureza),
                "T_prod_C": float(prod.T - 273.15),
                "X1_pct": float(X1_pct),
                "X2_pct": float(X2_pct) if X2_pct is not None else None,
                "F_rec_kmol_h": float(F_rec),
                "F_purge_kmol_h": float(F_purge),
                "err_bm_pct": float(err_bm),
                "corrientes": corrientes,
            }
        except Exception as e:
            return {"ok": False, "caso": caso, "error": f"{type(e).__name__}: {e}"}


# ==============================================================================
# 3. LECTURA DE ARCHIVOS JSON DE LUCIDCHART
# ==============================================================================
def _extraer_texto_item(item: dict) -> str:
    texts = item.get("textAreas", [])
    if texts:
        return texts[0].get("text", "").strip()
    return ""


def parse_lucid_json(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convierte el JSON exportado de Lucidchart en tablas de equipos y conexiones."""
    pages = data.get("pages", [])
    if not pages:
        return pd.DataFrame(), pd.DataFrame()
    items = pages[0].get("items", {})
    shapes = items.get("shapes", [])
    lines = items.get("lines", [])

    id_to_name: dict[str, str] = {}
    equipos = []
    for s in shapes:
        sid = s.get("id", "")
        clase = s.get("class", "Desconocido")
        label = _extraer_texto_item(s)
        nombre = label if label else f"({clase.replace('PE', '')})"
        id_to_name[sid] = nombre
        equipos.append({"ID": sid, "Equipo / Etiqueta": nombre, "Tipo Lucidchart": clase})

    conexiones = []
    for l in lines:
        ep1 = l.get("endpoint1", {}).get("connectedTo")
        ep2 = l.get("endpoint2", {}).get("connectedTo")
        etiqueta = _extraer_texto_item(l)
        origen = id_to_name.get(ep1, "Entrada externa") if ep1 else "Entrada externa"
        destino = id_to_name.get(ep2, "Salida externa") if ep2 else "Salida externa"
        conexiones.append(
            {
                "Corriente": etiqueta if etiqueta else "(sin etiqueta)",
                "Origen": origen,
                "Destino": destino,
            }
        )
    return pd.DataFrame(equipos), pd.DataFrame(conexiones)


def cargar_json_local(nombre_archivo: str) -> dict | None:
    if os.path.exists(nombre_archivo):
        try:
            with open(nombre_archivo, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


# ==============================================================================
# 4. BARRA LATERAL (CONTROLES INTERACTIVOS UI/UX)
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Parámetros del Proceso")
    st.caption("Modifica las variables para recalcular los 3 casos en tiempo real.")

    if st.button("🔄 Restablecer valores base", use_container_width=True):
        for k in ("f_co2", "ratio_h2", "t_rxn", "p_rxn", "t_rxn2", "p_rxn2", "purga", "eos"):
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    st.subheader("Alimentación")
    F_CO2 = st.slider("Flujo de CO₂ fresco (kmol/h)", 40.0, 250.0, 120.0, 5.0, key="f_co2")
    ratio_H2 = st.slider("Relación molar H₂/CO₂", 2.0, 4.5, 3.0, 0.1, key="ratio_h2")

    st.subheader("Reactor 1 (ERV-100) y Purga")
    purga_pct = st.slider(
        "🔥 Fracción de Purga (%)",
        min_value=2.0,
        max_value=50.0,
        value=10.0,
        step=1.0,
        key="purga",
        help="Controla la purga en Casos 1 y 2 (Reciclo = 100% - Purga).",
    )
    T_rxn_C = st.slider("Temperatura R1 (°C)", 180.0, 280.0, 220.0, 5.0, key="t_rxn")
    P_rxn_bar = st.slider("Presión R1 (bar)", 10.0, 50.0, 15.0, 1.0, key="p_rxn")

    st.subheader("Reactor 2 (ERV-101 | Solo Caso 3)")
    T_rxn_2_C = st.slider("Temperatura R2 (°C)", 180.0, 280.0, 220.0, 5.0, key="t_rxn2")
    P_rxn_2_bar = st.slider("Presión R2 (bar)", 20.0, 80.0, 50.0, 2.0, key="p_rxn2")

    eos = st.selectbox("Ecuación de Estado (EOS)", ["PR", "SRK"], index=0, key="eos")

# ==============================================================================
# 5. EJECUCIÓN REACTIVA DE LOS 3 CASOS
# ==============================================================================
st.title("🧪 Planta de Producción de e-Metanol: Comparativa de 3 Topologías")
st.markdown(
    f"Análisis en tiempo real con **BioSTEAM** · EOS: **`{eos}`** · "
    f"Purga actual (Casos 1 y 2): **`{purga_pct:.0f}%`** (Reciclo: **`{100 - purga_pct:.0f}%`**)"
)

with st.spinner("Simulando los 3 casos..."):
    res1 = simular_caso_estructurado(1, F_CO2, ratio_H2, T_rxn_C, P_rxn_bar, T_rxn_2_C, P_rxn_2_bar, purga_pct, eos)
    res2 = simular_caso_estructurado(2, F_CO2, ratio_H2, T_rxn_C, P_rxn_bar, T_rxn_2_C, P_rxn_2_bar, purga_pct, eos)
    res3 = simular_caso_estructurado(3, F_CO2, ratio_H2, T_rxn_C, P_rxn_bar, T_rxn_2_C, P_rxn_2_bar, purga_pct, eos)

resultados = [res1, res2, res3]

# ==============================================================================
# 6. NAVEGACIÓN POR PESTAÑAS
# ==============================================================================
tab_panel, tab_corrientes, tab_analisis, tab_chat = st.tabs(
    [
        "📊 Panel Comparativo",
        "🌊 Flujos, Corrientes y JSON",
        "🧠 Análisis Técnico",
        "🤖 Asistente Gemini",
    ]
)

# ---------- PESTAÑA 1: PANEL COMPARATIVO ----------
with tab_panel:
    st.subheader("🎯 Caudal Final de Metanol (CH₃OH) y Conversión de Reactores")
    c1, c2, c3 = st.columns(3)

    nombres = {
        1: "Caso 1: Reciclo baja P (T-100)",
        2: "Caso 2: Reciclo alta P (V-100)",
        3: "Caso 3: 2 Reactores en serie",
    }
    base_prod = res1["F_prod_kg_h"] if res1["ok"] else 0.0

    for col, res in zip((c1, c2, c3), resultados):
        with col:
            st.markdown(f"**{nombres[res['caso']]}**")
            if res["ok"]:
                delta_prod = None
                if res["caso"] != 1 and base_prod > 0:
                    delta_prod = f"{res['F_prod_kg_h'] - base_prod:+,.1f} kg/h vs C1"
                st.metric(
                    label="Caudal Final de CH₃OH",
                    value=f"{res['F_prod_kg_h']:,.2f} kg/h",
                    delta=delta_prod,
                )
                conv_label = (
                    f"{res['X1_pct']:.2f}% (R1) | {res['X2_pct']:.2f}% (R2)"
                    if res["X2_pct"] is not None
                    else f"{res['X1_pct']:.2f}%"
                )
                st.metric(
                    label="Conversión de CO₂ por paso",
                    value=conv_label,
                    delta=f"Pureza: {res['pureza_pct']:.2f}% p/p",
                )
            else:
                st.error(res["error"])

    st.divider()

    g1, g2 = st.columns(2)
    with g1:
        df_conv = pd.DataFrame(
            [
                {"Caso": "Caso 1 (R1)", "Conversión CO₂ (%)": res1["X1_pct"] if res1["ok"] else 0},
                {"Caso": "Caso 2 (R1)", "Conversión CO₂ (%)": res2["X1_pct"] if res2["ok"] else 0},
                {"Caso": "Caso 3 (R1)", "Conversión CO₂ (%)": res3["X1_pct"] if res3["ok"] else 0},
                {"Caso": "Caso 3 (R2)", "Conversión CO₂ (%)": res3["X2_pct"] if (res3["ok"] and res3["X2_pct"]) else 0},
            ]
        )
        fig_conv = px.bar(
            df_conv,
            x="Caso",
            y="Conversión CO₂ (%)",
            color="Caso",
            text_auto=".2f",
            title="Conversión de CO₂ por Reactor en los 3 Casos",
            color_discrete_sequence=["#2563eb", "#0891b2", "#059669", "#10b981"],
        )
        fig_conv.update_layout(showlegend=False, height=380, yaxis_title="Conversión (%)")
        st.plotly_chart(fig_conv, use_container_width=True)

    with g2:
        df_prod = pd.DataFrame(
            [
                {"Caso": "Caso 1", "Caudal CH₃OH (kg/h)": res1["F_prod_kg_h"] if res1["ok"] else 0},
                {"Caso": "Caso 2", "Caudal CH₃OH (kg/h)": res2["F_prod_kg_h"] if res2["ok"] else 0},
                {"Caso": "Caso 3", "Caudal CH₃OH (kg/h)": res3["F_prod_kg_h"] if res3["ok"] else 0},
            ]
        )
        fig_prod = px.bar(
            df_prod,
            x="Caso",
            y="Caudal CH₃OH (kg/h)",
            color="Caso",
            text_auto=",.1f",
            title="Caudal Final de Metanol Producto (kg/h)",
            color_discrete_sequence=["#3b82f6", "#0ea5e9", "#10b981"],
        )
        fig_prod.update_layout(showlegend=False, height=380, yaxis_title="Flujo másico (kg/h)")
        st.plotly_chart(fig_prod, use_container_width=True)

    st.subheader("📈 Sensibilidad: Conversión y Caudal Final vs. Fracción de Purga")
    if st.toggle("Ejecutar barrido de purga (5% a 40%)", value=False):
        purgas = [5, 10, 15, 20, 30, 40]
        rows = []
        with st.spinner("Calculando curva de sensibilidad..."):
            for p in purgas:
                for c in (1, 2, 3):
                    r = simular_caso_estructurado(
                        c, F_CO2, ratio_H2, T_rxn_C, P_rxn_bar, T_rxn_2_C, P_rxn_2_bar, float(p), eos
                    )
                    if r["ok"]:
                        rows.append(
                            {
                                "Purga (%)": p,
                                "Caso": f"Caso {c}",
                                "Conversión R1 (%)": r["X1_pct"],
                                "Caudal CH₃OH (kg/h)": r["F_prod_kg_h"],
                            }
                        )
        if rows:
            df_sw = pd.DataFrame(rows)
            sc1, sc2 = st.columns(2)
            with sc1:
                fig_s1 = px.line(
                    df_sw,
                    x="Purga (%)",
                    y="Conversión R1 (%)",
                    color="Caso",
                    markers=True,
                    title="Efecto de la Purga en la Conversión de R1",
                )
                st.plotly_chart(fig_s1, use_container_width=True)
            with sc2:
                fig_s2 = px.line(
                    df_sw,
                    x="Purga (%)",
                    y="Caudal CH₃OH (kg/h)",
                    color="Caso",
                    markers=True,
                    title="Efecto de la Purga en el Caudal Final",
                )
                st.plotly_chart(fig_s2, use_container_width=True)

# ---------- PESTAÑA 2: FLUJOS, CORRIENTES Y JSON ----------
with tab_corrientes:
    caso_sel = st.radio(
        "Selecciona el caso a inspeccionar:",
        [1, 2, 3],
        format_func=lambda x: nombres[x],
        horizontal=True,
    )
    res_sel = resultados[caso_sel - 1]

    st.subheader(f"Tabla de Corrientes — Caso {caso_sel}")
    if res_sel["ok"]:
        df_corr = pd.DataFrame(res_sel["corrientes"])
        st.dataframe(df_corr, use_container_width=True, hide_index=True)
        csv_bytes = df_corr.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇️ Descargar corrientes Caso {caso_sel} (CSV)",
            data=csv_bytes,
            file_name=f"corrientes_caso_{caso_sel}.csv",
            mime="text/csv",
        )
    else:
        st.error(res_sel["error"])

    st.divider()
    st.subheader(f"Estructura del Diagrama Lucidchart (`Caso {caso_sel}.json`)")
    json_data = cargar_json_local(f"Caso {caso_sel}.json")
    uploaded = st.file_uploader(
        f"O sube un archivo JSON actualizado para el Caso {caso_sel}",
        type=["json"],
        key=f"up_json_{caso_sel}",
    )
    if uploaded is not None:
        json_data = json.load(uploaded)

    if json_data:
        df_eq, df_con = parse_lucid_json(json_data)
        jc1, jc2 = st.columns(2)
        with jc1:
            st.markdown("**Equipos detectados en el JSON**")
            st.dataframe(df_eq, use_container_width=True, hide_index=True)
        with jc2:
            st.markdown("**Conexiones y Corrientes en el JSON**")
            st.dataframe(df_con, use_container_width=True, hide_index=True)
    else:
        st.info(
            f"No se encontró `Caso {caso_sel}.json` en la carpeta del repositorio. "
            "Súbelo arriba o colócalo junto a `app.py` en GitHub."
        )

# ---------- PESTAÑA 3: ANÁLISIS TÉCNICO ----------
with tab_analisis:
    st.subheader("🧠 ¿Por qué cambian la conversión y el caudal final?")
    st.markdown(
        f"""
        Con los parámetros actuales (**T₁ = {T_rxn_C:.0f} °C**, **P₁ = {P_rxn_bar:.0f} bar**, **Purga = {purga_pct:.0f}%**):

        1. **Efecto de la Purga en Casos 1 y 2:**
           - Al **disminuir la purga** (aumentar el reciclo hacia `{100 - purga_pct:.0f}%`), se recuperan más reactivos sin reaccionar ($\text{{CO}}_2$ y $\text{{H}}_2$), lo que **eleva la producción total de metanol**, pero también acumula subproductos gaseosos (especialmente $\text{{CO}}$ de la reacción RWGS) en el lazo de reciclo, lo cual tiende a **reducir la conversión por paso** en el reactor `ERV_100`.
           - Al **aumentar la purga**, la concentración de gases inertes/subproductos en el reciclo baja, pero se pierde más $\text{{CO}}_2$ y $\text{{H}}_2$ por la corriente de purga, reduciendo el **caudal final de $\text{{CH}}_3\text{{OH}}$**.
        2. **Diferencia entre Caso 1 y Caso 2 (Posición del flash y reciclo):**
           - En el **Caso 1**, el reciclo sale del flash de baja presión (`T_100`, 2 bar), por lo que la corriente recirculada entra más diluida y requiere recompresión total en `K_100`.
           - En el **Caso 2**, el reciclo se toma del flash de alta presión (`V_100`, {P_rxn_bar:.0f} bar), conservando la presión y reduciendo pérdidas antes de la expansión.
        3. **Por qué el Caso 3 destaca en conversión:**
           - El **Caso 3** no depende de la purga de reciclo; utiliza **dos etapas en serie** (`ERV_100` a {P_rxn_bar:.0f} bar y `ERV_101` a {P_rxn_2_bar:.0f} bar). Por el principio de Le Chatelier, la síntesis de metanol ($\Delta n = -2$) se ve fuertemente favorecida por el aumento de presión en la segunda etapa, logrando una conversión superior en `ERV_101`.
        """
    )

# ---------- PESTAÑA 4: CHATBOT GEMINI ----------
with tab_chat:
    st.title("💬 Chatbot con Gemini y Streamlit")
    st.markdown("Pregúntale lo que quieras al modelo oficial de Google (con el contexto de tu simulación actual).")

    # Usar el identificador oficial exacto
    MODEL_ID = "gemini-3.6-flash"

    # Inicializar el cliente de Gemini usando los secrets de Streamlit
    gemini_client = None
    try:
        gemini_client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception:
        st.error("⚠️ No se encontró la API Key en los Secrets de Streamlit.")

    # Inicializar el historial de chat en la sesión
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if st.button("🗑️ Limpiar historial del chat"):
        st.session_state.messages = []
        st.rerun()

    # Mostrar mensajes anteriores
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Capturar entrada del usuario
    if prompt := st.chat_input("¿En qué puedo ayudarte hoy?"):
        # Guardar y mostrar mensaje del usuario
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generar respuesta del asistente
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            if gemini_client is None:
                full_response = "⚠️ Configura `GEMINI_API_KEY` en Settings -> Secrets de Streamlit para activar el chatbot."
                message_placeholder.error(full_response)
            else:
                try:
                    # Contexto actual de la simulación para inyectar como system_instruction
                    contexto = (
                        f"Eres un experto en ingeniería de procesos químicos. "
                        f"Responde en español de forma clara usando estos resultados actuales de la simulación "
                        f"(EOS={eos}, F_CO2={F_CO2} kmol/h, ratio H2/CO2={ratio_H2}, T_R1={T_rxn_C}°C, "
                        f"P_R1={P_rxn_bar} bar, T_R2={T_rxn_2_C}°C, P_R2={P_rxn_2_bar} bar, Purga={purga_pct}%):\n"
                    )
                    for r in resultados:
                        if r["ok"]:
                            contexto += (
                                f"- Caso {r['caso']}: Caudal CH3OH={r['F_prod_kg_h']:.2f} kg/h, "
                                f"Pureza={r['pureza_pct']:.2f}%, X_R1={r['X1_pct']:.2f}%"
                                + (f", X_R2={r['X2_pct']:.2f}%" if r["X2_pct"] is not None else "")
                                + f", Purga={r['F_purge_kmol_h']:.2f} kmol/h.\n"
                            )

                    # Mapear el historial de Streamlit al formato que acepta la API de Gemini
                    formatted_contents = []
                    for m in st.session_state.messages:
                        role = "user" if m["role"] == "user" else "model"
                        formatted_contents.append(
                            types.Content(
                                role=role,
                                parts=[types.Part.from_text(text=m["content"])],
                            )
                        )

                    # Llamada directa al modelo usando generate_content con todo el historial de contexto
                    response = gemini_client.models.generate_content(
                        model=MODEL_ID,
                        contents=formatted_contents,
                        config=types.GenerateContentConfig(
                            system_instruction=contexto,
                        ),
                    )

                    full_response = response.text
                    message_placeholder.markdown(full_response)

                except Exception as e:
                    full_response = f"Ocurrió un error al procesar tu solicitud: {e}"
                    message_placeholder.error(full_response)

        # Guardar la respuesta del asistente en el historial de la sesión
        st.session_state.messages.append({"role": "assistant", "content": full_response})

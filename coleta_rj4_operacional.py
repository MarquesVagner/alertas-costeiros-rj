import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================
BASE_URL = "https://simcosta.furg.br"
API_KEY = os.environ.get("SIMCOSTA_API_KEY", "")  # <-- Protegida para GitHub/Streamlit Cloud
BOIA_ID = 12                                      # SiMCosta RJ-4
ARQUIVO_CLIMATOLOGIA = "climatologia_tsm_rj4.csv"

PARAMETROS = [
    "Avg_W_Tmp1",    # TSM (CTD - 0,5 m)
    "Avg_W_Tmp2",    # TSM backup (ADCP)
    "Avg_Air_Tmp",   # Temperatura do ar
    "Avg_Hmt",       # Umidade relativa (%)
    "Avg_Dew",       # Ponto de orvalho (°C)
    "Avg_Air_Press", # Pressão atmosférica (hPa)
]

HEADERS = {
    "x-api-key": API_KEY,
    "User-Agent": "Mozilla/5.0"
}

# ==========================================================
# 1. COLETA TSM + AR DA BOIA SIMCOSTA RJ-4
# ==========================================================
def coletar_rj4(dias=30):
    agora_utc = datetime.now(timezone.utc)
    time2 = int(agora_utc.timestamp())
    time1 = int((agora_utc - timedelta(days=dias)).timestamp())

    url = f"{BASE_URL}/api/intrans_data"
    query = {
        "boiaID": BOIA_ID,
        "type": "json",
        "time1": time1,
        "time2": time2,
        "params": ",".join(PARAMETROS),
    }

    resp = requests.get(url, headers=HEADERS, params=query, timeout=30)
    resp.raise_for_status()
    dados = resp.json()

    if not dados:
        raise ValueError("A API retornou vazia para a RJ-4.")

    df = pd.DataFrame(dados)
    df["dt_utc"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["data"] = df["dt_utc"].dt.tz_convert("America/Sao_Paulo").dt.date
    df = df.sort_values("dt_utc").reset_index(drop=True)

    for col in PARAMETROS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["tsm"] = (
        df["Avg_W_Tmp1"].combine_first(df["Avg_W_Tmp2"])
        if "Avg_W_Tmp2" in df.columns
        else df["Avg_W_Tmp1"]
    )

    # Filtro físico para descartar spikes irreais
    df.loc[(df["tsm"] < 14.0) | (df["tsm"] > 30.0), "tsm"] = np.nan

    # Diagnóstico das últimas 10 leituras brutas recebidas da API
    print("\n=== ÚLTIMAS 10 LEITURAS BRUTAS DA API (RJ-4) ===")
    cols_debug = [c for c in ["dt_utc", "data", "Avg_W_Tmp1", "Avg_W_Tmp2", "tsm"] if c in df.columns]
    print(df[cols_debug].tail(10).to_string(index=False))

    # Remove linhas sem TSM válida para garantir que "last" pegue sempre um número real
    df_tsm_valido = df.dropna(subset=["tsm"]).copy()

    diario = df.groupby("data").agg(
        tmax=("Avg_Air_Tmp", "max"),
        tmed=("Avg_Air_Tmp", "mean"),
        ur=("Avg_Hmt", "mean"),
        td=("Avg_Dew", "mean"),
        pressao=("Avg_Air_Press", "mean"),
    ).reset_index()

    # Usa a ÚLTIMA LEITURA válida da boia em cada dia como TSM oficial do painel
    # e salva o dia e horário exato de aquisição
    tsm_diaria = df_tsm_valido.groupby("data").agg(
        tsm=("tsm", "last"),
        ultima_aquisicao=("dt_utc", "last"),
        n_obs=("tsm", "count"),
    ).reset_index()

    tsm_diaria["ultima_aquisicao"] = (
        tsm_diaria["ultima_aquisicao"]
        .dt.tz_convert("America/Sao_Paulo")
        .dt.strftime("%d/%m/%Y %H:%M")
    )

    diario = pd.merge(diario, tsm_diaria, on="data", how="inner")
    diario = diario[diario["n_obs"] >= 1].copy()
    diario["data"] = pd.to_datetime(diario["data"])
    return diario.sort_values("data").reset_index(drop=True)

# ==========================================================
# 2. FALLBACK ATMOSFÉRICO (OPEN-METEO — SEM TOKEN)
# ==========================================================
def coletar_ar_openmeteo(lat=-22.86, lon=-43.41, dias=35):
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=temperature_2m,relative_humidity_2m,surface_pressure"
        f"&past_days={dias}&forecast_days=1"
        "&timezone=America%2FSao_Paulo"
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    dados = resp.json()["hourly"]

    df = pd.DataFrame(dados)
    df["data"] = pd.to_datetime(df["time"]).dt.normalize()

    diario = df.groupby("data").agg(
        tmax_om=("temperature_2m", "max"),
        tmed_om=("temperature_2m", "mean"),
        ur_om=("relative_humidity_2m", "mean"),
        pressao_om=("surface_pressure", "mean"),
    ).reset_index()

    a, b = 17.27, 237.7
    ur_safe = diario["ur_om"].clip(1, 100)
    gamma = np.log(ur_safe / 100.0) + (a * diario["tmed_om"]) / (b + diario["tmed_om"])
    diario["td_om"] = (b * gamma) / (a - gamma)

    return diario

# ==========================================================
# 3. CARREGAR CLIMATOLOGIA REAL (31 DIAS CIRCULAR)
# ==========================================================
def carregar_climatologia(caminho=ARQUIVO_CLIMATOLOGIA):
    df_clim = pd.read_csv(caminho)
    return df_clim.set_index("doy")["tsm_clim"].to_dict()

# ==========================================================
# 4. JUNÇÃO + CÁLCULO DAS FEATURES DO MODELO (CAPÍTULO 6)
# ==========================================================
def calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria):
    df = pd.merge(df_rj4, df_ar, on="data", how="left").sort_values("data").reset_index(drop=True)

    df["tmax"] = df["tmax"].combine_first(df["tmax_om"])
    df["tmed"] = df["tmed"].combine_first(df["tmed_om"])
    df["ur"] = df["ur"].combine_first(df["ur_om"])
    df["td"] = df["td"].combine_first(df["td_om"])
    df["pressao"] = df["pressao"].combine_first(df["pressao_om"])

    df["doy"] = df["data"].dt.dayofyear
    if isinstance(clim_tsm_diaria, (dict, pd.Series)):
        df["tsm_clim"] = df["doy"].map(clim_tsm_diaria)
    else:
        df["tsm_clim"] = clim_tsm_diaria
    df["tsm_anom"] = df["tsm"] - df["tsm_clim"]

    df["tsm_anom_lag3_mean"] = df["tsm_anom"].rolling(3, min_periods=1).mean()
    df["tsm_anom_lag6_mean"] = df["tsm_anom"].rolling(6, min_periods=1).mean()
    df["tsm_anom_lag14_mean"] = df["tsm_anom"].rolling(14, min_periods=1).mean()
    df["tsm_anom_lag21_mean"] = df["tsm_anom"].rolling(21, min_periods=1).mean()
    df["tsm_tend_3d"] = df["tsm_anom"].diff(3)

    df["thi"] = df["tmax"] + 0.36 * df["td"] + 41.5
    df["t_menos_td"] = df["tmed"] - df["td"]

    es_mar = 6.112 * np.exp((17.67 * df["tsm"]) / (df["tsm"] + 243.5))
    ea_ar = 6.112 * np.exp((17.67 * df["td"]) / (df["td"] + 243.5))
    df["vpd_mar_ar"] = es_mar - ea_ar
    df["dt_mar_ar"] = df["tsm"] - df["tmed"]

    df["t_tend_24h"] = df["tmed"].diff(1)
    df["td_tend_24h"] = df["td"].diff(1)
    df["ur_tend_24h"] = df["ur"].diff(1)

    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)

    return df

# ==========================================================
# 5. EXECUÇÃO LOCAL DE TESTE
# ==========================================================
if __name__ == "__main__":
    print("1) Coletando TSM em tempo real da boia SiMCosta RJ-4 (ID 12)...")
    df_rj4 = coletar_rj4(dias=30)

    print("\n=== ÚLTIMOS 5 DIAS CONSOLIDADOS DA BOIA (df_rj4) ===")
    print(df_rj4.tail(5).to_string(index=False))

    print("\n2) Coletando variáveis atmosféricas (fallback Open-Meteo)...")
    df_ar = coletar_ar_openmeteo(dias=35)

    print(f"3) Carregando climatologia real ({ARQUIVO_CLIMATOLOGIA})...")
    clim_dict = carregar_climatologia()

    df_feat = calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria=clim_dict)

    print(f"\nTotal de dias prontos: {len(df_feat)}")
    colunas_exibir = [
        "data", "ultima_aquisicao", "tsm", "tsm_clim", "tsm_anom",
        "tsm_anom_lag6_mean", "thi", "vpd_mar_ar", "pressao"
    ]
    print("\nÚltimos 5 dias prontos (USANDO ÚLTIMA LEITURA DA BOIA):")
    print(df_feat[colunas_exibir].tail(5).to_string(index=False))

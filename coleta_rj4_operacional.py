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

    # Remove linhas sem TSM válida para garantir que "last" e "max" peguem sempre números reais
    df_tsm_valido = df.dropna(subset=["tsm"]).copy()

    # Médias para o painel + MÁXIMAS reais do dia para o CSV (todas as variáveis atmosféricas)
    diario = df.groupby("data").agg(
        tmax=("Avg_Air_Tmp", "max"),
        tmed=("Avg_Air_Tmp", "mean"),
        ur=("Avg_Hmt", "mean"),
        ur_max=("Avg_Hmt", "max"),
        td=("Avg_Dew", "mean"),
        td_max=("Avg_Dew", "max"),
        pressao=("Avg_Air_Press", "mean"),
        pressao_max=("Avg_Air_Press", "max"),
    ).reset_index()

    # Mantém "tsm" (última leitura) para o painel e adiciona "tsm_max" (máxima real do dia) para o CSV
    tsm_diaria = df_tsm_valido.groupby("data").agg(
        tsm=("tsm", "last"),
        tsm_max=("tsm", "max"),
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

    # Calcula o ponto de orvalho horário para extrair também a máxima diária real
    a, b = 17.27, 237.7
    ur_h = df["relative_humidity_2m"].clip(1, 100)
    gamma_h = np.log(ur_h / 100.0) + (a * df["temperature_2m"]) / (b + df["temperature_2m"])
    df["td_h"] = (b * gamma_h) / (a - gamma_h)

    diario = df.groupby("data").agg(
        tmax_om=("temperature_2m", "max"),
        tmed_om=("temperature_2m", "mean"),
        ur_om=("relative_humidity_2m", "mean"),
        ur_om_max=("relative_humidity_2m", "max"),
        pressao_om=("surface_pressure", "mean"),
        pressao_om_max=("surface_pressure", "max"),
        td_om=("td_h", "mean"),
        td_om_max=("td_h", "max"),
    ).reset_index()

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

    # Valores usados pelo painel (mantidos intactos)
    df["tmax"] = df["tmax"].combine_first(df["tmax_om"])
    df["tmed"] = df["tmed"].combine_first(df["tmed_om"])
    df["ur"] = df["ur"].combine_first(df["ur_om"])
    df["td"] = df["td"].combine_first(df["td_om"])
    df["pressao"] = df["pressao"].combine_first(df["pressao_om"])

    # Máximas diárias reais das variáveis atmosféricas (para o CSV)
    df["ur_max"] = df["ur_max"].combine_first(df["ur_om_max"])
    df["td_max"] = df["td_max"].combine_first(df["td_om_max"])
    df["pressao_max"] = df["pressao_max"].combine_first(df["pressao_om_max"])

    df["doy"] = df["data"].dt.day_of_year
    if isinstance(clim_tsm_diaria, (dict, pd.Series)):
        df["tsm_clim"] = df["doy"].map(clim_tsm_diaria)
    else:
        df["tsm_clim"] = clim_tsm_diaria

    df["tsm_anom"] = df["tsm"] - df["tsm_clim"]
    df["tsm_anom_max"] = df["tsm_max"] - df["tsm_clim"]

    df["tsm_anom_lag3_mean"] = df["tsm_anom"].rolling(3, min_periods=1).mean()
    df["tsm_anom_lag6_mean"] = df["tsm_anom"].rolling(6, min_periods=1).mean()
    df["tsm_anom_lag14_mean"] = df["tsm_anom"].rolling(14, min_periods=1).mean()
    df["tsm_anom_lag21_mean"] = df["tsm_anom"].rolling(21, min_periods=1).mean()
    df["tsm_tend_3d"] = df["tsm_anom"].diff(3)

    df["thi"] = df["tmax"] + 0.36 * df["td"] + 41.5
    df["thi_max"] = df["tmax"] + 0.36 * df["td_max"] + 41.5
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
# 4B. SÉRIE HORÁRIA PARA OS GRÁFICOS (TSM RJ-4 + THI OPEN-METEO)
# ==========================================================
def coletar_serie_horaria_operacional(dias=7):
    """
    Coleta séries hora a hora (fuso America/Sao_Paulo) para os gráficos:
    - df_tsm_h: anomalia horária de TSM da boia SiMCosta RJ-4
    - df_thi_h: THI horário calculado via Open-Meteo (mesma fórmula da tese)
    """
    agora_utc = datetime.now(timezone.utc)
    time2 = int(agora_utc.timestamp())
    time1 = int((agora_utc - timedelta(days=dias)).timestamp())

    # 1) Boia SiMCosta RJ-4 (TSM a cada 30 min -> agregada por hora)
    url_boia = f"{BASE_URL}/api/intrans_data"
    query = {
        "boiaID": BOIA_ID,
        "type": "json",
        "time1": time1,
        "time2": time2,
        "params": "Avg_W_Tmp1,Avg_W_Tmp2",
    }
    resp = requests.get(url_boia, headers=HEADERS, params=query, timeout=30)
    resp.raise_for_status()
    dados = resp.json()

    if dados:
        df = pd.DataFrame(dados)
        df["dt_utc"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["data_hora"] = (
            df["dt_utc"]
            .dt.tz_convert("America/Sao_Paulo")
            .dt.floor("h")
            .dt.tz_localize(None)
        )
        for col in ["Avg_W_Tmp1", "Avg_W_Tmp2"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["tsm"] = (
            df["Avg_W_Tmp1"].combine_first(df["Avg_W_Tmp2"])
            if "Avg_W_Tmp2" in df.columns
            else df["Avg_W_Tmp1"]
        )
        df.loc[(df["tsm"] < 14.0) | (df["tsm"] > 30.0), "tsm"] = np.nan
        df = df.dropna(subset=["tsm"])

        df_tsm_h = (
            df.groupby("data_hora", as_index=False)["tsm"]
            .mean()
            .sort_values("data_hora")
            .reset_index(drop=True)
        )
        clim_dict = carregar_climatologia()
        df_tsm_h["doy"] = df_tsm_h["data_hora"].dt.day_of_year
        df_tsm_h["tsm_clim"] = df_tsm_h["doy"].map(clim_dict)
        df_tsm_h["tsm_anom"] = df_tsm_h["tsm"] - df_tsm_h["tsm_clim"]
    else:
        df_tsm_h = pd.DataFrame(columns=["data_hora", "tsm", "tsm_clim", "tsm_anom"])

    # 2) Open-Meteo (THI hora a hora até a hora atual em BRT)
    url_om = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=-22.86&longitude=-43.41"
        "&hourly=temperature_2m,relative_humidity_2m"
        f"&past_days={dias}&forecast_days=1"
        "&timezone=America%2FSao_Paulo"
    )
    resp_om = requests.get(url_om, timeout=20)
    resp_om.raise_for_status()
    dados_om = resp_om.json()["hourly"]

    df_thi_h = pd.DataFrame({
        "data_hora": pd.to_datetime(dados_om["time"]),
        "temp": pd.to_numeric(dados_om["temperature_2m"], errors="coerce"),
        "ur": pd.to_numeric(dados_om["relative_humidity_2m"], errors="coerce"),
    })

    agora_brt = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)
    df_thi_h = df_thi_h[df_thi_h["data_hora"] <= agora_brt].copy().reset_index(drop=True)

    a, b = 17.27, 237.7
    ur_safe = df_thi_h["ur"].clip(1, 100)
    gamma = np.log(ur_safe / 100.0) + (a * df_thi_h["temp"]) / (b + df_thi_h["temp"])
    df_thi_h["td"] = (b * gamma) / (a - gamma)
    df_thi_h["thi"] = df_thi_h["temp"] + 0.36 * df_thi_h["td"] + 41.5

    return df_tsm_h, df_thi_h

# ==========================================================
# 5. EXECUÇÃO LOCAL DE TESTE
# ==========================================================
if __name__ == "__main__":
    print("1) Coletando TSM em tempo real da boia SiMCosta RJ-4 (ID 12)...")
    df_rj4 = coletar_rj4(dias=30)

    print("2) Coletando variáveis atmosféricas (fallback Open-Meteo)...")
    df_ar = coletar_ar_openmeteo(dias=35)

    print(f"3) Carregando climatologia real ({ARQUIVO_CLIMATOLOGIA})...")
    clim_dict = carregar_climatologia()

    df_feat = calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria=clim_dict)

    print(f"\nTotal de dias prontos: {len(df_feat)}")
    colunas_exibir = [
        "data", "ultima_aquisicao", "tsm", "tsm_max", "tsm_anom_max",
        "tmax", "ur_max", "td_max", "pressao_max", "thi_max"
    ]
    print("\nÚltimos 5 dias prontos (MÁXIMAS DO DIA):")
    print(df_feat[colunas_exibir].tail(5).to_string(index=False))

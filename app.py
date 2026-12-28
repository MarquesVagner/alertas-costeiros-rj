import io
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st
from coleta_rj4_operacional import (
    coletar_rj4,
    coletar_ar_openmeteo,
    carregar_climatologia,
    calcular_features_completas,
)

# Import opcional do mapa de THI (se mapa_thi.py existir no repositório)
try:
    from mapa_thi import coletar_thi_rmrj, gerar_figura_mapa_thi
    TEM_MAPA_THI = True
except Exception:
    TEM_MAPA_THI = False

# ==========================================================
# CONFIGURAÇÃO DA PÁGINA
# ==========================================================
st.set_page_config(
    page_title="Painel Operacional — Boia SiMCosta RJ-4",
    page_icon="🌊",
    layout="wide",
)

# ==========================================================
# FUNÇÕES AUXILIARES DE EXPORTAÇÃO (PNG / CSV)
# ==========================================================
def fig_para_png_bytes(fig, dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def df_para_csv_bytes(df):
    return df.to_csv(index=False, sep=";", decimal=",", float_format="%.2f").encode("utf-8-sig")


# ==========================================================
# FUNÇÕES AUXILIARES DE VENTO
# ==========================================================
def graus_para_cardeal(graus):
    if pd.isna(graus):
        return "—"
    setores = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
               "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((float(graus) + 11.25) // 22.5) % 16
    return setores[idx]


@st.cache_data(ttl=1800, show_spinner=False)
def coletar_ventos_openmeteo(lat=-22.86, lon=-43.41, dias=60):
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=wind_speed_10m,wind_gusts_10m,wind_direction_10m"
        f"&past_days={dias}&forecast_days=1"
        "&wind_speed_unit=kmh"
        "&timezone=America%2FSao_Paulo"
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    dados = resp.json()["hourly"]

    df = pd.DataFrame(dados)
    df["time"] = pd.to_datetime(df["time"])
    df["data"] = df["time"].dt.normalize()

    # Converte direção para componentes u/v para média vetorial diária
    rad = np.deg2rad(df["wind_direction_10m"])
    df["u"] = -df["wind_speed_10m"] * np.sin(rad)
    df["v"] = -df["wind_speed_10m"] * np.cos(rad)

    diario = df.groupby("data").agg(
        vento_med_kmh=("wind_speed_10m", "mean"),
        vento_max_kmh=("wind_speed_10m", "max"),
        rajada_max_kmh=("wind_gusts_10m", "max"),
        u_mean=("u", "mean"),
        v_mean=("v", "mean"),
    ).reset_index()

    dir_med = (np.rad2deg(np.arctan2(-diario["u_mean"], -diario["v_mean"])) + 360) % 360
    diario["vento_dir_graus"] = dir_med
    diario["vento_dir_cardeal"] = diario["vento_dir_graus"].apply(graus_para_cardeal)

    return diario.drop(columns=["u_mean", "v_mean"]).sort_values("data").reset_index(drop=True)


# ==========================================================
# CACHE DE COLETA (30 MINUTOS) — ÚLTIMOS 60 DIAS
# ==========================================================
@st.cache_data(ttl=1800, show_spinner=False)
def carregar_dados_operacionais():
    df_rj4 = coletar_rj4(dias=60)
    df_ar = coletar_ar_openmeteo(dias=65)
    clim_dict = carregar_climatologia()
    df_feat = calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria=clim_dict)
    return df_feat


# ==========================================================
# FUNÇÃO PARA REGISTRAR TODOS OS PULSOS (ÚLTIMOS 60 DIAS)
# ==========================================================
def extrair_tabela_pulsos(df, dias=60):
    """
    Identifica todos os pulsos de anomalia positiva (tsm > tsm_clim)
    dentro dos últimos `dias` dias. Quando a TSM observada retornar
    a valor igual ou menor que a climatologia (tsm <= tsm_clim), o pulso
    é encerrado e permanece registrado na tabela.
    """
    data_limite = df["data"].max() - pd.Timedelta(days=dias)
    df_janela = df[df["data"] >= data_limite].copy().reset_index(drop=True)

    ativo_series = (df_janela["tsm"] > df_janela["tsm_clim"]).fillna(False).values
    pulsos = []
    em_pulso = False
    inicio_idx = None

    for i, flag in enumerate(ativo_series):
        if flag and not em_pulso:
            em_pulso = True
            inicio_idx = i
        elif not flag and em_pulso:
            sub = df_janela.iloc[inicio_idx:i]
            pulsos.append({
                "Início": sub["data"].iloc[0].strftime("%d/%m/%Y"),
                "Fim": sub["data"].iloc[-1].strftime("%d/%m/%Y"),
                "Duração (dias)": len(sub),
                "Anomalia Máx. (°C)": float(sub["tsm_anom"].max()),
                "Média 6d Máx. (°C)": float(sub["tsm_anom_lag6_mean"].max()),
                "Status": "Encerrado",
            })
            em_pulso = False
            inicio_idx = None

    if em_pulso and inicio_idx is not None:
        sub = df_janela.iloc[inicio_idx:]
        pulsos.append({
            "Início": sub["data"].iloc[0].strftime("%d/%m/%Y"),
            "Fim": "Em andamento",
            "Duração (dias)": len(sub),
            "Anomalia Máx. (°C)": float(sub["tsm_anom"].max()),
            "Média 6d Máx. (°C)": float(sub["tsm_anom_lag6_mean"].max()),
            "Status": "Ativo",
        })

    if not pulsos:
        return pd.DataFrame()
    return pd.DataFrame(pulsos).iloc[::-1].reset_index(drop=True)


# ==========================================================
# BARRA LATERAL
# ==========================================================
st.sidebar.title("Controles do Painel")
if st.sidebar.button("🔄 Atualizar dados agora"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption("Cache automático: 30 minutos.")

# ==========================================================
# CARREGAMENTO DOS DADOS
# ==========================================================
with st.spinner("Coletando dados dos últimos 60 dias da Boia SiMCosta RJ-4 e Open-Meteo..."):
    df_feat = carregar_dados_operacionais()
    try:
        df_ventos = coletar_ventos_openmeteo(dias=60)
    except Exception:
        df_ventos = pd.DataFrame()

if df_feat.empty:
    st.error("Não foi possível carregar dados da boia RJ-4 no momento.")
    st.stop()

hoje = df_feat.iloc[[-1]]
ontem = df_feat.iloc[[-2]] if len(df_feat) >= 2 else hoje

data_ref = hoje["data"].iloc[0].strftime("%d/%m/%Y")
data_tag = hoje["data"].iloc[0].strftime("%Y%m%d")
horario_boia = (
    hoje["ultima_aquisicao"].iloc[0]
    if "ultima_aquisicao" in hoje.columns and pd.notna(hoje["ultima_aquisicao"].iloc[0])
    else data_ref
)

tsm_atual = float(hoje["tsm"].iloc[0])
tsm_clim = float(hoje["tsm_clim"].iloc[0])
tsm_anom = float(hoje["tsm_anom"].iloc[0])
anom_6d = float(hoje["tsm_anom_lag6_mean"].iloc[0])
thi_atual = float(hoje["thi"].iloc[0])
pressao_atual = float(hoje["pressao"].iloc[0])
pressao_ontem = float(ontem["pressao"].iloc[0])
delta_pressao = pressao_atual - pressao_ontem
ur_atual = float(hoje["ur"].iloc[0])

# ==========================================================
# CABEÇALHO
# ==========================================================
st.title("Monitoramento Oceânico — RJ")
st.caption("Boia SiMCosta RJ-4 (TSM *in situ*) + Open-Meteo (Atmosfera e Ventos)")

# ==========================================================
# STATUS DO ALARME OCEÂNICO (TSM > CLIMATOLOGIA)
# ==========================================================
alarme_ativo = tsm_atual > tsm_clim
df_pulsos = extrair_tabela_pulsos(df_feat, dias=60)

st.subheader(f"🚨 Status do Alarme Oceânico (Boia SiMCosta RJ-4) — Referência: {data_ref}")

if alarme_ativo:
    pulso_atual = df_pulsos[df_pulsos["Status"] == "Ativo"].iloc[0]
    st.error(
        f"🔴 **ALARME ATIVO — TSM Acima da Climatologia na Boia RJ-4**\n\n"
        f"- **Início do pulso atual:** {pulso_atual['Início']}\n"
        f"- **Duração atual:** {pulso_atual['Duração (dias)']} dia(s) consecutivo(s)\n"
        f"- **TSM / Climatologia hoje:** {tsm_atual:.2f} °C vs. {tsm_clim:.2f} °C ({tsm_anom:+.2f} °C)\n"
        f"- **Anomalia média (6d):** {anom_6d:+.2f} °C\n"
        f"- *O pulso é encerrado automaticamente quando a TSM observada retornar a valor igual ou menor que a climatologia (≤ {tsm_clim:.2f} °C).*"
    )
else:
    st.success(
        f"🟢 **SEM ALARME — TSM Igual ou Menor que a Climatologia**\n\n"
        f"- **TSM / Climatologia hoje:** {tsm_atual:.2f} °C vs. {tsm_clim:.2f} °C ({tsm_anom:+.2f} °C)\n"
        f"- **Anomalia média (6d):** {anom_6d:+.2f} °C"
    )

st.divider()

# ==========================================================
# INDICADORES ATUAIS (OCEANO E ATMOSFERA)
# ==========================================================
st.subheader(f"Condições Atuais (Boia RJ-4 & Atmosfera) — Aquisição: {horario_boia} (BRT)")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric(
        label="TSM Observada",
        value=f"{tsm_atual:.2f} °C",
        delta=f"Climatologia: {tsm_clim:.2f} °C",
        delta_color="off",
    )

with c2:
    st.metric(
        label="Anomalia de TSM",
        value=f"{tsm_anom:+.2f} °C",
        delta=f"Média 6d: {anom_6d:+.2f} °C",
        delta_color="off",
    )

with c3:
    st.metric(
        label="THI (Calor Saturado)",
        value=f"{thi_atual:.2f}",
        delta="Limiar crítico: 83.00",
        delta_color="off",
    )

with c4:
    st.metric(
        label="Pressão Atmosférica",
        value=f"{pressao_atual:.2f} hPa",
        delta=f"{delta_pressao:+.2f} hPa em 24h | UR: {ur_atual:.2f}%",
        delta_color="off",
    )

st.divider()

# ==========================================================
# GRÁFICOS: ANOMALIA DE TSM E THI (ÚLTIMOS 60 DIAS)
# ==========================================================
st.subheader("📈 Evolução da Anomalia de TSM e THI (Últimos 60 dias)")

col_g1, col_g2 = st.columns(2)

with col_g1:
    fig_anom, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(
        df_feat["data"],
        df_feat["tsm_anom"],
        color=["#d62728" if v > 0 else "#1f77b4" for v in df_feat["tsm_anom"]],
        alpha=0.45,
        label="Anomalia diária (°C)",
    )
    ax1.plot(
        df_feat["data"],
        df_feat["tsm_anom_lag6_mean"],
        color="#ff7f0e",
        linewidth=2.2,
        label="Média móvel 6d (°C)",
    )
    ax1.axhline(0, color="black", linewidth=1, linestyle="--")
    ax1.set_title("Anomalia de TSM — Boia RJ-4")
    ax1.set_ylabel("°C")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig_anom.autofmt_xdate()
    fig_anom.tight_layout()
    st.pyplot(fig_anom, width="stretch")
    st.download_button(
        label="📥 Baixar Gráfico — Anomalia de TSM (PNG)",
        data=fig_para_png_bytes(fig_anom),
        file_name=f"grafico_anomalia_tsm_rj4_{data_tag}.png",
        mime="image/png",
    )
    plt.close(fig_anom)

with col_g2:
    fig_thi, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(
        df_feat["data"],
        df_feat["thi"],
        color="#9467bd",
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="THI diário",
    )
    ax2.axhline(83.0, color="#d62728", linewidth=1.4, linestyle="--", label="Limiar crítico (83.00)")
    ax2.fill_between(
        df_feat["data"],
        df_feat["thi"],
        83.0,
        where=(df_feat["thi"] >= 83.0),
        color="#d62728",
        alpha=0.18,
    )
    ax2.set_title("Índice de Desconforto Térmico (THI)")
    ax2.set_ylabel("THI")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig_thi.autofmt_xdate()
    fig_thi.tight_layout()
    st.pyplot(fig_thi, width="stretch")
    st.download_button(
        label="📥 Baixar Gráfico — THI (PNG)",
        data=fig_para_png_bytes(fig_thi),
        file_name=f"grafico_thi_rj4_{data_tag}.png",
        mime="image/png",
    )
    plt.close(fig_thi)

st.divider()

# ==========================================================
# MAPA ESPACIAL DE THI — FIXO NA TELA
# ==========================================================
st.subheader("🗺️ Mapa Espacial de THI (RMRJ)")

if TEM_MAPA_THI:
    try:
        with st.spinner("Gerando mapa de THI..."):
            dados_thi = coletar_thi_rmrj()
            fig_mapa = gerar_figura_mapa_thi(dados_thi)
            st.pyplot(fig_mapa, width="stretch")
            st.download_button(
                label="📥 Baixar Mapa Espacial de THI (PNG)",
                data=fig_para_png_bytes(fig_mapa),
                file_name=f"mapa_thi_rmrj_{data_tag}.png",
                mime="image/png",
            )
            plt.close(fig_mapa)
    except Exception as e:
        st.warning(f"Não foi possível gerar o mapa de THI agora: {e}")
else:
    st.info("Módulo `mapa_thi.py` não encontrado neste repositório.")

st.divider()

# ==========================================================
# JANELA DOS VENTOS (ÚLTIMOS 60 DIAS — OPEN-METEO)
# ==========================================================
st.subheader("🌬️ Janela dos Ventos (Últimos 60 dias)")

if not df_ventos.empty:
    v_hoje = df_ventos.iloc[-1]
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        st.metric("Vento Médio (hoje)", f"{v_hoje['vento_med_kmh']:.2f} km/h")
    with v2:
        st.metric("Vento Máximo (hoje)", f"{v_hoje['vento_max_kmh']:.2f} km/h")
    with v3:
        st.metric("Rajada Máxima (hoje)", f"{v_hoje['rajada_max_kmh']:.2f} km/h")
    with v4:
        st.metric(
            "Direção Predominante",
            f"{v_hoje['vento_dir_cardeal']}",
            delta=f"{v_hoje['vento_dir_graus']:.2f}°",
            delta_color="off",
        )

    fig_v, ax_v = plt.subplots(figsize=(10, 3.6))
    ax_v.plot(
        df_ventos["data"],
        df_ventos["vento_med_kmh"],
        color="#1f77b4",
        linewidth=2.0,
        label="Vento médio (km/h)",
    )
    ax_v.plot(
        df_ventos["data"],
        df_ventos["rajada_max_kmh"],
        color="#d62728",
        linewidth=1.5,
        linestyle="--",
        alpha=0.85,
        label="Rajada máxima (km/h)",
    )
    ax_v.fill_between(
        df_ventos["data"],
        df_ventos["vento_med_kmh"],
        df_ventos["rajada_max_kmh"],
        color="#d62728",
        alpha=0.08,
    )
    ax_v.set_title("Intensidade do Vento e Rajadas — Referência RJ-4")
    ax_v.set_ylabel("km/h")
    ax_v.grid(True, alpha=0.25)
    ax_v.legend(loc="upper left", fontsize=8)
    ax_v.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig_v.autofmt_xdate()
    fig_v.tight_layout()
    st.pyplot(fig_v, width="stretch")
    st.download_button(
        label="📥 Baixar Gráfico — Ventos e Rajadas (PNG)",
        data=fig_para_png_bytes(fig_v),
        file_name=f"grafico_ventos_rj4_{data_tag}.png",
        mime="image/png",
    )
    plt.close(fig_v)

    df_v_exibir = df_ventos.tail(10).sort_values("data", ascending=False).copy()
    df_v_exibir["data"] = df_v_exibir["data"].dt.strftime("%d/%m/%Y")
    st.dataframe(
        df_v_exibir,
        width="stretch",
        hide_index=True,
        column_config={
            "data": "Data",
            "vento_med_kmh": st.column_config.NumberColumn("Vento Médio (km/h)", format="%.2f"),
            "vento_max_kmh": st.column_config.NumberColumn("Vento Máx. (km/h)", format="%.2f"),
            "rajada_max_kmh": st.column_config.NumberColumn("Rajada Máx. (km/h)", format="%.2f"),
            "vento_dir_graus": st.column_config.NumberColumn("Direção (°)", format="%.2f"),
            "vento_dir_cardeal": "Setor",
        },
    )

    df_v_csv = df_ventos.sort_values("data", ascending=False).copy()
    df_v_csv["data"] = df_v_csv["data"].dt.strftime("%d/%m/%Y")
    st.download_button(
        label="📥 Baixar Tabela de Ventos — 60 dias (CSV)",
        data=df_para_csv_bytes(df_v_csv),
        file_name=f"ventos_rj4_60d_{data_tag}.csv",
        mime="text/csv",
    )
else:
    st.info("Não foi possível carregar os dados de vento no momento.")

st.divider()

# ==========================================================
# TABELA DE PULSOS REGISTRADOS (ÚLTIMOS 60 DIAS)
# ==========================================================
st.subheader("🧾 Registro de Alarmes / Pulsos de Anomalia (Últimos 60 dias)")

if not df_pulsos.empty:
    st.dataframe(
        df_pulsos,
        width="stretch",
        hide_index=True,
        column_config={
            "Anomalia Máx. (°C)": st.column_config.NumberColumn("Anomalia Máx. (°C)", format="%.2f"),
            "Média 6d Máx. (°C)": st.column_config.NumberColumn("Média 6d Máx. (°C)", format="%.2f"),
        },
    )
    st.download_button(
        label="📥 Baixar Registro de Alarmes / Pulsos — 60 dias (CSV)",
        data=df_para_csv_bytes(df_pulsos),
        file_name=f"registro_pulsos_rj4_60d_{data_tag}.csv",
        mime="text/csv",
    )
else:
    st.info("Nenhum pulso de anomalia positiva registrado nos últimos 60 dias.")

st.divider()

# ==========================================================
# SÉRIE RECENTE E EXPORTAÇÃO CSV
# ==========================================================
st.subheader("📋 Histórico Recente (Últimos 10 dias)")

colunas_tabela = [
    "data",
    "ultima_aquisicao",
    "tsm",
    "tsm_clim",
    "tsm_anom",
    "tsm_anom_lag6_mean",
    "thi",
    "pressao",
    "ur",
]
cols_existentes = [c for c in colunas_tabela if c in df_feat.columns]
df_exibir = df_feat[cols_existentes].tail(10).sort_values("data", ascending=False).copy()
df_exibir["data"] = df_exibir["data"].dt.strftime("%d/%m/%Y")

st.dataframe(
    df_exibir,
    width="stretch",
    hide_index=True,
    column_config={
        "data": "Data",
        "ultima_aquisicao": "Aquisição (BRT)",
        "tsm": st.column_config.NumberColumn("TSM (°C)", format="%.2f"),
        "tsm_clim": st.column_config.NumberColumn("Climatologia (°C)", format="%.2f"),
        "tsm_anom": st.column_config.NumberColumn("Anomalia (°C)", format="%.2f"),
        "tsm_anom_lag6_mean": st.column_config.NumberColumn("Média 6d (°C)", format="%.2f"),
        "thi": st.column_config.NumberColumn("THI", format="%.2f"),
        "pressao": st.column_config.NumberColumn("Pressão (hPa)", format="%.2f"),
        "ur": st.column_config.NumberColumn("Umidade (%)", format="%.2f%%"),
    },
)

df_hist_csv = df_feat.sort_values("data", ascending=False).copy()
df_hist_csv["data"] = df_hist_csv["data"].dt.strftime("%d/%m/%Y")
st.download_button(
    label="📥 Baixar Histórico Completo — 60 dias (CSV)",
    data=df_para_csv_bytes(df_hist_csv),
    file_name=f"historico_rj4_operacional_60d_{data_tag}.csv",
    mime="text/csv",
)

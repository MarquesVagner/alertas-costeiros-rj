import pandas as pd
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

if df_feat.empty:
    st.error("Não foi possível carregar dados da boia RJ-4 no momento.")
    st.stop()

hoje = df_feat.iloc[[-1]]
ontem = df_feat.iloc[[-2]] if len(df_feat) >= 2 else hoje

data_ref = hoje["data"].iloc[0].strftime("%d/%m/%Y")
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
st.caption("Boia SiMCosta RJ-4 (TSM *in situ*) + Open-Meteo (Atmosfera)")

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
            plt.close(fig_mapa)
    except Exception as e:
        st.warning(f"Não foi possível gerar o mapa de THI agora: {e}")
else:
    st.info("Módulo `mapa_thi.py` não encontrado neste repositório.")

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

csv_bytes = df_feat.to_csv(index=False, sep=";", decimal=",", float_format="%.2f").encode("utf-8-sig")
st.download_button(
    label="📥 Baixar histórico completo — 60 dias (CSV)",
    data=csv_bytes,
    file_name="historico_rj4_operacional_60d.csv",
    mime="text/csv",
)

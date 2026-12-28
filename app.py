import pandas as pd
import streamlit as st
from coleta_rj4_operacional import (
    coletar_rj4,
    coletar_ar_openmeteo,
    carregar_climatologia,
    calcular_features_completas,
)

# ==========================================================
# CONFIGURAÇÃO DA PÁGINA
# ==========================================================
st.set_page_config(
    page_title="Painel Operacional — Boia SiMCosta RJ-4",
    page_icon="🌊",
    layout="wide",
)

# ==========================================================
# CACHE DE COLETA (30 MINUTOS)
# ==========================================================
@st.cache_data(ttl=1800, show_spinner=False)
def carregar_dados_operacionais():
    df_rj4 = coletar_rj4(dias=30)
    df_ar = coletar_ar_openmeteo(dias=35)
    clim_dict = carregar_climatologia()
    df_feat = calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria=clim_dict)
    return df_feat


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
with st.spinner("Coletando dados da Boia SiMCosta RJ-4 e Open-Meteo..."):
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
# STATUS DO ALARME OCEÂNICO (BASEADO NA ANOMALIA PERSISTENTE)
# ==========================================================
alarme_ativo = anom_6d > 0

st.subheader(f"🚨 Status do Alarme Oceânico (Boia SiMCosta RJ-4) — Referência: {data_ref}")

if alarme_ativo:
    # Mantém o pulso contínuo enquanto a anomalia média de 6 dias permanecer > 0
    ativos = (df_feat["tsm_anom_lag6_mean"] > 0).values
    duracao = 0
    for val in reversed(ativos):
        if val:
            duracao += 1
        else:
            break
    data_inicio = df_feat.iloc[-duracao]["data"].strftime("%d/%m/%Y")

    st.error(
        f"🔴 **ALARME ATIVO — Anomalia Positiva Persistente na Boia RJ-4**\n\n"
        f"- **Início do pulso atual:** {data_inicio}\n"
        f"- **Duração atual:** {duracao} dia(s) consecutivo(s)\n"
        f"- **Anomalia média (6d):** {anom_6d:+.2f} °C\n"
        f"- **TSM / Climatologia hoje:** {tsm_atual:.2f} °C vs. {tsm_clim:.2f} °C ({tsm_anom:+.2f} °C)\n"
        f"- *O pulso permanece ativo mesmo com oscilações diárias pontuais e só é encerrado quando a anomalia deixar de existir (média 6d ≤ 0,00 °C).*"
    )
else:
    st.success(
        f"🟢 **SEM ALARME — Anomalia Positiva Encerrada**\n\n"
        f"- **Anomalia média (6d):** {anom_6d:+.2f} °C\n"
        f"- **TSM / Climatologia hoje:** {tsm_atual:.2f} °C vs. {tsm_clim:.2f} °C ({tsm_anom:+.2f} °C)"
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
    label="📥 Baixar histórico completo (CSV)",
    data=csv_bytes,
    file_name="historico_rj4_operacional.csv",
    mime="text/csv",
)

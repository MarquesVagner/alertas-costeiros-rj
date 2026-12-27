import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from mapa_thi import coletar_thi_rmrj, gerar_figura_mapa_thi

# Importa o pipeline já validado em tempo real
from coleta_rj4_operacional import (
    coletar_rj4,
    coletar_ar_openmeteo,
    carregar_climatologia,
    calcular_features_completas,
)

# ==============================================================================
# CONFIGURAÇÕES E CONSTANTES
# ==============================================================================
st.set_page_config(
    page_title="Monitoramento Costeiro RJ — Alarme de Anomalia Oceânica",
    page_icon="🌊",
    layout="wide",
)

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
LIMIAR_THI = 83.0
LIMIAR_ANOM_TSM = 0.0  # > 0 °C arma o alarme; <= 0 °C desarma

# ==============================================================================
# CARREGAMENTO DE DADOS (COM CACHE)
# ==============================================================================
@st.cache_data(ttl=1800)  # Atualiza automaticamente a cada 30 minutos
def obter_dados_atualizados():
    df_rj4 = coletar_rj4(dias=30)
    df_ar = coletar_ar_openmeteo(dias=35)
    clim_dict = carregar_climatologia(os.path.join(PASTA_PROJETO, "climatologia_tsm_rj4.csv"))
    return calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria=clim_dict)

@st.cache_data(ttl=1800)  # Atualiza o mapa de THI a cada 30 minutos
def obter_thi_espacial():
    return coletar_thi_rmrj()

# ==============================================================================
# LÓGICA DO ALARME POR ANOMALIA DE TSM (BOIA SIMCOSTA RJ-4)
# ==============================================================================
def diagnosticar_alarme_anomalia(df, limiar=0.0):
    """
    Verifica se a boia RJ-4 está com anomalia positiva de TSM no dia mais recente.
    Se estiver ativa, encontra a data de início do episódio consecutivo atual.
    """
    df_ord = df.sort_values("data").dropna(subset=["tsm_anom"]).reset_index(drop=True)
    if df_ord.empty:
        return False, None, None, 0, 0.0

    ultimo_idx = len(df_ord) - 1
    anom_atual = float(df_ord.loc[ultimo_idx, "tsm_anom"])
    data_atual = df_ord.loc[ultimo_idx, "data"]

    if anom_atual <= limiar:
        return False, None, data_atual, 0, anom_atual

    # Volta no tempo até encontrar o início do pulso positivo consecutivo
    idx_inicio = ultimo_idx
    while idx_inicio > 0 and float(df_ord.loc[idx_inicio - 1, "tsm_anom"]) > limiar:
        idx_inicio -= 1

    data_inicio = df_ord.loc[idx_inicio, "data"]
    dias_ativos = int((data_atual - data_inicio).days) + 1
    return True, data_inicio, data_atual, dias_ativos, anom_atual


def status_janela(data_atual, data_ini, data_fim):
    """Retorna o rótulo de acompanhamento da janela em relação à data de hoje."""
    if data_atual < data_ini:
        dias_faltam = (data_ini - data_atual).days
        return f"⏳ Em {dias_faltam}d"
    elif data_ini <= data_atual <= data_fim:
        return "🔴 EM ANDAMENTO"
    else:
        return "✅ Encerrada"

# ==============================================================================
# INTERFACE PRINCIPAL
# ==============================================================================
st.title("🌊 Monitoramento Costeiro e Alarme Oceânico — RJ")
st.markdown("**Projeto de tese** — Doutorando **Vagner Luiz de Jesus Marques** | Departamento de Meteorologia — **UFRJ**")
st.caption("Boia SiMCosta RJ-4 (TSM *in situ*) + Open-Meteo (Atmosfera)")

with st.sidebar:
    st.header("Controles")
    if st.button("🔄 Atualizar dados agora"):
        st.cache_data.clear()
        st.rerun()
    st.markdown("---")
    st.markdown("**Critérios do painel:**")
    st.markdown(f"- Disparo do alarme: `Anomalia de TSM > {LIMIAR_ANOM_TSM:.1f} °C`")
    st.markdown("- Desarme do alarme: `Anomalia de TSM ≤ 0,0 °C`")
    st.markdown(f"- Limiar crítico de THI: `{LIMIAR_THI:.0f}`")

try:
    df_feat = obter_dados_atualizados()
except Exception as e:
    st.error(f"Erro ao coletar dados: {e}")
    st.stop()

# Última observação válida (hoje) e tendência de pressão em 24h
hoje = df_feat.iloc[[-1]]
data_base = hoje["data"].iloc[0]
data_ref = data_base.strftime("%d/%m/%Y")

pressao_hoje = float(hoje["pressao"].iloc[0])
if len(df_feat) >= 2:
    pressao_ontem = float(df_feat["pressao"].iloc[-2])
    pressao_tend_24h = pressao_hoje - pressao_ontem
else:
    pressao_tend_24h = 0.0

# Diagnóstico do alarme da boia
alarme_ativo, data_inicio_anom, data_atual_anom, dias_ativos, anom_atual = diagnosticar_alarme_anomalia(
    df_feat, limiar=LIMIAR_ANOM_TSM
)

# ==============================================================================
# SEÇÃO DO ALARME DE ANOMALIA OCEÂNICA (BOIA SIMCOSTA RJ-4)
# ==============================================================================
st.subheader(f"🚨 Status do Alarme Oceânico (Boia SiMCosta RJ-4) — Referência: {data_ref}")

if alarme_ativo:
    dia_atual_episodio = (data_atual_anom - data_inicio_anom).days + 1
    st.error(
        f"**🔴 ALARME ATIVO — Anomalia Positiva de TSM na Boia RJ-4**  \n"
        f"- **Início da anomalia:** `{data_inicio_anom.strftime('%d/%m/%Y')}`  \n"
        f"- **Duração atual:** `{dias_ativos} dia(s)` consecutivo(s) (Dia `D+{dia_atual_episodio - 1}` do episódio)  \n"
        f"- **Anomalia de hoje:** `{anom_atual:+.2f} °C`  \n"
        f"- *O alarme permanecerá ativo e será desarmado automaticamente quando a anomalia retornar a ≤ 0,0 °C.*",
        icon="🚨",
    )

    st.markdown("#### 📅 Janelas de Eventos Esperados (a partir do início da anomalia)")

    janelas = [
        ("Chuva Intensa (Curto Prazo)", "D+1 a D+3", 1, 3, "Pré-condicionamento convectivo imediato (requer gatilho atmosférico)."),
        ("Chuva Intensa (Médio Prazo)", "D+4 a D+6", 4, 6, "Janela semanal de risco pluviométrico (pico em Lag -6)."),
        ("Zona de Transição", "D+7 a D+10", 7, 10, "Atraso de gatilho sinótico ou rampa de recarga evaporativa."),
        ("Calor Saturado (THI ≥ 83)", "D+11 a D+20", 11, 20, "Recarga evaporativa madura e desconforto térmico crítico."),
    ]

    cols_j = st.columns(4)
    for col, (titulo, tag, d_ini, d_fim, desc) in zip(cols_j, janelas):
        dt_ini = data_inicio_anom + pd.Timedelta(days=d_ini)
        dt_fim = data_inicio_anom + pd.Timedelta(days=d_fim)
        st_txt = status_janela(data_atual_anom, dt_ini, dt_fim)
        with col.container(border=True):
            st.markdown(f"**{titulo}**")
            st.caption(f"{tag} • **{st_txt}**")
            st.markdown(f"**{dt_ini.strftime('%d/%m')} a {dt_fim.strftime('%d/%m/%Y')}**")
            st.caption(desc)
else:
    st.success(
        f"**🟢 ALARME DESARMADO — Sem Anomalia Positiva de TSM na Boia RJ-4**  \n"
        f"A anomalia de TSM registrada em `{data_ref}` é de **`{anom_atual:+.2f} °C`** (abaixo ou igual ao limite de `0,0 °C`). "
        f"O alarme será rearmado automaticamente assim que a boia registrar novo aquecimento anômalo.",
        icon="✅",
    )

st.markdown("---")

# --- INDICADORES ATUAIS (OCEANO E ATMOSFERA) ---
st.subheader("Condições Atuais (Boia RJ-4 & Atmosfera)")
m1, m2, m3, m4 = st.columns(4)
m1.metric("TSM Observada", f"{hoje['tsm'].iloc[0]:.2f} °C", f"Climatologia: {hoje['tsm_clim'].iloc[0]:.2f} °C")
m2.metric("Anomalia de TSM", f"{anom_atual:+.2f} °C", f"Média 6d: {hoje['tsm_anom_lag6_mean'].iloc[0]:+.2f} °C")
m3.metric("THI (Calor Saturado)", f"{hoje['thi'].iloc[0]:.1f}", f"Limiar crítico: {LIMIAR_THI:.0f}")
m4.metric("Pressão Atmosférica", f"{pressao_hoje:.1f} hPa", f"{pressao_tend_24h:+.1f} hPa em 24h | UR: {hoje['ur'].iloc[0]:.0f}%")

st.markdown("---")

# --- GRÁFICOS DOS ÚLTIMOS 30 DIAS ---
st.subheader("Evolução nos Últimos 30 Dias")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)

# Painel 1: TSM vs Climatologia
ax1.plot(df_feat["data"], df_feat["tsm"], color="#2980b9", linewidth=2.0, label="TSM observada (RJ-4)")
ax1.plot(df_feat["data"], df_feat["tsm_clim"], color="#7f8c8d", linestyle="--", linewidth=1.4, label="Climatologia 31d")
ax1.fill_between(
    df_feat["data"], df_feat["tsm_clim"], df_feat["tsm"],
    where=(df_feat["tsm"] >= df_feat["tsm_clim"]),
    color="#e74c3c", alpha=0.25, label="Anomalia positiva"
)
ax1.fill_between(
    df_feat["data"], df_feat["tsm_clim"], df_feat["tsm"],
    where=(df_feat["tsm"] < df_feat["tsm_clim"]),
    color="#3498db", alpha=0.25, label="Anomalia negativa"
)
if alarme_ativo and data_inicio_anom is not None:
    ax1.axvline(data_inicio_anom, color="#c0392b", linestyle="-.", linewidth=1.4, label=f"Início da anomalia ({data_inicio_anom.strftime('%d/%m')})")
ax1.set_ylabel("TSM (°C)")
ax1.legend(loc="upper left", ncol=2, frameon=True)
ax1.grid(alpha=0.25)

# Painel 2: THI diário
ax2.plot(df_feat["data"], df_feat["thi"], color="#d35400", linewidth=2.0, label="THI diário")
ax2.axhline(LIMIAR_THI, color="#c0392b", linestyle=":", linewidth=1.4, label=f"Limiar crítico ({LIMIAR_THI:.0f})")
ax2.fill_between(
    df_feat["data"], LIMIAR_THI, df_feat["thi"],
    where=(df_feat["thi"] >= LIMIAR_THI),
    color="#e74c3c", alpha=0.35
)
ax2.set_ylabel("THI")
ax2.set_xlabel("Data")
ax2.legend(loc="upper left", frameon=True)
ax2.grid(alpha=0.25)

ax2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
plt.setp(ax2.get_xticklabels(), rotation=25, ha="right")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

with st.expander("Ver tabela completa dos últimos 10 dias"):
    cols_tabela = ["data", "tsm", "tsm_clim", "tsm_anom", "tsm_anom_lag6_mean", "thi", "vpd_mar_ar", "pressao"]
    df_exibir = df_feat[cols_tabela].tail(10).reset_index(drop=True).copy()
    df_exibir["data"] = df_exibir["data"].dt.strftime("%d/%m/%Y")
    st.dataframe(
        df_exibir.style.format({
            "tsm": "{:.2f}",
            "tsm_clim": "{:.2f}",
            "tsm_anom": "{:+.2f}",
            "tsm_anom_lag6_mean": "{:+.2f}",
            "thi": "{:.1f}",
            "vpd_mar_ar": "{:.2f}",
            "pressao": "{:.1f}",
        }),
        use_container_width=True,
    )

# ==============================================================================
# MAPA ESPACIAL DE THI — REGIÃO METROPOLITANA DO RJ
# ==============================================================================
st.markdown("---")
st.subheader("🗺️ Mapa Espacial de THI — Região Metropolitana do RJ")
st.caption(
    "Temperatura e umidade relativa coletadas em tempo real (Open-Meteo) "
    "com interpolação suavizada (RBF + filtro Gaussiano)."
)

try:
    df_thi_mapa = obter_thi_espacial()
    fig_mapa = gerar_figura_mapa_thi(df_thi_mapa, limiar_thi=LIMIAR_THI)
    st.pyplot(fig_mapa)
    plt.close(fig_mapa)

    with st.expander("Ver tabela dos pontos e exportar dados (CSV)"):
        df_thi_exp = (
            df_thi_mapa[["nome", "lat", "lon", "temp_c", "ur_pct", "thi", "horario"]]
            .sort_values("thi", ascending=False)
            .reset_index(drop=True)
            .copy()
        )
        df_thi_exp["status"] = df_thi_exp["thi"].apply(
            lambda x: "CRÍTICO" if x >= LIMIAR_THI else "Normal"
        )

        st.dataframe(
            df_thi_exp.style.format({
                "lat": "{:.3f}",
                "lon": "{:.3f}",
                "temp_c": "{:.1f} °C",
                "ur_pct": "{:.0f}%",
                "thi": "{:.1f}",
            }),
            use_container_width=True,
        )

        # Exportação CSV no padrão brasileiro (; e ,) para abrir corretamente no Excel
        csv_thi = df_thi_exp.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
        carimbo = df_thi_exp["horario"].iloc[0].replace(" ", "_").replace(":", "h")
        st.download_button(
            label="📥 Baixar tabela de THI (CSV para Excel)",
            data=csv_thi,
            file_name=f"thi_rmrj_{carimbo}.csv",
            mime="text/csv",
        )
except Exception as e:
    st.warning(f"Não foi possível carregar o mapa de THI agora: {e}")

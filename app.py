import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from modelo_1d import estimar_forcantes_futuras, simular_coluna_1d_serie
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
    page_title="Monitoramento Costeiro RJ — Tempo Real",
    page_icon="🌊",
    layout="wide",
)

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
LIMIAR_THI = 83.0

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
# INTERFACE PRINCIPAL
# ==============================================================================
st.title("🌊 Monitoramento Costeiro — Rio de Janeiro")
st.markdown("**Projeto de tese** — Doutorando **Vagner Luiz de Jesus Marques** | Departamento de Meteorologia — **UFRJ**")
st.caption("Boia SiMCosta RJ-4 (TSM *in situ*) + Open-Meteo (Atmosfera)")

with st.sidebar:
    st.header("Controles")
    if st.button("🔄 Atualizar dados agora"):
        st.cache_data.clear()
        st.rerun()
    st.markdown("---")
    st.markdown("**Parâmetro de referência:**")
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

# --- INDICADORES ATUAIS (OCEANO E ATMOSFERA) ---
st.subheader(f"Condições Atuais (Boia RJ-4 & Atmosfera) — Referência: {data_ref}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("TSM Observada", f"{hoje['tsm'].iloc[0]:.2f} °C", f"Climatologia: {hoje['tsm_clim'].iloc[0]:.2f} °C")
m2.metric("Anomalia de TSM", f"{hoje['tsm_anom'].iloc[0]:+.2f} °C", f"Média 6d: {hoje['tsm_anom_lag6_mean'].iloc[0]:+.2f} °C")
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
# MODELO CONCEITUAL 1D — PROJEÇÃO FÍSICA EM TEMPO REAL
# ==============================================================================
st.markdown("---")
st.subheader("🧪 Modelo Conceitual 1D — Projeção Física em Tempo Real")
st.caption(
    "Simulação horária de coluna única forçada pela tendência linear recente "
    "de TSM, Pressão Atmosférica e VPD mar-ar coletados pela boia RJ-4 e Open-Meteo."
)

ctrl1, ctrl2 = st.columns(2)
with ctrl1:
    n_tend = st.slider(
        "Dias recentes para calcular a tendência",
        min_value=2, max_value=10, value=8,
    )
with ctrl2:
    n_fut = st.slider(
        "Dias futuros a simular",
        min_value=1, max_value=5, value=1,
    )

colunas_1d = ["data", "tsm", "pressao", "vpd_mar_ar"]
if all(c in df_feat.columns for c in colunas_1d) and len(df_feat) >= n_tend:
    df_futuro = estimar_forcantes_futuras(
        df_feat[colunas_1d].dropna(),
        n_dias_tendencia=n_tend,
        n_dias_futuro=n_fut,
    )
    sim_fut = simular_coluna_1d_serie(df_futuro)

    # Métricas rápidas
    k1, k2, k3 = st.columns(3)
    k1.metric("THI Máximo Projetado", f"{sim_fut['THI'].max():.1f}", f"Limiar crítico: {LIMIAR_THI:.0f}")
    k2.metric("Chuva Acumulada Projetada", f"{sim_fut['chuva_acum_mm'].iloc[-1]:.2f} mm")
    k3.metric("TSM Média Projetada", f"{df_futuro['tsm'].mean():.2f} °C")

    # Gráfico com todas as horas no eixo X e data da simulação
    fig_1d, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True)

    ax1.plot(sim_fut["hora"], sim_fut["tsm_forcante"], color="#2980b9", lw=2, label="TSM projetada (tendência)")
    ax1.set_ylabel("TSM (°C)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25)

    ax2.plot(sim_fut["hora"], sim_fut["THI"], color="#d35400", lw=2, label="THI simulado")
    ax2.axhline(LIMIAR_THI, color="#c0392b", ls=":", lw=1.4, label=f"Limiar crítico ({LIMIAR_THI:.0f})")
    ax2.set_ylabel("THI")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(alpha=0.25)

    ax3.plot(sim_fut["hora"], sim_fut["chuva_acum_mm"], color="#1f618d", lw=2, label="Chuva acumulada (mm)")
    ax3.set_ylabel("Chuva acum. (mm)")
    ax3.legend(loc="upper left", frameon=True)
    ax3.grid(alpha=0.25)

    total_horas = int(n_fut * 24)
    passo_tick = 1 if n_fut <= 2 else 2
    ticks_horas = np.arange(0, total_horas, passo_tick)
    ax3.set_xticks(ticks_horas)
    ax3.set_xticklabels([f"{h % 24:02d}h" for h in ticks_horas], rotation=90, fontsize=7)

    if n_fut == 1:
        titulo_x = f"Hora do dia — Data da simulação: {df_futuro['data'].iloc[0]}"
    else:
        titulo_x = f"Horas do dia — Período da simulação: {df_futuro['data'].iloc[0]} a {df_futuro['data'].iloc[-1]}"
    ax3.set_xlabel(titulo_x, fontsize=10, fontweight="bold")

    for ax in (ax1, ax2, ax3):
        for h_div in range(24, total_horas, 24):
            ax.axvline(h_div, color="gray", ls=":", alpha=0.6)

    ax3.set_xlim(0, total_horas - 1)
    fig_1d.tight_layout()
    st.pyplot(fig_1d)
    plt.close(fig_1d)

    with st.expander("Ver tabela das forçantes projetadas (TSM, Pressão e VPD)"):
        st.dataframe(
            df_futuro.style.format({
                "tsm": "{:.2f}",
                "pressao": "{:.1f}",
                "vpd_mar_ar": "{:.2f}",
            }),
            use_container_width=True,
        )
else:
    st.warning("Dados insuficientes ou colunas ausentes em `df_feat` para rodar o modelo 1D.")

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

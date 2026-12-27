import os
import joblib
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
# CONFIGURAÇÕES E CONSTANTES DOS MODELOS
# ==============================================================================
st.set_page_config(
    page_title="Monitoramento Costeiro RJ — Alertas em Tempo Real",
    page_icon="🌊",
    layout="wide",
)

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))

FEATURES_CHUVA = [
    "tsm_anom", "tsm_anom_lag3_mean", "tsm_anom_lag6_mean", "tsm_tend_3d",
    "vpd_mar_ar", "dt_mar_ar", "td", "thi", "t_menos_td",
    "t_tend_24h", "td_tend_24h", "ur_tend_24h", "doy_sin", "doy_cos",
]
FEATURES_CALOR = FEATURES_CHUVA + ["tsm_anom_lag14_mean", "tsm_anom_lag21_mean"]

LIMIAR_CHUVA_IMED = 0.60   # D+1 a D+3
LIMIAR_CHUVA_SEM = 0.60    # D+4 a D+6
LIMIAR_CALOR = 0.60        # D+11 a D+20
LIMIAR_THI = 83.0

# ==============================================================================
# CARREGAMENTO DE MODELOS E DADOS (COM CACHE)
# ==============================================================================
@st.cache_resource
def carregar_modelos():
    m_chuva_imed = joblib.load(os.path.join(PASTA_PROJETO, "modelo_chuva_d1_d3.joblib"))
    m_chuva_sem = joblib.load(os.path.join(PASTA_PROJETO, "modelo_chuva_d4_d6.joblib"))
    m_calor = joblib.load(os.path.join(PASTA_PROJETO, "modelo_calor_d11_d20.joblib"))
    return m_chuva_imed, m_chuva_sem, m_calor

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
# LÓGICA FÍSICA DE PRIORIDADE / HIERARQUIA ENTRE EVENTOS
# ==============================================================================
def avaliar_cenario_dominante(p_imed, p_sem, p_calor):
    alerta_imed = p_imed >= LIMIAR_CHUVA_IMED
    alerta_sem = p_sem >= LIMIAR_CHUVA_SEM
    alerta_calor = p_calor >= LIMIAR_CALOR

    if alerta_imed and alerta_calor:
        return (
            "warning",
            f"**Cenário mais provável (hierarquia física): Chuva Extrema Imediata (D+1 a D+3 — {p_imed*100:.1f}%)**  \n"
            f"Embora o modelo de **Calor Saturado (D+11 a D+20)** também esteja ativo ({p_calor*100:.1f}%), "
            f"a ocorrência prévia de chuva tende a **aliviar/mitigar o estresse térmico** no curto prazo ao "
            f"consumir energia atmosférica e resfriar a superfície. O risco de calor saturado deve ser "
            f"**reavaliado após o episódio de precipitação**."
        )
    elif alerta_imed:
        return (
            "error",
            f"**Cenário mais provável: Chuva Extrema Imediata (D+1 a D+3 — {p_imed*100:.1f}%)**  \n"
            f"Sinal convectivo/pré-condicionamento imediato dominante. Baixo risco simultâneo de calor saturado persistente."
        )
    elif alerta_sem and alerta_calor:
        return (
            "warning",
            f"**Cenário mais provável: Chuva Extrema Semanal (D+4 a D+6 — {p_sem*100:.1f}%) precedendo Calor Saturado**  \n"
            f"A precipitação prevista para o médio prazo tende a **interromper temporariamente** a escalada térmica "
            f"({p_calor*100:.1f}% para D+11 a D+20). Caso a chuva não se confirme, o cenário favorece a consolidação do calor saturado."
        )
    elif alerta_sem:
        return (
            "warning",
            f"**Cenário mais provável: Chuva Extrema Semanal (D+4 a D+6 — {p_sem*100:.1f}%)**  \n"
            f"Pré-condicionamento semanal ativo em evolução. Monitorar transição para a janela imediata (D+1 a D+3)."
        )
    elif alerta_calor:
        return (
            "error",
            f"**Cenário mais provável: Calor Saturado (D+11 a D+20 — {p_calor*100:.1f}%)**  \n"
            f"Sem alerta de chuva nas janelas de curto e médio prazo para mitigar o aquecimento, "
            f"o ambiente favorece **recarga evaporativa contínua** e desconforto térmico crítico."
        )
    else:
        return (
            "success",
            "**Cenário atual: Normalidade / Baixo risco de extremos**  \n"
            "Nenhuma das janelas operacionais ultrapassou o limiar de alerta no momento."
        )

# ==============================================================================
# COMUNICAÇÃO PÚBLICA: JANELA DE DATAS E AÇÕES PREVENTIVAS
# ==============================================================================
def exibir_orientacoes_populacao(data_base, p_imed, p_sem, p_calor):
    alerta_imed = p_imed >= LIMIAR_CHUVA_IMED
    alerta_sem = p_sem >= LIMIAR_CHUVA_SEM
    alerta_calor = p_calor >= LIMIAR_CALOR

    st.subheader("📢 Orientação à População e Ações Preventivas")

    if not (alerta_imed or alerta_sem or alerta_calor):
        st.success(
            "**Sem alertas ativos no momento.**  \n"
            "As condições observadas não indicam risco elevado de chuvas extremas ou calor saturado "
            "para as próximas janelas. Mantenha o acompanhamento regular das atualizações."
        )
        return

    # --- ALERTA DE CHUVA EXTREMA ---
    if alerta_imed or alerta_sem:
        janelas_chuva = []
        if alerta_imed:
            ini = (data_base + pd.Timedelta(days=1)).strftime("%d/%m/%Y")
            fim = (data_base + pd.Timedelta(days=3)).strftime("%d/%m/%Y")
            janelas_chuva.append(f"**{ini} a {fim}** (curto prazo, {p_imed*100:.1f}%)")
        if alerta_sem:
            ini = (data_base + pd.Timedelta(days=4)).strftime("%d/%m/%Y")
            fim = (data_base + pd.Timedelta(days=6)).strftime("%d/%m/%Y")
            janelas_chuva.append(f"**{ini} a {fim}** (médio prazo, {p_sem*100:.1f}%)")

        texto_janelas_chuva = " e ".join(janelas_chuva)

        with st.container(border=True):
            st.markdown(f"### 🌧️ Atenção para Chuvas Extremas")
            st.markdown(f"**Período esperado do evento:** {texto_janelas_chuva}")
            st.markdown(
                """
                **Ações preventivas recomendadas:**
- **Limpeza e drenagem:** Realizar limpeza e vistoria de bueiros, ralos, calhas e galerias de drenagem; evitar o descarte de lixo em vias públicas e encostas.
- **Segurança em encostas e áreas de risco:** Moradores de áreas sujeitas a deslizamentos ou alagamentos devem observar sinais de risco (rachaduras em paredes, postes/árvores inclinadas, água barrenta descendo o morro) e acionar a Defesa Civil (199).
- **Mobilidade e trânsito:** Evitar atravessar ruas alagadas a pé ou de carro e redobrar a atenção em vias sujeitas a enxurradas.
- **Acompanhamento oficial:** Ficar atento aos avisos e sirenes da Defesa Civil e do Alerta Rio.
                """
            )

    # --- ALERTA DE CALOR SATURADO ---
    if alerta_calor:
        ini_c = (data_base + pd.Timedelta(days=11)).strftime("%d/%m/%Y")
        fim_c = (data_base + pd.Timedelta(days=20)).strftime("%d/%m/%Y")

        with st.container(border=True):
            st.markdown(f"### 🌡️ Atenção para Calor Extremo (Abafado / Saturado)")
            st.markdown(f"**Período esperado do evento:** **{ini_c} a {fim_c}** (médio a longo prazo, {p_calor*100:.1f}%)")
            st.markdown(
                """
                **Ações preventivas recomendadas:**
- **Saúde e serviços públicos:** Alerta preventivo a postos de saúde, hospitais e equipes de atenção básica para possível aumento de casos de desidratação, exaustão térmica e agravamento de doenças cardiovasculares ou respiratórias.
- **Atividades ao ar livre:** Evitar exercícios físicos intensos e exposição prolongada ao sol nos horários mais quentes (entre 10h e 16h); usar roupas leves, protetor solar e buscar sombra/ambientes ventilados.
- **Hidratação contínua:** Ingerir água com frequência, mesmo sem sentir sede, e dar atenção redobrada a **idosos, crianças, gestantes e trabalhadores externos**.
- **Cuidado com animais:** Garantir água fresca e local sombreado para pets; evitar passeios com o asfalto quente.
                """
            )

    st.caption(
        "ℹ️ *Aviso: Ferramenta experimental de pesquisa acadêmica (UFRJ). As datas acima indicam a janela "
        "estatística de maior probabilidade com base nas condições de hoje. Em situações de emergência, siga "
        "sempre as orientações oficiais da Defesa Civil (199) e do Corpo de Bombeiros (193).*"
    )

# ==============================================================================
# INTERFACE PRINCIPAL
# ==============================================================================
st.title("🌊 Monitoramento Costeiro e Alertas de Extremos — RJ")
st.markdown("**Projeto de tese** — Doutorando **Vagner Luiz de Jesus Marques** | Departamento de Meteorologia — **UFRJ**")
st.caption("Boia SiMCosta RJ-4 (TSM *in situ*) + Open-Meteo (Atmosfera) | Modelos Random Forest")

with st.sidebar:
    st.header("Controles")
    if st.button("🔄 Atualizar dados agora"):
        st.cache_data.clear()
        st.rerun()
    st.markdown("---")
    st.markdown("**Limiares de alerta:**")
    st.markdown(f"- Chuva D+1 a D+3: `{LIMIAR_CHUVA_IMED:.0%}`")
    st.markdown(f"- Chuva D+4 a D+6: `{LIMIAR_CHUVA_SEM:.0%}`")
    st.markdown(f"- Calor Saturado D+11 a D+20: `{LIMIAR_CALOR:.0%}`")

try:
    m_chuva_imed, m_chuva_sem, m_calor = carregar_modelos()
    df_feat = obter_dados_atualizados()
except Exception as e:
    st.error(f"Erro ao carregar modelos ou coletar dados: {e}")
    st.stop()

# Última observação válida (hoje)
hoje = df_feat.iloc[[-1]]
data_base = hoje["data"].iloc[0]
data_ref = data_base.strftime("%d/%m/%Y")

X_chuva = hoje[FEATURES_CHUVA].fillna(0)
X_calor = hoje[FEATURES_CALOR].fillna(0)

prob_imed = float(m_chuva_imed.predict_proba(X_chuva)[0, 1])
prob_sem = float(m_chuva_sem.predict_proba(X_chuva)[0, 1])
prob_calor = float(m_calor.predict_proba(X_calor)[0, 1])

st.subheader(f"Painel de Alertas — Referência: {data_ref}")

# --- 3 CARTÕES DE ALERTA (SEM CORTE DE TEXTO E COM TEXTO CLARO) ---
c1, c2, c3 = st.columns(3)

def exibir_cartao(col, titulo, prob, limiar):
    ativo = prob >= limiar
    if ativo:
        status_html = "<span style='color:#c0392b; font-weight:700;'>🔴 ALERTA ATIVO</span>"
        delta_txt = f"{(prob - limiar)*100:+.1f} p.p. acima do limite ({limiar:.0%})"
    else:
        status_html = "<span style='color:#1e8449; font-weight:700;'>🟢 NORMAL</span>"
        delta_txt = f"{(prob - limiar)*100:+.1f} p.p. abaixo do limite ({limiar:.0%})"

    col.markdown(
        f"<div style='font-size:15px; font-weight:600; margin-bottom:2px;'>{titulo}</div>"
        f"<div style='font-size:13px; margin-bottom:6px;'>{status_html}</div>",
        unsafe_allow_html=True,
    )
    col.metric(
        label="Probabilidade prevista",
        value=f"{prob*100:.1f}%",
        delta=delta_txt,
        delta_color="inverse" if ativo else "normal",
        label_visibility="collapsed",
    )
    col.progress(min(max(prob, 0.0), 1.0))

exibir_cartao(c1, "Chuva Extrema (D+1 a D+3)", prob_imed, LIMIAR_CHUVA_IMED)
exibir_cartao(c2, "Chuva Extrema (D+4 a D+6)", prob_sem, LIMIAR_CHUVA_SEM)
exibir_cartao(c3, "Calor Saturado (D+11 a D+20)", prob_calor, LIMIAR_CALOR)

# --- DIAGNÓSTICO DE PRIORIDADE FÍSICA ---
tipo_box, texto_diag = avaliar_cenario_dominante(prob_imed, prob_sem, prob_calor)
if tipo_box == "warning":
    st.warning(texto_diag, icon="⚠️")
elif tipo_box == "error":
    st.error(texto_diag, icon="🚨")
else:
    st.success(texto_diag, icon="✅")

st.markdown("---")

# --- ORIENTAÇÃO À POPULAÇÃO ---
exibir_orientacoes_populacao(data_base, prob_imed, prob_sem, prob_calor)

st.markdown("---")

# --- INDICADORES ATUAIS (OCEANO E ATMOSFERA) ---
st.subheader("Condições Atuais (Boia RJ-4 & Atmosfera)")
m1, m2, m3, m4 = st.columns(4)
m1.metric("TSM Observada", f"{hoje['tsm'].iloc[0]:.2f} °C", f"Climatologia: {hoje['tsm_clim'].iloc[0]:.2f} °C")
m2.metric("Anomalia de TSM", f"{hoje['tsm_anom'].iloc[0]:+.2f} °C", f"Média 6d: {hoje['tsm_anom_lag6_mean'].iloc[0]:+.2f} °C")
m3.metric("THI (Calor Saturado)", f"{hoje['thi'].iloc[0]:.1f}", f"Limiar crítico: {LIMIAR_THI:.0f}")
m4.metric("Pressão Atmosférica", f"{hoje['pressao'].iloc[0]:.1f} hPa", f"UR média: {hoje['ur'].iloc[0]:.0f}%")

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

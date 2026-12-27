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
ARQUIVO_HISTORICO_ALARMES = os.path.join(PASTA_PROJETO, "historico_alarmes_tsm.csv")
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
# LÓGICA DE ALARMES E REGISTRO EM PLANILHA (CSV)
# ==============================================================================
def listar_todos_episodios(df):
    """
    Dispara o alarme quando TSM observada > Climatologia (tsm > tsm_clim)
    e desarma quando TSM observada <= Climatologia (tsm <= tsm_clim).
    Retorna:
      - todos_episodios: lista completa (para salvar no histórico)
      - episodios_ativos: apenas os que ainda têm janela D+1 a D+20 aberta
      - boia_acima_clim_hoje, data_atual, anom_atual
    """
    df_ord = df.sort_values("data").dropna(subset=["tsm", "tsm_clim"]).reset_index(drop=True)
    if df_ord.empty:
        return [], [], False, None, 0.0

    data_atual = df_ord["data"].iloc[-1]
    tsm_atual = float(df_ord["tsm"].iloc[-1])
    clim_atual = float(df_ord["tsm_clim"].iloc[-1])
    anom_atual = tsm_atual - clim_atual
    boia_acima_clim_hoje = tsm_atual > clim_atual

    todos_episodios = []
    em_pulso = False
    dt_ini = None
    anom_max = -999.0

    for _, row in df_ord.iterrows():
        tsm_val = float(row["tsm"])
        clim_val = float(row["tsm_clim"])
        anom_val = tsm_val - clim_val
        dt = row["data"]

        if tsm_val > clim_val and not em_pulso:
            em_pulso = True
            dt_ini = dt
            anom_max = anom_val
        elif tsm_val > clim_val and em_pulso:
            if anom_val > anom_max:
                anom_max = anom_val
        elif tsm_val <= clim_val and em_pulso:
            em_pulso = False
            dt_fim = dt - pd.Timedelta(days=1)
            todos_episodios.append({
                "inicio": dt_ini,
                "fim": dt_fim,
                "ativo": False,
                "anom_max": anom_max,
            })

    if em_pulso and dt_ini is not None:
        todos_episodios.append({
            "inicio": dt_ini,
            "fim": data_atual,
            "ativo": True,
            "anom_max": anom_max,
        })

    episodios_ativos = [
        e for e in todos_episodios if (e["inicio"] + pd.Timedelta(days=20)) >= data_atual
    ]

    todos_episodios.sort(key=lambda e: e["inicio"], reverse=True)
    episodios_ativos.sort(key=lambda e: e["inicio"], reverse=True)
    return todos_episodios, episodios_ativos, boia_acima_clim_hoje, data_atual, anom_atual


def registrar_e_carregar_alarmes(todos_episodios, data_atual):
    """
    Salva/atualiza os episódios no arquivo historico_alarmes_tsm.csv (padrão Excel PT-BR)
    e retorna o DataFrame completo pronto para visualização e download.
    """
    novos_registros = []
    for ep in todos_episodios:
        ini = ep["inicio"]
        fim = ep["fim"]
        duracao = (fim - ini).days + 1
        novos_registros.append({
            "data_inicio": ini.strftime("%d/%m/%Y"),
            "data_fim": fim.strftime("%d/%m/%Y") if not ep["ativo"] else "Em curso",
            "status_boia": "ATIVO" if ep["ativo"] else "Encerrado",
            "duracao_dias": int(duracao),
            "anom_max_tsm_c": round(float(ep["anom_max"]), 2),
            "chuva_d1_d3": f"{(ini + pd.Timedelta(days=1)).strftime('%d/%m')} a {(ini + pd.Timedelta(days=3)).strftime('%d/%m/%Y')}",
            "chuva_d4_d6": f"{(ini + pd.Timedelta(days=4)).strftime('%d/%m')} a {(ini + pd.Timedelta(days=6)).strftime('%d/%m/%Y')}",
            "transicao_d7_d10": f"{(ini + pd.Timedelta(days=7)).strftime('%d/%m')} a {(ini + pd.Timedelta(days=10)).strftime('%d/%m/%Y')}",
            "calor_d11_d20": f"{(ini + pd.Timedelta(days=11)).strftime('%d/%m')} a {(ini + pd.Timedelta(days=20)).strftime('%d/%m/%Y')}",
            "ultima_atualizacao": data_atual.strftime("%d/%m/%Y"),
        })

    df_novos = pd.DataFrame(novos_registros)

    if os.path.exists(ARQUIVO_HISTORICO_ALARMES):
        try:
            df_hist = pd.read_csv(ARQUIVO_HISTORICO_ALARMES, sep=";", decimal=",", encoding="utf-8-sig")
            # Remove registros que serão atualizados pela mesma data_inicio
            if not df_novos.empty and "data_inicio" in df_hist.columns:
                df_hist = df_hist[~df_hist["data_inicio"].isin(df_novos["data_inicio"])]
            df_total = pd.concat([df_novos, df_hist], ignore_index=True)
        except Exception:
            df_total = df_novos.copy()
    else:
        df_total = df_novos.copy()

    if not df_total.empty:
        df_total["_ordem"] = pd.to_datetime(df_total["data_inicio"], format="%d/%m/%Y", errors="coerce")
        df_total = df_total.sort_values("_ordem", ascending=False).drop(columns=["_ordem"]).reset_index(drop=True)
        df_total.to_csv(ARQUIVO_HISTORICO_ALARMES, index=False, sep=";", decimal=",", encoding="utf-8-sig")

    return df_total


def status_janela(data_atual, data_ini, data_fim):
    """Retorna o rótulo de acompanhamento da janela em relação à data de hoje."""
    if data_atual < data_ini:
        dias_faltam = (data_ini - data_atual).days
        return f"⏳ Em {dias_faltam}d"
    elif data_ini <= data_atual <= data_fim:
        return "🔴 EM ANDAMENTO"
    else:
        return "✅ Encerrada"


def exibir_janelas_episodio(data_inicio, data_atual):
    """Exibe os 4 cartões de janelas esperadas para um episódio de anomalia."""
    janelas = [
        ("Chuva Intensa (Curto Prazo)", "D+1 a D+3", 1, 3, "Pré-condicionamento convectivo imediato (requer gatilho atmosférico)."),
        ("Chuva Intensa (Médio Prazo)", "D+4 a D+6", 4, 6, "Janela semanal de risco pluviométrico (pico em Lag -6)."),
        ("Zona de Transição", "D+7 a D+10", 7, 10, "Atraso de gatilho sinótico ou rampa de recarga evaporativa."),
        ("Calor Saturado (THI ≥ 83)", "D+11 a D+20", 11, 20, "Recarga evaporativa madura e desconforto térmico crítico."),
    ]
    cols_j = st.columns(4)
    for col, (titulo, tag, d_ini, d_fim, desc) in zip(cols_j, janelas):
        dt_ini = data_inicio + pd.Timedelta(days=d_ini)
        dt_fim = data_inicio + pd.Timedelta(days=d_fim)
        st_txt = status_janela(data_atual, dt_ini, dt_fim)
        with col.container(border=True):
            st.markdown(f"**{titulo}**")
            st.caption(f"{tag} • **{st_txt}**")
            st.markdown(f"**{dt_ini.strftime('%d/%m')} a {dt_fim.strftime('%d/%m/%Y')}**")
            st.caption(desc)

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
    st.markdown("- Disparo do alarme: `TSM observada > Climatologia`")
    st.markdown("- Desarme do pulso: `TSM observada ≤ Climatologia`")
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

# Diagnóstico e registro automático dos alarmes em planilha
todos_episodios, episodios_ativos, boia_quente_hoje, data_atual_anom, anom_atual = listar_todos_episodios(df_feat)
df_hist_alarmes = registrar_e_carregar_alarmes(todos_episodios, data_atual_anom)

# ==============================================================================
# SEÇÃO DO ALARME DE ANOMALIA OCEÂNICA (BOIA SIMCOSTA RJ-4)
# ==============================================================================
st.subheader(f"🚨 Status do Alarme Oceânico (Boia SiMCosta RJ-4) — Referência: {data_ref}")

if boia_quente_hoje and episodios_ativos:
    ep_atual = episodios_ativos[0]
    dias_ativos = int((data_atual_anom - ep_atual["inicio"]).days) + 1
    st.error(
        f"**🔴 ALARME ATIVO — TSM Acima da Climatologia na Boia RJ-4**  \n"
        f"- **Início do pulso atual:** `{ep_atual['inicio'].strftime('%d/%m/%Y')}`  \n"
        f"- **Duração atual:** `{dias_ativos} dia(s)` consecutivo(s)  \n"
        f"- **TSM / Climatologia hoje:** `{hoje['tsm'].iloc[0]:.2f} °C` vs. `{hoje['tsm_clim'].iloc[0]:.2f} °C` (`{anom_atual:+.2f} °C`)  \n"
        f"- *O pulso atual permanecerá armado até a TSM observada retornar a valor igual ou abaixo da climatologia.*",
        icon="🚨",
    )
    st.markdown(f"#### 📅 Janelas do Pulso Atual (início em {ep_atual['inicio'].strftime('%d/%m/%Y')})")
    exibir_janelas_episodio(ep_atual["inicio"], data_atual_anom)
else:
    st.success(
        f"**🟢 BOIA DESARMADA HOJE — TSM Igual ou Abaixo da Climatologia em {data_ref}**  \n"
        f"A TSM observada hoje está igual ou abaixo da climatologia "
        f"(`{hoje['tsm'].iloc[0]:.2f} °C` vs. `{hoje['tsm_clim'].iloc[0]:.2f} °C`, anomalia `{anom_atual:+.2f} °C`).",
        icon="✅",
    )

# Exibe pulsos anteriores com janelas D+1 a D+20 ainda abertas
episodios_anteriores = [e for e in episodios_ativos if not e["ativo"]]
if episodios_anteriores:
    st.markdown("#### 🔁 Alarmes Anteriores com Janelas Ainda Ativas / Em Acompanhamento")
    for ep in episodios_anteriores:
        ini_str = ep["inicio"].strftime("%d/%m/%Y")
        fim_str = ep["fim"].strftime("%d/%m/%Y")
        duracao_ep = (ep["fim"] - ep["inicio"]).days + 1
        dias_desde_ini = (data_atual_anom - ep["inicio"]).days
        with st.expander(
            f"Pulso de {ini_str} a {fim_str} ({duracao_ep}d de duração) — hoje é D+{dias_desde_ini} deste episódio",
            expanded=(dias_desde_ini <= 15),
        ):
            exibir_janelas_episodio(ep["inicio"], data_atual_anom)

# Planilha / histórico completo de alarmes com botão de exportação
with st.expander("📋 Histórico completo de alarmes salvos (exportar CSV para Excel)"):
    if not df_hist_alarmes.empty:
        st.dataframe(
            df_hist_alarmes.style.format({"anom_max_tsm_c": "{:+.2f} °C"}),
            use_container_width=True,
        )
        csv_alarmes = df_hist_alarmes.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
        st.download_button(
            label="📥 Baixar histórico de alarmes (CSV para Excel)",
            data=csv_alarmes,
            file_name=f"historico_alarmes_tsm_{data_atual_anom.strftime('%Y-%m-%d')}.csv",
            mime="text/csv",
        )
    else:
        st.info("Nenhum episódio de TSM acima da climatologia registrado até o momento.")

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
    where=(df_feat["tsm"] > df_feat["tsm_clim"]),
    color="#e74c3c", alpha=0.25, label="Acima da climatologia"
)
ax1.fill_between(
    df_feat["data"], df_feat["tsm_clim"], df_feat["tsm"],
    where=(df_feat["tsm"] <= df_feat["tsm_clim"]),
    color="#3498db", alpha=0.25, label="Igual/abaixo da climatologia"
)

# Marca no gráfico o início de todos os pulsos com janelas ainda ativas
for idx, ep in enumerate(episodios_ativos):
    cor_linha = "#c0392b" if ep["ativo"] else "#7d3c98"
    estilo = "-." if ep["ativo"] else ":"
    rotulo = f"Início pulso atual ({ep['inicio'].strftime('%d/%m')})" if ep["ativo"] else (
        f"Pulso anterior ({ep['inicio'].strftime('%d/%m')})" if idx == 1 else None
    )
    ax1.axvline(ep["inicio"], color=cor_linha, linestyle=estilo, linewidth=1.4, label=rotulo)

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

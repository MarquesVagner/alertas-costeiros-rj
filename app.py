import io
import os
import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st
import coleta_rj4_operacional

# Garante que o Streamlit Cloud sempre carregue a versão mais recente do módulo
importlib.reload(coleta_rj4_operacional)
coletar_rj4 = coleta_rj4_operacional.coletar_rj4
coletar_ar_openmeteo = coleta_rj4_operacional.coletar_ar_openmeteo
carregar_climatologia = coleta_rj4_operacional.carregar_climatologia
calcular_features_completas = coleta_rj4_operacional.calcular_features_completas
coletar_serie_horaria_operacional = coleta_rj4_operacional.coletar_serie_horaria_operacional

# Import opcional do mapa de THI (com reload para garantir a versão mais recente)
try:
    import mapa_thi
    importlib.reload(mapa_thi)
    coletar_thi_rmrj = mapa_thi.coletar_thi_rmrj
    coletar_thi_rmrj_data_hora = mapa_thi.coletar_thi_rmrj_data_hora
    gerar_figura_mapa_thi = mapa_thi.gerar_figura_mapa_thi
    TEM_MAPA_THI = True
except Exception:
    TEM_MAPA_THI = False

# Import opcional do mapa de Pressão à Superfície
try:
    import mapa_pressao
    importlib.reload(mapa_pressao)
    coletar_pressao_rmrj = mapa_pressao.coletar_pressao_rmrj
    coletar_pressao_rmrj_data_hora = mapa_pressao.coletar_pressao_rmrj_data_hora
    gerar_figura_mapa_pressao = mapa_pressao.gerar_figura_mapa_pressao
    TEM_MAPA_PRESSAO = True
except Exception:
    TEM_MAPA_PRESSAO = False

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


ARQUIVO_MAXIMAS = "historico_maximas_rj4.csv"


def atualizar_e_obter_historico_maximas(df_atual):
    """
    Salva no CSV APENAS dias já encerrados (data < hoje em BRT), garantindo que
    o dia atual só seja consolidado no dia seguinte com todas as leituras.
    Preserva sempre a MÁXIMA do dia para todas as variáveis oceânicas e atmosféricas,
    sem alterar o df_feat exibido em tempo real no painel.
    """
    hoje_brt = pd.Timestamp.now(tz="America/Sao_Paulo").normalize().tz_localize(None)

    # Filtra somente dias completamente fechados (ex.: dia 30 só entra no dia 31)
    df_novo = df_atual[df_atual["data"].dt.normalize() < hoje_brt].copy()
    if df_novo.empty:
        return (
            pd.read_csv(ARQUIVO_MAXIMAS, sep=";", decimal=",")
            if os.path.exists(ARQUIVO_MAXIMAS)
            else pd.DataFrame()
        )

    df_novo["data_str"] = df_novo["data"].dt.strftime("%d/%m/%Y")

    # Promove as máximas reais do dia (oceano e atmosfera) para o CSV e tabela visual
    for col_destino, col_max in [
        ("tsm", "tsm_max"),
        ("tsm_anom", "tsm_anom_max"),
        ("ur", "ur_max"),
        ("td", "td_max"),
        ("pressao", "pressao_max"),
        ("thi", "thi_max"),
    ]:
        if col_max in df_novo.columns:
            df_novo[col_destino] = df_novo[[col_destino, col_max]].max(axis=1)

    if os.path.exists(ARQUIVO_MAXIMAS):
        df_salvo = pd.read_csv(ARQUIVO_MAXIMAS, sep=";", decimal=",")
        if "data_str" not in df_salvo.columns and "data" in df_salvo.columns:
            df_salvo["data_str"] = df_salvo["data"].astype(str)
        df_unido = pd.concat([df_salvo, df_novo], ignore_index=True)

        # Garante que nenhuma data >= hoje entre do arquivo antigo
        dt_check = pd.to_datetime(df_unido["data_str"], format="%d/%m/%Y", errors="coerce")
        df_unido = df_unido[dt_check < hoje_brt].copy()
    else:
        df_unido = df_novo

    # Variáveis numéricas para manter sempre a MÁXIMA do dia
    cols_max = [
        c for c in [
            "tmax", "tmed", "ur", "ur_max", "td", "td_max",
            "pressao", "pressao_max", "tsm", "tsm_max",
            "tsm_anom", "tsm_anom_max", "thi", "thi_max",
            "tmax_om", "tmed_om", "ur_om", "ur_om_max",
            "pressao_om", "pressao_om_max", "td_om", "td_om_max",
        ] if c in df_unido.columns
    ]
    # Demais colunas mantêm o registro mais recente
    cols_last = [c for c in df_unido.columns if c not in cols_max and c != "data_str"]

    agg_dict = {c: "max" for c in cols_max}
    agg_dict.update({c: "last" for c in cols_last})

    df_final = df_unido.groupby("data_str", as_index=False).agg(agg_dict)

    # Ordena da data mais recente (ontem) para a mais antiga
    df_final["_dt_ord"] = pd.to_datetime(df_final["data_str"], format="%d/%m/%Y", errors="coerce")
    df_final = df_final.sort_values("_dt_ord", ascending=False).drop(columns=["_dt_ord"])
    df_final["data"] = df_final["data_str"]
    df_final = df_final.drop(columns=["data_str"], errors="ignore")

    df_final.to_csv(
        ARQUIVO_MAXIMAS,
        index=False,
        sep=";",
        decimal=",",
        float_format="%.2f",
        encoding="utf-8-sig",
    )
    return df_final


# ==========================================================
# CLASSIFICAÇÃO DAS JANELAS DE EVENTOS (TESE — D0 + CAP. 2, 3 E 6)
# ==========================================================
def classificar_janela_tese(dia_evento):
    if dia_evento < 0:
        return "Sem Pulso Ativo"
    elif dia_evento == 0:
        return "D0 (Disparo do Alarme — Início da Anomalia)"
    elif 1 <= dia_evento <= 3:
        return "D+1 a D+3 (Chuva Imediata ≥ 30 mm)"
    elif 4 <= dia_evento <= 6:
        return "D+4 a D+6 (Chuva Semanal / Lag -6)"
    elif 7 <= dia_evento <= 10:
        return "D+7 a D+10 (Transição)"
    elif 11 <= dia_evento <= 20:
        return "D+11 a D+20 (Calor Saturado THI ≥ 83)"
    else:
        return "> D+20 (Pós-Janela / Persistente)"


def formatar_rotulo_dia(dia_evento):
    if dia_evento < 0:
        return "—"
    elif dia_evento == 0:
        return "D0"
    else:
        return f"D+{dia_evento}"


def calcular_serie_eventos(df, dias_para_desarmar=2):
    """
    Calcula o dia sequencial do pulso começando em D0 no primeiro dia em que
    a TSM máxima diária > tsm_clim.
    O pulso só é encerrado (-1) se a TSM máxima diária ficar <= tsm_clim por
    `dias_para_desarmar` (2) dias consecutivos ou mais.
    """
    df_out = df.copy().sort_values("data").reset_index(drop=True)
    tsm_ref = (
        df_out["tsm_max"].fillna(df_out["tsm"])
        if "tsm_max" in df_out.columns
        else df_out["tsm"]
    )
    acima = (tsm_ref > df_out["tsm_clim"]).fillna(False).values

    dias_evento = []
    contador = -1
    dias_abaixo = 0

    for flag in acima:
        if flag:
            dias_abaixo = 0
            contador = 0 if contador < 0 else contador + 1
        else:
            if contador >= 0:
                dias_abaixo += 1
                if dias_abaixo >= dias_para_desarmar:
                    contador = -1
                    dias_abaixo = 0
                else:
                    # 1º dia <= climatologia: mantém o pulso armado
                    contador += 1
            else:
                contador = -1
                dias_abaixo = 0
        dias_evento.append(contador)

    df_out["dia_evento"] = dias_evento
    df_out["dia_rotulo"] = [formatar_rotulo_dia(d) for d in dias_evento]
    df_out["janela_tese"] = [classificar_janela_tese(d) for d in dias_evento]
    return df_out


# ==========================================================
# CACHE DE COLETA (30 MINUTOS) — ÚLTIMOS 60 DIAS + HORÁRIA (7 DIAS)
# ==========================================================
@st.cache_data(ttl=1800, show_spinner=False)
def carregar_dados_operacionais():
    df_rj4 = coletar_rj4(dias=60)
    df_ar = coletar_ar_openmeteo(dias=65)
    clim_dict = carregar_climatologia()
    df_feat = calcular_features_completas(df_rj4, df_ar, clim_tsm_diaria=clim_dict)
    return df_feat


@st.cache_data(ttl=1800, show_spinner=False)
def carregar_series_horarias(dias=7):
    return coletar_serie_horaria_operacional(dias=dias)


# ==========================================================
# FUNÇÃO PARA REGISTRAR TODOS OS PULSOS (ÚLTIMOS 60 DIAS)
# ==========================================================
def extrair_tabela_pulsos(df, dias=60, dias_para_desarmar=2):
    """
    Identifica todos os pulsos de anomalia positiva (tsm_max > tsm_clim)
    nos últimos `dias` dias, com início em D0.
    O pulso só é encerrado quando tsm_max <= tsm_clim por
    `dias_para_desarmar` (2) dias consecutivos ou mais.
    """
    data_limite = df["data"].max() - pd.Timedelta(days=dias)
    df_janela = df[df["data"] >= data_limite].copy().reset_index(drop=True)

    tsm_ref = (
        df_janela["tsm_max"].fillna(df_janela["tsm"])
        if "tsm_max" in df_janela.columns
        else df_janela["tsm"]
    )
    acima_series = (tsm_ref > df_janela["tsm_clim"]).fillna(False).values

    pulsos = []
    em_pulso = False
    inicio_idx = None
    dias_abaixo = 0

    for i, flag in enumerate(acima_series):
        if flag:
            dias_abaixo = 0
            if not em_pulso:
                em_pulso = True
                inicio_idx = i
        else:
            if em_pulso:
                dias_abaixo += 1
                if dias_abaixo >= dias_para_desarmar:
                    # Encerra no último dia antes da sequência de dias frios
                    fim_idx = i - dias_para_desarmar + 1
                    sub = df_janela.iloc[inicio_idx:fim_idx]
                    ultimo_d = len(sub) - 1
                    pulsos.append({
                        "Início (D0)": sub["data"].iloc[0].strftime("%d/%m/%Y"),
                        "Fim": sub["data"].iloc[-1].strftime("%d/%m/%Y"),
                        "Duração (dias)": len(sub),
                        "Último Dia (D+)": formatar_rotulo_dia(ultimo_d),
                        "Janela Atingida": classificar_janela_tese(ultimo_d),
                        "Anomalia Máx. (°C)": float(sub["tsm_anom"].max()),
                        "Média 6d Máx. (°C)": float(sub["tsm_anom_lag6_mean"].max()),
                        "Status": "Encerrado",
                    })
                    em_pulso = False
                    inicio_idx = None
                    dias_abaixo = 0

    if em_pulso and inicio_idx is not None:
        sub = df_janela.iloc[inicio_idx:]
        ultimo_d = len(sub) - 1
        pulsos.append({
            "Início (D0)": sub["data"].iloc[0].strftime("%d/%m/%Y"),
            "Fim": "Em andamento",
            "Duração (dias)": len(sub),
            "Último Dia (D+)": formatar_rotulo_dia(ultimo_d),
            "Janela Atingida": classificar_janela_tese(ultimo_d),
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

df_feat = calcular_serie_eventos(df_feat)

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
dia_evento_atual = int(hoje["dia_evento"].iloc[0])
dia_rotulo_atual = hoje["dia_rotulo"].iloc[0]
janela_atual = hoje["janela_tese"].iloc[0]

# ==========================================================
# CABEÇALHO
# ==========================================================
st.title("Monitoramento Oceânico — RJ")
st.caption("Boia SiMCosta RJ-4 (TSM *in situ*) + Open-Meteo (Atmosfera) — Baseado nos Capítulos 2, 3 e 6 da Tese")

# ==========================================================
# STATUS DO ALARME OCEÂNICO (DISPARO EM D0: TSM > CLIMATOLOGIA)
# ==========================================================
alarme_ativo = dia_evento_atual >= 0
df_pulsos = extrair_tabela_pulsos(df_feat, dias=60)

st.subheader(f"🚨 Status do Alarme Oceânico (Boia SiMCosta RJ-4) — Referência: {data_ref}")

if alarme_ativo:
    pulso_atual = df_pulsos[df_pulsos["Status"] == "Ativo"].iloc[0]
    st.error(
        f"🔴 **ALARME ATIVO — TSM Acima da Climatologia na Boia RJ-4**\n\n"
        f"- **Disparo do alarme (D0):** {pulso_atual['Início (D0)']}\n"
        f"- **Dia / Janela operacional:** **{dia_rotulo_atual}** — **{janela_atual}**\n"
        f"- **TSM / Climatologia hoje:** {tsm_atual:.2f} °C vs. {tsm_clim:.2f} °C ({tsm_anom:+.2f} °C)\n"
        f"- **Anomalia média (6d):** {anom_6d:+.2f} °C\n"
        f"- *O pulso inicia em **D0** (primeiro dia com TSM máx. > climatologia) e só é encerrado quando a TSM máxima diária permanecer igual ou menor que a climatologia (≤ {tsm_clim:.2f} °C) por **2 dias consecutivos ou mais**.*"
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
# JANELA DE EVENTOS — TESE (D0, D+1–D+3, D+4–D+6, TRANSIÇÃO D+7–D+10, D+11–D+20)
# ==========================================================
st.subheader("⏱️ Janela de Eventos — Antecedência Operacional (Tese)")

j0, j1, j2, j3, j4 = st.columns(5)
with j0:
    ativo_j0 = "🔴 DISPARO" if dia_evento_atual == 0 else ("Concluído" if dia_evento_atual > 0 else "Inativo")
    st.metric("D0 (Alarme)", ativo_j0, delta="1º dia TSM > Clim.", delta_color="off")
with j1:
    ativo_j1 = "🟠 ATIVA" if 1 <= dia_evento_atual <= 3 else "Inativa"
    st.metric("D+1–D+3 (Chuva Imed.)", ativo_j1, delta="≥ 30,0 mm/d (p ≥ 0,45)", delta_color="off")
with j2:
    ativo_j2 = "🟡 ATIVA" if 4 <= dia_evento_atual <= 6 else "Inativa"
    st.metric("D+4–D+6 (Chuva Sem.)", ativo_j2, delta="Lag -6 | p ≥ 0,40", delta_color="off")
with j3:
    ativo_j3 = "🔵 ATIVA" if 7 <= dia_evento_atual <= 10 else "Inativa"
    st.metric("D+7–D+10 (Transição)", ativo_j3, delta="Inércia evaporativa", delta_color="off")
with j4:
    ativo_j4 = "🔴 ATIVA" if dia_evento_atual >= 11 else "Inativa"
    st.metric("D+11–D+20 (Calor Sat.)", ativo_j4, delta="THI ≥ 83 (p ≥ 0,45)", delta_color="off")

fig_ev, ax_ev = plt.subplots(figsize=(10, 3.8))
ax_ev.axhspan(1, 3, color="#e67e22", alpha=0.18, label="D+1–D+3 (Chuva Imediata)")
ax_ev.axhspan(4, 6, color="#f1c40f", alpha=0.18, label="D+4–D+6 (Chuva Semanal / Lag -6)")
ax_ev.axhspan(7, 10, color="#3498db", alpha=0.16, label="D+7–D+10 (Transição)")
ax_ev.axhspan(11, 20, color="#e74c3c", alpha=0.18, label="D+11–D+20 (Calor Saturado)")

serie_plot = df_feat["dia_evento"].clip(lower=0)
ax_ev.step(
    df_feat["data"],
    serie_plot,
    where="post",
    color="#2c3e50",
    linewidth=2.0,
    label="Dia do pulso (D0, D+)",
)
# Destaca os dias de disparo D0 com marcador vermelho
df_d0 = df_feat[df_feat["dia_evento"] == 0]
if not df_d0.empty:
    ax_ev.scatter(
        df_d0["data"],
        [0] * len(df_d0),
        color="#d62728",
        s=55,
        zorder=5,
        label="D0 (Disparo do Alarme)",
    )

ymax = max(21, int(serie_plot.max()) + 2)
ax_ev.set_ylim(-0.6, ymax)
ax_ev.set_title("Progressão dos Pulsos de TSM a partir de D0 nas Janelas da Tese (Últimos 60 dias)")
ax_ev.set_ylabel("Dia do pulso (D0, D+)")
ax_ev.grid(True, alpha=0.25)
ax_ev.legend(loc="upper left", fontsize=8, ncol=3)
ax_ev.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
fig_ev.autofmt_xdate()
fig_ev.tight_layout()
st.pyplot(fig_ev, width="stretch")
st.download_button(
    label="📥 Baixar Gráfico — Janela de Eventos (PNG)",
    data=fig_para_png_bytes(fig_ev),
    file_name=f"grafico_janela_eventos_rj4_{data_tag}.png",
    mime="image/png",
)
plt.close(fig_ev)

st.divider()

# ==========================================================
# GRÁFICOS: ANOMALIA DE TSM E THI (HORA A HORA — ÚLTIMOS 7 DIAS)
# ==========================================================
st.subheader("📈 Evolução da Anomalia de TSM e THI (Hora a Hora — Últimos 7 dias)")

df_tsm_h, df_thi_h = carregar_series_horarias(dias=7)
col_g1, col_g2 = st.columns(2)

with col_g1:
    fig_anom, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(
        df_tsm_h["data_hora"],
        df_tsm_h["tsm_anom"],
        width=0.03,
        color=["#d62728" if v > 0 else "#1f77b4" for v in df_tsm_h["tsm_anom"]],
        alpha=0.55,
        label="Anomalia horária (°C)",
    )
    ax1.plot(
        df_tsm_h["data_hora"],
        df_tsm_h["tsm_anom"].rolling(6, min_periods=1).mean(),
        color="#ff7f0e",
        linewidth=2.0,
        label="Média móvel 6h (°C)",
    )
    ax1.axhline(0, color="black", linewidth=1, linestyle="--")
    ax1.set_title("Anomalia de TSM Horária — Boia RJ-4")
    ax1.set_ylabel("°C")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
    fig_anom.autofmt_xdate()
    fig_anom.tight_layout()
    st.pyplot(fig_anom, width="stretch")
    st.download_button(
        label="📥 Baixar Gráfico — Anomalia de TSM Horária (PNG)",
        data=fig_para_png_bytes(fig_anom),
        file_name=f"grafico_anomalia_tsm_horaria_rj4_{data_tag}.png",
        mime="image/png",
    )
    plt.close(fig_anom)

with col_g2:
    fig_thi, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(
        df_thi_h["data_hora"],
        df_thi_h["thi"],
        color="#9467bd",
        linewidth=1.8,
        label="THI horário",
    )
    ax2.axhline(83.0, color="#d62728", linewidth=1.4, linestyle="--", label="Limiar crítico (83.00)")
    ax2.fill_between(
        df_thi_h["data_hora"],
        df_thi_h["thi"],
        83.0,
        where=(df_thi_h["thi"] >= 83.0),
        color="#d62728",
        alpha=0.18,
    )
    ax2.set_title("Índice de Desconforto Térmico Horário (THI)")
    ax2.set_ylabel("THI")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
    fig_thi.autofmt_xdate()
    fig_thi.tight_layout()
    st.pyplot(fig_thi, width="stretch")
    st.download_button(
        label="📥 Baixar Gráfico — THI Horário (PNG)",
        data=fig_para_png_bytes(fig_thi),
        file_name=f"grafico_thi_horario_rj4_{data_tag}.png",
        mime="image/png",
    )
    plt.close(fig_thi)

st.divider()

# ==========================================================
# MAPA ESPACIAL DE THI — AUTOMÁTICO + PERSONALIZADO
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

    # ----------------------------------------------------------
    # SEGUNDO MAPA: DATA E HORÁRIO PERSONALIZADOS (ATÉ A HORA ATUAL)
    # ----------------------------------------------------------
    st.markdown("### 🕰️ Gerar Segundo Mapa de THI (Data e Horário Personalizados)")
    col_d, col_h, col_b = st.columns([2, 2, 1.5])

    agora_brt = pd.Timestamp.now(tz="America/Sao_Paulo")
    hoje_brt = agora_brt.date()

    with col_d:
        data_escolhida = st.date_input(
            "Escolha a data:",
            value=hoje_brt,
            max_value=hoje_brt,
            format="DD/MM/YYYY",
            key="data_mapa_thi_custom",
        )

    hora_max = agora_brt.hour if data_escolhida == hoje_brt else 23

    with col_h:
        hora_escolhida = st.selectbox(
            "Escolha o horário (BRT):",
            options=list(range(hora_max + 1)),
            index=hora_max,
            format_func=lambda h: f"{h:02d}:00",
            key="hora_mapa_thi_custom",
        )
    with col_b:
        st.write("")
        st.write("")
        gerar_custom = st.button("🗺️ Gerar Mapa", key="btn_mapa_thi_custom")

    if gerar_custom:
        try:
            data_str = data_escolhida.strftime("%Y-%m-%d")
            tag_custom = f"{data_escolhida.strftime('%Y%m%d')}_{hora_escolhida:02d}h"
            with st.spinner(
                f"Gerando mapa de THI para {data_escolhida.strftime('%d/%m/%Y')} às {hora_escolhida:02d}:00..."
            ):
                dados_thi_custom = coletar_thi_rmrj_data_hora(data_str, hora_escolhida)
                fig_mapa_custom = gerar_figura_mapa_thi(dados_thi_custom)
                st.pyplot(fig_mapa_custom, width="stretch")
                st.download_button(
                    label="📥 Baixar Mapa Personalizado (PNG)",
                    data=fig_para_png_bytes(fig_mapa_custom),
                    file_name=f"mapa_thi_rmrj_{tag_custom}.png",
                    mime="image/png",
                    key="dl_mapa_thi_custom",
                )
                plt.close(fig_mapa_custom)
        except Exception as e:
            st.warning(f"Não foi possível gerar o mapa para essa data/horário: {e}")
else:
    st.info("Módulo `mapa_thi.py` não encontrado neste repositório.")

st.divider()

# ==========================================================
# MAPA ESPACIAL DE PRESSÃO À SUPERFÍCIE — AUTOMÁTICO + PERSONALIZADO
# ==========================================================
st.subheader("🌬️ Mapa de Pressão Atmosférica à Superfície (RMRJ)")

if TEM_MAPA_PRESSAO:
    try:
        with st.spinner("Gerando mapa de pressão à superfície..."):
            dados_pressao = coletar_pressao_rmrj()
            fig_mapa_p = gerar_figura_mapa_pressao(dados_pressao)
            st.pyplot(fig_mapa_p, width="stretch")
            st.download_button(
                label="📥 Baixar Mapa de Pressão à Superfície (PNG)",
                data=fig_para_png_bytes(fig_mapa_p),
                file_name=f"mapa_pressao_rmrj_{data_tag}.png",
                mime="image/png",
            )
            plt.close(fig_mapa_p)
    except Exception as e:
        st.warning(f"Não foi possível gerar o mapa de pressão agora: {e}")

    # ----------------------------------------------------------
    # SEGUNDO MAPA DE PRESSÃO: DATA E HORÁRIO PERSONALIZADOS
    # ----------------------------------------------------------
    st.markdown("### 🕰️ Gerar Segundo Mapa de Pressão (Data e Horário Personalizados)")
    col_dp, col_hp, col_bp = st.columns([2, 2, 1.5])

    agora_brt_p = pd.Timestamp.now(tz="America/Sao_Paulo")
    hoje_brt_p = agora_brt_p.date()

    with col_dp:
        data_escolhida_p = st.date_input(
            "Escolha a data:",
            value=hoje_brt_p,
            max_value=hoje_brt_p,
            format="DD/MM/YYYY",
            key="data_mapa_pressao_custom",
        )

    hora_max_p = agora_brt_p.hour if data_escolhida_p == hoje_brt_p else 23

    with col_hp:
        hora_escolhida_p = st.selectbox(
            "Escolha o horário (BRT):",
            options=list(range(hora_max_p + 1)),
            index=hora_max_p,
            format_func=lambda h: f"{h:02d}:00",
            key="hora_mapa_pressao_custom",
        )
    with col_bp:
        st.write("")
        st.write("")
        gerar_custom_p = st.button("🗺️ Gerar Mapa", key="btn_mapa_pressao_custom")

    if gerar_custom_p:
        try:
            data_str_p = data_escolhida_p.strftime("%Y-%m-%d")
            tag_custom_p = f"{data_escolhida_p.strftime('%Y%m%d')}_{hora_escolhida_p:02d}h"
            with st.spinner(
                f"Gerando mapa de pressão para {data_escolhida_p.strftime('%d/%m/%Y')} às {hora_escolhida_p:02d}:00..."
            ):
                dados_p_custom = coletar_pressao_rmrj_data_hora(data_str_p, hora_escolhida_p)
                fig_mapa_p_custom = gerar_figura_mapa_pressao(dados_p_custom)
                st.pyplot(fig_mapa_p_custom, width="stretch")
                st.download_button(
                    label="📥 Baixar Mapa de Pressão Personalizado (PNG)",
                    data=fig_para_png_bytes(fig_mapa_p_custom),
                    file_name=f"mapa_pressao_rmrj_{tag_custom_p}.png",
                    mime="image/png",
                    key="dl_mapa_pressao_custom",
                )
                plt.close(fig_mapa_p_custom)
        except Exception as e:
            st.warning(f"Não foi possível gerar o mapa de pressão para essa data/horário: {e}")
else:
    st.info("Módulo `mapa_pressao.py` não encontrado neste repositório.")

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
# SÉRIE RECENTE E EXPORTAÇÃO CSV (SOMENTE DIAS FECHADOS — MÁXIMAS DO DIA)
# ==========================================================
st.subheader("📋 Histórico Recente (Últimos 10 dias — Máximas Consolidadas)")

df_hist_csv = atualizar_e_obter_historico_maximas(df_feat)

colunas_tabela = [
    "data",
    "ultima_aquisicao",
    "dia_rotulo",
    "janela_tese",
    "tsm",
    "tsm_clim",
    "tsm_anom",
    "tsm_anom_lag6_mean",
    "thi",
    "pressao",
    "ur",
]
cols_existentes = [c for c in colunas_tabela if c in df_hist_csv.columns]
df_exibir = df_hist_csv[cols_existentes].head(10).copy()

st.dataframe(
    df_exibir,
    width="stretch",
    hide_index=True,
    column_config={
        "data": "Data",
        "ultima_aquisicao": "Aquisição (BRT)",
        "dia_rotulo": "Dia (D0/D+)",
        "janela_tese": "Janela (Tese)",
        "tsm": st.column_config.NumberColumn("TSM Máx. (°C)", format="%.2f"),
        "tsm_clim": st.column_config.NumberColumn("Climatologia (°C)", format="%.2f"),
        "tsm_anom": st.column_config.NumberColumn("Anomalia Máx. (°C)", format="%.2f"),
        "tsm_anom_lag6_mean": st.column_config.NumberColumn("Média 6d (°C)", format="%.2f"),
        "thi": st.column_config.NumberColumn("THI Máx.", format="%.2f"),
        "pressao": st.column_config.NumberColumn("Pressão Máx. (hPa)", format="%.2f"),
        "ur": st.column_config.NumberColumn("Umidade Máx. (%)", format="%.2f%%"),
    },
)

st.download_button(
    label="📥 Baixar Histórico Completo — 60 dias (CSV)",
    data=df_para_csv_bytes(df_hist_csv),
    file_name=f"historico_rj4_operacional_60d_{data_tag}.csv",
    mime="text/csv",
)


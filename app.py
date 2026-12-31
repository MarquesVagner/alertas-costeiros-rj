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


def calcular_serie_eventos(df):
    """
    Calcula o dia sequencial do pulso começando em D0 no primeiro dia
    em que tsm > tsm_clim. Quando tsm <= tsm_clim, o pulso é encerrado (-1).
    """
    df_out = df.copy().sort_values("data").reset_index(drop=True)
    ativos = (df_out["tsm"] > df_out["tsm_clim"]).fillna(False).values

    dias_evento = []
    contador = -1
    for flag in ativos:
        if flag:
            contador = 0 if contador < 0 else contador + 1
        else:
            contador = -1
        dias_evento.append(contador)

    df_out["dia_evento"] = dias_evento
    df_out["dia_rotulo"] = [formatar_rotulo_dia(d) for d in dias_evento]
    df_out["janela_tese"] = [classificar_janela_tese(d) for d in dias_evento]
    return df_out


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
    dentro dos últimos `dias` dias, com início em D0. Quando a TSM
    observada retornar a valor igual ou menor que a climatologia
    (tsm <= tsm_clim), o pulso é encerrado e permanece registrado na tabela.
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
            ultimo_d = len(sub) - 1  # D0 = primeiro dia, D+(n-1) = último dia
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
alarme_ativo = tsm_atual > tsm_clim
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
        f"- *O pulso inicia em **D0** (primeiro dia com TSM > climatologia) e é encerrado automaticamente quando a TSM observada retornar a valor igual ou menor que a climatologia (≤ {tsm_clim:.2f} °C).*"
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
ax_ev.grid(True, alpha=0.2

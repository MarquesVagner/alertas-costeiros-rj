# modelo_1d.py
import numpy as np
import pandas as pd

def pressao_vapor_sat_hpa(temp_c):
    return 6.1078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))

def umidade_especifica(e_hpa, p_hpa):
    return 0.622 * e_hpa / np.maximum(p_hpa - 0.378 * e_hpa, 1.0)

def calc_thi(temp_c, ur_pct):
    t_f = 1.8 * temp_c + 32.0
    return t_f - (0.55 - 0.0055 * ur_pct) * (t_f - 58.0)

def estimar_forcantes_futuras(df_hist, n_dias_tendencia=4, n_dias_futuro=3):
    recente = df_hist.tail(n_dias_tendencia).copy()
    x_hist = np.arange(len(recente))
    x_fut = np.arange(len(recente), len(recente) + n_dias_futuro)

    # Garante leitura da última data (seja string DD/MM/AAAA ou datetime)
    ultima_data = pd.to_datetime(df_hist["data"].iloc[-1], dayfirst=True)
    datas_fut = [
        (ultima_data + pd.Timedelta(days=i + 1)).strftime("%d/%m/%Y")
        for i in range(n_dias_futuro)
    ]

    def projetar_coluna(serie):
        a, b = np.polyfit(x_hist, serie.astype(float).values, 1)
        return a * x_fut + b

    df_futuro = pd.DataFrame({
        "data": datas_fut,
        "tsm": np.clip(projetar_coluna(recente["tsm"]), 17.0, 30.0),
        "pressao": np.clip(projetar_coluna(recente["pressao"]), 995.0, 1028.0),
        "vpd_mar_ar": projetar_coluna(recente["vpd_mar_ar"]),
    })
    return df_futuro

def simular_coluna_1d_serie(df_periodo, t_ar_ini=27.0, dt_min=10, vento_ms=4.0, altura_pbl_m=800.0, limiar_chuva_ur=88.0):
    rho, cp, Lv = 1.18, 1005.0, 2.45e6
    Ch, Ce = 1.2e-3, 1.3e-3

    df_periodo = df_periodo.reset_index(drop=True)
    horas_dias = np.arange(len(df_periodo)) * 24.0
    total_horas = horas_dias[-1] + 24.0
    dt = dt_min * 60.0
    n_passos = int((total_horas * 60) / dt_min)
    t_sim = np.arange(n_passos) * (dt_min / 60.0)

    tsm_serie = np.interp(t_sim, horas_dias, df_periodo["tsm"].values)
    p_serie = np.interp(t_sim, horas_dias, df_periodo["pressao"].values)

    es_mar_0 = pressao_vapor_sat_hpa(tsm_serie[0])
    ea_ini = np.clip(es_mar_0 - df_periodo["vpd_mar_ar"].iloc[0], 5.0, pressao_vapor_sat_hpa(t_ar_ini))
    q = umidade_especifica(ea_ini, p_serie[0])
    T = t_ar_ini

    list_T, list_UR, list_THI, list_chuva = [], [], [], []
    for i, hora in enumerate(t_sim):
        tsm_atual, p_atual = tsm_serie[i], p_serie[i]
        aquec_solar = max(0.00055 * np.sin(2 * np.pi * (hora - 7.0) / 24.0), -0.00022)

        e_ar = (q * p_atual) / (0.622 + 0.378 * q)
        es_ar = pressao_vapor_sat_hpa(T)
        ur = np.clip((e_ar / es_ar) * 100.0, 20.0, 100.0)

        es_mar = pressao_vapor_sat_hpa(tsm_atual)
        q_sat_mar = umidade_especifica(es_mar, p_atual)

        H = rho * cp * Ch * vento_ms * (tsm_atual - T)
        LE = rho * Lv * Ce * vento_ms * (q_sat_mar - q)

        T += (aquec_solar + H / (rho * cp * altura_pbl_m)) * dt
        q = max(q + (LE / (rho * Lv * altura_pbl_m)) * dt, 0.002)

        fator_p = max(0.0, (1013.0 - p_atual) / 8.0)
        if ur >= limiar_chuva_ur and fator_p > 0.15:
            chuva_passo = 0.35 * (ur - limiar_chuva_ur) * fator_p * (dt_min / 60.0)
            T -= 0.08 * chuva_passo
            q = max(q - (chuva_passo / (rho * altura_pbl_m)), 0.002)
        else:
            chuva_passo = 0.0

        list_T.append(T)
        list_UR.append(ur)
        list_THI.append(calc_thi(T, ur))
        list_chuva.append(chuva_passo)

    return pd.DataFrame({
        "hora": t_sim,
        "tsm_forcante": tsm_serie,
        "p_forcante": p_serie,
        "T_ar": list_T,
        "UR": list_UR,
        "THI": list_THI,
        "chuva_mm": list_chuva,
        "chuva_acum_mm": np.cumsum(list_chuva),
    })
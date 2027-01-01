# mapa_pressao.py
import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cf
import cartopy.io.shapereader as shpreader
from datetime import datetime, timedelta
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter
from matplotlib.path import Path
from shapely.ops import unary_union

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))

PONTOS_RJ = [
    {"nome": "Barra da Tijuca", "lat": -23.000, "lon": -43.365},
    {"nome": "Recreio",         "lat": -23.020, "lon": -43.465},
    {"nome": "Copacabana",      "lat": -22.971, "lon": -43.182},
    {"nome": "Centro",          "lat": -22.906, "lon": -43.172},
    {"nome": "Tijuca",          "lat": -22.924, "lon": -43.232},
    {"nome": "Bangu",           "lat": -22.875, "lon": -43.465},
    {"nome": "Campo Grande",    "lat": -22.903, "lon": -43.561},
    {"nome": "Santa Cruz",      "lat": -22.918, "lon": -43.685},
    {"nome": "Ilha do Gov.",    "lat": -22.815, "lon": -43.210},
    {"nome": "Niterói",         "lat": -22.883, "lon": -43.104},
    {"nome": "Duque de Caxias", "lat": -22.785, "lon": -43.311},
    {"nome": "Belford Roxo",    "lat": -22.764, "lon": -43.399},
    {"nome": "Nova Iguaçu",     "lat": -22.755, "lon": -43.451},
    {"nome": "São Gonçalo",     "lat": -22.826, "lon": -43.053},
]

OFFSETS_LABEL = {
    "Nova Iguaçu":     (-0.085,  0.045),
    "Belford Roxo":    (-0.025,  0.085),
    "Duque de Caxias": ( 0.050,  0.058),
    "Ilha do Gov.":    ( 0.095,  0.025),
    "São Gonçalo":     ( 0.085,  0.025),
    "Niterói":         ( 0.095, -0.025),
    "Centro":          ( 0.075, -0.060),
    "Copacabana":      ( 0.060, -0.065),
    "Tijuca":          (-0.075, -0.010),
    "Barra da Tijuca": ( 0.000, -0.048),
    "Recreio":         (-0.045, -0.048),
    "Bangu":           (-0.015,  0.045),
    "Campo Grande":    (-0.055,  0.030),
    "Santa Cruz":      (-0.065,  0.038),
}

INDICES_RMRJ = [
    67, 8, 24, 26, 28, 34, 38, 46, 47, 49, 50, 60, 72, 74, 81, 42, 84, 29, 40
]

# Cache em memória para não reler shapefiles a cada atualização
_CACHE_SHAPES = {}


def _carregar_geometrias():
    if "pronto" not in _CACHE_SHAPES:
        caminho_uf = os.path.join(PASTA_PROJETO, "BR_UF_2021.shp")
        caminho_rj = os.path.join(PASTA_PROJETO, "RJ_Municipios_2021.shp")
        shapefile_uf = list(shpreader.Reader(caminho_uf).geometries())
        shapefile_rj = list(shpreader.Reader(caminho_rj).geometries())
        geoms_rmrj = [shapefile_rj[i] for i in INDICES_RMRJ]
        uniao_rmrj = unary_union(geoms_rmrj)
        _CACHE_SHAPES.update({
            "pronto": True,
            "uf": shapefile_uf,
            "rj": shapefile_rj,
            "geoms_rmrj": geoms_rmrj,
            "uniao_rmrj": uniao_rmrj,
            "bounds": uniao_rmrj.bounds,
        })
    return _CACHE_SHAPES


def coletar_pressao_rmrj():
    """Coleta a pressão à superfície atual (tempo real) para o mapa automático."""
    lats = ",".join(str(p["lat"]) for p in PONTOS_RJ)
    lons = ",".join(str(p["lon"]) for p in PONTOS_RJ)
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lats}&longitude={lons}"
        f"&current=surface_pressure"
        f"&timezone=America/Sao_Paulo"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    dados = resp.json()

    linhas = []
    for p, d in zip(PONTOS_RJ, dados):
        cur = d["current"]
        linhas.append({
            "nome": p["nome"],
            "lat": p["lat"],
            "lon": p["lon"],
            "pressao_hpa": float(cur["surface_pressure"]),
            "horario": cur["time"].replace("T", " "),
        })
    return pd.DataFrame(linhas)


def coletar_pressao_rmrj_data_hora(data_str, hora_int):
    """
    Coleta pressão à superfície horária na Open-Meteo para uma data ('YYYY-MM-DD')
    e hora inteira (0 a 23, horário de Brasília) específicas.
    """
    data_obj = datetime.strptime(data_str, "%Y-%m-%d").date()
    hoje = datetime.now().date()

    if data_obj >= (hoje - timedelta(days=60)):
        base_url = "https://api.open-meteo.com/v1/forecast"
    else:
        base_url = "https://archive-api.open-meteo.com/v1/archive"

    lats = ",".join(str(p["lat"]) for p in PONTOS_RJ)
    lons = ",".join(str(p["lon"]) for p in PONTOS_RJ)

    url = (
        f"{base_url}"
        f"?latitude={lats}&longitude={lons}"
        f"&hourly=surface_pressure"
        f"&start_date={data_str}&end_date={data_str}"
        f"&timezone=America/Sao_Paulo"
    )
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    dados = resp.json()

    if isinstance(dados, dict):
        dados = [dados]

    alvo_iso = f"{data_str}T{hora_int:02d}:00"
    linhas = []

    for p, d in zip(PONTOS_RJ, dados):
        hourly = d.get("hourly", {})
        tempos = hourly.get("time", [])
        if alvo_iso not in tempos:
            raise ValueError(f"Horário {alvo_iso} não disponível para {p['nome']}.")

        idx = tempos.index(alvo_iso)
        linhas.append({
            "nome": p["nome"],
            "lat": p["lat"],
            "lon": p["lon"],
            "pressao_hpa": float(hourly["surface_pressure"][idx]),
            "horario": f"{data_str} {hora_int:02d}:00",
        })

    return pd.DataFrame(linhas)


def _plot_windrose(ax, size=0.055, position=(0.91, 0.24)):
    arrow_props = dict(arrowstyle='->', color='black', linewidth=1.5)
    ax.annotate('', xy=(position[0], position[1] + size), xytext=(position[0], position[1] - size),
                arrowprops=arrow_props, xycoords='axes fraction')
    ax.annotate('', xy=(position[0] + size, position[1]), xytext=(position[0] - size, position[1]),
                arrowprops=arrow_props, xycoords='axes fraction')
    ax.text(position[0], position[1] + size + 0.015, 'N', ha='center', va='bottom',
            transform=ax.transAxes, fontsize=9, fontweight='bold')
    ax.text(position[0], position[1] - size - 0.015, 'S', ha='center', va='top',
            transform=ax.transAxes, fontsize=9, fontweight='bold')
    ax.text(position[0] + size + 0.015, position[1], 'L', ha='left', va='center',
            transform=ax.transAxes, fontsize=9, fontweight='bold')
    ax.text(position[0] - size - 0.015, position[1], 'O', ha='right', va='center',
            transform=ax.transAxes, fontsize=9, fontweight='bold')


def _add_scale_bar(ax, length_km=20, location=(0.88, 0.07)):
    ax.plot([location[0] - 0.06, location[0] + 0.06], [location[1], location[1]],
            transform=ax.transAxes, color='black', linewidth=4)
    ax.text(location[0], location[1] - 0.025, f'{length_km} km',
            ha='center', va='top', transform=ax.transAxes, fontsize=9, fontweight='bold')


def _multipolygon_to_path(geom):
    vertices, codes = [], []
    polys = geom.geoms if hasattr(geom, 'geoms') else [geom]
    for poly in polys:
        x, y = poly.exterior.xy
        vertices.extend(zip(x, y))
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(x) - 2) + [Path.CLOSEPOLY])
    return Path(vertices, codes)


def _aplicar_clip(contour_set, clip_patch):
    """Compatível com Matplotlib antigo (<3.8) e novo (>=3.8)."""
    if hasattr(contour_set, "collections"):
        for col in contour_set.collections:
            col.set_clip_path(clip_patch)
    else:
        contour_set.set_clip_path(clip_patch)


def gerar_figura_mapa_pressao(df_pressao):
    horario_ref = df_pressao["horario"].iloc[0]

    shapes = _carregar_geometrias()
    shapefile_uf = shapes["uf"]
    shapefile_rj = shapes["rj"]
    geoms_rmrj = shapes["geoms_rmrj"]
    uniao_rmrj = shapes["uniao_rmrj"]
    minx, miny, maxx, maxy = shapes["bounds"]

    fig = plt.figure(figsize=(10, 7.8), dpi=120)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

    margem_lon = 0.08
    margem_lat = 0.06
    ax.set_extent(
        [minx - margem_lon, maxx + margem_lon, miny - margem_lat, maxy + margem_lat],
        crs=ccrs.PlateCarree(),
    )

    # Fundo e feições geográficas
    ax.add_feature(cf.OCEAN, facecolor="#d6eaf8", zorder=0)
    ax.add_geometries(
        shapefile_uf,
        ccrs.PlateCarree(),
        facecolor="#eaecee",
        edgecolor="#95a5a6",
        linewidth=0.6,
        zorder=1,
    )
    ax.add_geometries(
        shapefile_rj,
        ccrs.PlateCarree(),
        facecolor="#f4f6f7",
        edgecolor="#7f8c8d",
        linewidth=0.5,
        zorder=2,
    )

    # Grade de interpolação
    nx, ny = 220, 220
    grid_lon = np.linspace(minx - margem_lon, maxx + margem_lon, nx)
    grid_lat = np.linspace(miny - margem_lat, maxy + margem_lat, ny)
    LON, LAT = np.meshgrid(grid_lon, grid_lat)

    pontos_xy = np.column_stack([df_pressao["lon"].values, df_pressao["lat"].values])
    valores = df_pressao["pressao_hpa"].values

    rbf = RBFInterpolator(pontos_xy, valores, kernel="thin_plate_spline", smoothing=0.01)
    grade_pts = np.column_stack([LON.ravel(), LAT.ravel()])
    Z = rbf(grade_pts).reshape(LON.shape)
    Z = gaussian_filter(Z, sigma=1.2)

    # Limites da escala de cores
    pmin = np.floor(np.min(valores) * 2) / 2 - 0.5
    pmax = np.ceil(np.max(valores) * 2) / 2 + 0.5
    if pmax - pmin < 2.0:
        meio = (pmax + pmin) / 2.0
        pmin, pmax = meio - 1.0, meio + 1.0
    niveis = np.linspace(pmin, pmax, 25)

    # Recorte (clip) no contorno da RMRJ
    clip_path = _multipolygon_to_path(uniao_rmrj)
    clip_patch = mpatches.PathPatch(
        clip_path, transform=ax.transData, facecolor="none", edgecolor="none"
    )
    ax.add_patch(clip_patch)

    cf_plot = ax.contourf(
        LON,
        LAT,
        Z,
        levels=niveis,
        cmap="RdYlBu_r",
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    _aplicar_clip(cf_plot, clip_patch)

    # Isóbaras (linhas de contorno)
    niveis_lin = np.arange(np.floor(pmin), np.ceil(pmax) + 0.5, 0.5)
    cs_plot = ax.contour(
        LON,
        LAT,
        Z,
        levels=niveis_lin,
        colors="#2c3e50",
        linewidths=0.7,
        alpha=0.65,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    _aplicar_clip(cs_plot, clip_patch)
    ax.clabel(cs_plot, inline=True, fontsize=7.5, fmt="%.1f")

    # Contornos dos municípios da RMRJ
    ax.add_geometries(
        geoms_rmrj,
        ccrs.PlateCarree(),
        facecolor="none",
        edgecolor="#2c3e50",
        linewidth=0.7,
        zorder=5,
    )
    ax.add_geometries(
        [uniao_rmrj],
        ccrs.PlateCarree(),
        facecolor="none",
        edgecolor="black",
        linewidth=1.4,
        zorder=6,
    )

    # Pontos e rótulos
    for _, row in df_pressao.iterrows():
        nome = row["nome"]
        lon = row["lon"]
        lat = row["lat"]
        val = row["pressao_hpa"]
        dx, dy = OFFSETS_LABEL.get(nome, (0.02, 0.02))

        ax.scatter(
            lon,
            lat,
            c="black",
            s=18,
            edgecolor="white",
            linewidth=0.6,
            transform=ccrs.PlateCarree(),
            zorder=7,
        )
        ax.text(
            lon + dx,
            lat + dy,
            f"{nome}\n{val:.1f} hPa",
            fontsize=7.2,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#bdc3c7", alpha=0.82),
            transform=ccrs.PlateCarree(),
            zorder=8,
        )

    # Grade de coordenadas
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.45, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    # Barra de cores
    cbar = fig.colorbar(cf_plot, ax=ax, orientation="vertical", fraction=0.036, pad=0.03)
    cbar.set_label("Pressão Atmosférica à Superfície (hPa)", fontsize=10, fontweight="bold")

    # Rosa dos ventos e barra de escala
    _plot_windrose(ax, size=0.055, position=(0.91, 0.24))
    _add_scale_bar(ax, length_km=20, location=(0.88, 0.07))

    ax.set_title(
        f"Pressão Atmosférica à Superfície — RMRJ\nReferência: {horario_ref} (BRT)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    fig.tight_layout()
    return fig

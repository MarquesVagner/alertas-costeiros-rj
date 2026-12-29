# mapa_thi.py
import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import cartopy.feature as cf
import cartopy.io.shapereader as shpreader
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

# Deslocamentos (dlon, dlat) sem sobreposição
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


def calc_thi_painel(temp_c, ur_pct):
    """Mesma escala do painel operacional (Fahrenheit, limiar crítico = 83)."""
    t_f = 1.8 * temp_c + 32.0
    return t_f - (0.55 - 0.0055 * ur_pct) * (t_f - 58.0)


def coletar_thi_rmrj():
    lats = ",".join(str(p["lat"]) for p in PONTOS_RJ)
    lons = ",".join(str(p["lon"]) for p in PONTOS_RJ)
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lats}&longitude={lons}"
        f"&current=temperature_2m,relative_humidity_2m"
        f"&timezone=America/Sao_Paulo"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    dados = resp.json()

    linhas = []
    for p, d in zip(PONTOS_RJ, dados):
        cur = d["current"]
        temp = float(cur["temperature_2m"])
        ur = float(cur["relative_humidity_2m"])
        linhas.append({
            "nome": p["nome"],
            "lat": p["lat"],
            "lon": p["lon"],
            "temp_c": temp,
            "ur_pct": ur,
            "thi": calc_thi_painel(temp, ur),
            "horario": cur["time"].replace("T", " "),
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


def gerar_figura_mapa_thi(df_thi, limiar_thi=83.0):
    horario_ref = df_thi["horario"].iloc[0]

    caminho_uf = os.path.join(PASTA_PROJETO, "BR_UF_2021.shp")
    caminho_rj = os.path.join(PASTA_PROJETO, "RJ_Municipios_2021.shp")

    shapefile_uf = list(shpreader.Reader(caminho_uf).geometries())
    shapefile_rj = list(shpreader.Reader(caminho_rj).geometries())

    geoms_rmrj = [shapefile_rj[i] for i in INDICES_RMRJ]
    uniao_rmrj = unary_union(geoms_rmrj)
    minx, miny, maxx, maxy = uniao_rmrj.bounds

    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

    margem_x = (maxx - minx) * 0.08
    margem_y = (maxy - miny) * 0.08
    ax.set_extent([minx - margem_x, maxx + margem_x, miny - margem_y, maxy + margem_y], crs=ccrs.PlateCarree())

    ax.add_feature(cf.OCEAN, facecolor='#cfe8f3', zorder=0)
    ax.add_geometries(shapefile_uf, ccrs.PlateCarree(), edgecolor='black', facecolor='#e6e6e6', linewidth=0.4, zorder=1)
    ax.add_geometries(shapefile_rj, ccrs.PlateCarree(), edgecolor='#555555', facecolor='#f2f2f2', linewidth=0.35, zorder=2)

    # Interpolação suavizada (RBF + Gaussiano)
    grid_lon, grid_lat = np.mgrid[minx:maxx:250j, miny:maxy:250j]
    pontos_grade = np.column_stack([grid_lon.ravel(), grid_lat.ravel()])

    rbf = RBFInterpolator(
        df_thi[["lon", "lat"]].values,
        df_thi["thi"].values,
        kernel="thin_plate_spline",
        smoothing=0.05,
    )
    grid_thi = rbf(pontos_grade).reshape(grid_lon.shape)
    grid_thi = gaussian_filter(grid_thi, sigma=2.0)

    # Uma cor TOTALMENTE diferente para cada unidade inteira (70 a 100 = 30 faixas)
    # Sem repetir e sem colocar tons parecidos lado a lado
    niveis = np.arange(70, 101, 1)
    cores_distintas = [
        "#003f5c",  # 70 - Azul petróleo escuro
        "#488f31",  # 71 - Verde folha
        "#ffd166",  # 72 - Amarelo ouro
        "#f77f00",  # 73 - Laranja vivo
        "#d62828",  # 74 - Vermelho puro
        "#6a00f4",  # 75 - Violeta
        "#00bbf9",  # 76 - Azul ciano brilhante
        "#8d5524",  # 77 - Marrom médio
        "#aacc00",  # 78 - Verde limão
        "#ff007f",  # 79 - Rosa choque (magenta)
        "#2a9d8f",  # 80 - Verde-água / turquesa
        "#ffbe0b",  # 81 - Amarelo canário forte
        "#fb5607",  # 82 - Laranja avermelhado
        "#c1121f",  # 83 - Vermelho carmim (Limiar Crítico!)
        "#1d3557",  # 84 - Azul marinho
        "#70e000",  # 85 - Verde neon
        "#b5179e",  # 86 - Roxo magenta
        "#9c6644",  # 87 - Caramelo / ocre escuro
        "#3a86ff",  # 88 - Azul royal
        "#e07a5f",  # 89 - Salmão / terracota
        "#582f0e",  # 90 - Marrom café
        "#00f5d4",  # 91 - Ciano neon
        "#ff006e",  # 92 - Pink vibrante
        "#80b918",  # 93 - Verde oliva claro
        "#3c096c",  # 94 - Roxo berinjela escuro
        "#f4a261",  # 95 - Pêssego / laranja claro
        "#457b9d",  # 96 - Azul aço
        "#590d22",  # 97 - Vinho quase preto
        "#9b5de5",  # 98 - Lavanda vibrante
        "#1b1b1e",  # 99 - Preto grafite
    ]
    cmap_discreto = mcolors.ListedColormap(cores_distintas)
    norm = mcolors.BoundaryNorm(niveis, ncolors=cmap_discreto.N)

    cs = ax.contourf(
        grid_lon, grid_lat, grid_thi,
        levels=niveis,
        cmap=cmap_discreto,
        norm=norm,
        alpha=0.88,
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=3,
    )

    clip_patch = mpatches.PathPatch(
        _multipolygon_to_path(uniao_rmrj),
        transform=ax.transData,
        facecolor="none",
        edgecolor="none",
    )
    ax.add_patch(clip_patch)
    cs.set_clip_path(clip_patch)

    ax.add_geometries(geoms_rmrj, ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=0.8, zorder=5)

    # Barra de cores: muda de 1 em 1, ticks de 1 em 1, rótulos de 5 em 5
    cbar = plt.colorbar(
        cs, ax=ax,
        orientation='vertical',
        pad=0.03,
        shrink=0.82,
        ticks=niveis,
    )
    cbar.set_ticklabels([str(int(v)) if v % 5 == 0 else "" for v in niveis])
    cbar.set_label(f'THI (Limiar crítico = {limiar_thi:.0f})', fontsize=12, fontweight='bold')

    for _, row in df_thi.iterrows():
        cor = cmap_discreto(norm(row['thi']))
        ax.plot(
            row['lon'], row['lat'], 'o',
            color=cor, markeredgecolor='black', markeredgewidth=0.6,
            markersize=7.0, transform=ccrs.PlateCarree(), zorder=6
        )

        dx, dy = OFFSETS_LABEL.get(row['nome'], (0.0, 0.025))
        ax.annotate(
            f"{row['nome']}\n{row['thi']:.1f}",
            xy=(row['lon'], row['lat']),
            xytext=(row['lon'] + dx, row['lat'] + dy),
            xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
            textcoords=ccrs.PlateCarree()._as_mpl_transform(ax),
            fontsize=6.5,
            fontweight='bold',
            color='black',
            ha='center',
            va='center',
            bbox=dict(
                boxstyle='round,pad=0.18',
                facecolor='white',
                alpha=0.88,
                edgecolor='gray',
                linewidth=0.4,
            ),
            arrowprops=dict(
                arrowstyle='-',
                color='#444444',
                linewidth=0.7,
                shrinkA=0,
                shrinkB=3,
            ),
            zorder=7,
        )

    gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                      linewidth=0.3, color='gray', alpha=0.6, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False

    _plot_windrose(ax)
    _add_scale_bar(ax)

    plt.title(f'Mapa Espacial de THI — Região Metropolitana do RJ\nAtualização Open-Meteo: {horario_ref}',
              fontsize=14, fontweight='bold', pad=12)

    fig.tight_layout()
    return fig

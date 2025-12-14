import numpy as np
import pandas as pd

from floris import FlorisModel, WindRose


# -------------------------
# A) Lire les CSV Global Wind Atlas
# -------------------------
def load_dir_probs(path="windFrequencyRose.csv"):
    df = pd.read_csv(path).sort_values("center_degrees")
    wd = df["center_degrees"].to_numpy(dtype=float)
    p = df["value"].to_numpy(dtype=float)
    p = p / p.sum()  # sécurité
    return wd, p


def evenly_spaced_speeds_from_percentiles(path="windSpeed.csv", p_low=10, p_high=90, n_speeds=6):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(path)

    # Conversion robuste (gère "6,75" -> "6.75")
    df["perc"] = pd.to_numeric(df["perc"], errors="coerce")
    df["val"] = df["val"].astype(str).str.replace(",", ".", regex=False)
    df["val"] = pd.to_numeric(df["val"], errors="coerce")

    df = df.dropna(subset=["perc", "val"]).sort_values("perc")
    perc = df["perc"].to_numpy(dtype=float)
    val = df["val"].to_numpy(dtype=float)

    v_low = float(np.interp(p_low, perc, val))
    v_high = float(np.interp(p_high, perc, val))

    # Grille linéaire => espacement constant (exigence FLORIS)
    ws = np.linspace(v_low, v_high, n_speeds)

    # Sécurité : si v_low==v_high (cas rare), on élargit un peu
    if np.allclose(ws[0], ws[-1]):
        ws = np.linspace(v_low, v_low + 0.1, n_speeds)

    return ws


# -------------------------
# B) Construire un WindRose FLORIS (directions x vitesses)
# -------------------------
def build_wind_rose(wd, p_wd, ws):
    # Hypothèse simple : 5 vitesses ~ chacune 20% (si tu n’as pas une vraie distribution par classes)
    p_ws = np.ones(len(ws), dtype=float) / len(ws)

    freq_table = np.outer(p_wd, p_ws)  # shape (n_wd, n_ws), somme = 1
    ti_table = 0.06  # 6% partout (valeur standard si tu n’as pas TI)
    wind_rose = WindRose(
        wind_directions=wd,
        wind_speeds=ws,
        freq_table=freq_table,
        ti_table=ti_table,
    )
    return wind_rose


# -------------------------
# C) Créer un FlorisModel SANS YAML via les defaults
# -------------------------
def make_floris_model(with_wake=True):
    cfg = FlorisModel.get_defaults()  # configuration par défaut :contentReference[oaicite:1]{index=1}
    cfg["farm"]["turbine_type"] = ["NREL_5MW"]  # utilise la turbine de la turbine_library :contentReference[oaicite:2]{index=2}

    if not with_wake:
        # "none" = pas de déficit de vitesse (donc pas de wake)
        cfg["wake"]["model_strings"]["velocity_model"] = "none" # :contentReference[oaicite:3]{index=3}

    return FlorisModel(configuration=cfg)


# -------------------------
# D) Exemple de layout (dans 3km x 3km)
# -------------------------
def example_layout():
    # 3x3 turbines espacées de 700 m (exemple)
    xs = []
    ys = []
    for i in range(3):
        for j in range(3):
            xs.append(500 + i * 700)
            ys.append(500 + j * 700)
    return xs, ys


def main():
    # 1) wind rose depuis tes CSV
    wd, p_wd = load_dir_probs("windFrequencyRose.csv")
    ws = evenly_spaced_speeds_from_percentiles("windSpeed.csv", p_low=10, p_high=90, n_speeds=6)
    ws = np.sort(ws)
    print("wind_speeds used:", ws, "diff:", np.diff(ws))

    wind_rose = build_wind_rose(wd, p_wd, ws)  # FLORIS récupère aussi les fréquences via WindRose :contentReference[oaicite:4]{index=4}

    # 2) layout de départ
    layout_x, layout_y = example_layout()

    # 3) modèle AVEC wake
    f_wake = make_floris_model(with_wake=True)
    f_wake.set(layout_x=layout_x, layout_y=layout_y)
    f_wake.set(wind_data=wind_rose)
    f_wake.run()
    aep_wake = f_wake.get_farm_AEP()  # utilise les fréquences du WindRose :contentReference[oaicite:5]{index=5}

    # 4) modèle SANS wake
    f_nowake = make_floris_model(with_wake=False)
    f_nowake.set(layout_x=layout_x, layout_y=layout_y)
    f_nowake.set(wind_data=wind_rose)
    f_nowake.run()
    aep_nowake = f_nowake.get_farm_AEP()  # :contentReference[oaicite:6]{index=6}

    # 5) résultats
    loss = (aep_nowake - aep_wake) / aep_nowake if aep_nowake > 0 else np.nan
    print("Wind speeds (m/s) used:", ws)
    print(f"AEP wake    : {aep_wake/1e9:.3f} GWh/an")
    print(f"AEP no-wake : {aep_nowake/1e9:.3f} GWh/an")
    print(f"Wake losses : {100*loss:.2f} %")


if __name__ == "__main__":
    main()

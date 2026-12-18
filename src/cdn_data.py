from cdn_class import *
from cdn_paths import INSTANCES_DIR

import json
import numpy as np
import pandas as pd


def diameter(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2D array (N,m)")
    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=2))
    return float(np.max(dist))

import json
import numpy as np
import pandas as pd


def build_case_study_data_from_csv(
    prefix: str = "caida_cdn_small",
    I: int = 10,
    K: int = 8,
    J: int = 1,
    kappa1: float = 1.0,
    kappa2: float = 1.0,
    eps: float = 1e-4,
    eps_tau: float = 1e-6,
    cH_edge: float = 1.0,
    cM_edge: float = 1.5,
    T: float | None = None,
    seed: int | None = None,
):
    demand_path = INSTANCES_DIR / f"{prefix}_demand.csv"
    origins_path = INSTANCES_DIR / f"{prefix}_origins.csv"
    meta_path = INSTANCES_DIR / f"{prefix}_metadata.json"

    df_demand = pd.read_csv(demand_path)
    df_origins = pd.read_csv(origins_path)

    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except FileNotFoundError:
        meta = {}

    if I > len(df_demand):
        raise ValueError(f"Requested I={I}, but demand file has only {len(df_demand)} rows.")
    if K > len(df_origins):
        raise ValueError(f"Requested K={K}, but origins file has only {len(df_origins)} rows.")

    if seed is not None:
        df_demand_sel = df_demand.sample(n=I, random_state=seed).reset_index(drop=True)
        df_origins_sel = df_origins.sample(n=K, random_state=seed).reset_index(drop=True)
    else:
        df_demand_sel = df_demand.iloc[:I].copy().reset_index(drop=True)
        df_origins_sel = df_origins.iloc[:K].copy().reset_index(drop=True)

    # ------------------------------------------------------------
    # Demand data
    # ------------------------------------------------------------
    a = df_demand_sel[["lat", "lon"]].to_numpy(dtype=float)
    xi = df_demand_sel["xi"].to_numpy(dtype=float)
    p_i = df_demand_sel["p_hit"].to_numpy(dtype=float)

    if np.any(p_i < 0) or np.any(p_i > 1):
        raise ValueError("Column p_hit must contain values in [0,1].")

    # Generalized probabilities:
    # p_i_rho[:,0] = p_i, p_i_rho[:,1] = 1-p_i
    p_i_rho = np.column_stack([p_i, 1.0 - p_i]).astype(float)

    # Generalized costs:
    # c_rho[0] = cH, c_rho[1] = cM
    c_rho = np.array([float(cH_edge), float(cM_edge)], dtype=float)
    R = 2

    # ------------------------------------------------------------
    # Origin data
    # ------------------------------------------------------------
    b = df_origins_sel[["lat", "lon"]].to_numpy(dtype=float)

    # ------------------------------------------------------------
    # Dimensions
    # ------------------------------------------------------------
    I_eff = a.shape[0]
    K_eff = b.shape[0]
    m = a.shape[1]

    if b.shape[1] != m:
        raise ValueError(f"Demand points live in R^{m} but origins live in R^{b.shape[1]}")

    # ------------------------------------------------------------
    # Geometry-based bounds
    # ------------------------------------------------------------
    all_coords = np.vstack([a, b])
    Delta = diameter(all_coords)

    if T is None:
        T = Delta

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    meta = dict(meta)
    meta.update({
        "R": 2,
        "request_types": ["H", "M"],
        "request_type_probabilities": {
            "0": "p_i",
            "1": "1-p_i",
        },
        "request_type_costs": {
            "0": "cH_edge",
            "1": "cM_edge",
        },
    })

    # ------------------------------------------------------------
    # Build object without modifying class definition
    # ------------------------------------------------------------
    data = object.__new__(CDNInputData)

    # New fields declared in the class
    data.I = I_eff
    data.J = int(J)
    data.K = K_eff
    data.m = m
    data.R = R

    data.a = np.asarray(a, dtype=float)
    data.b = np.asarray(b, dtype=float)
    data.xi = np.asarray(xi, dtype=float)
    data.p_i_rho = np.asarray(p_i_rho, dtype=float)
    data.c_rho = np.asarray(c_rho, dtype=float)
    

    data.kappa1 = float(kappa1)
    data.kappa2 = float(kappa2)
    data.Delta = float(Delta)
    data.eps = float(eps)
    data.eps_tau = float(eps_tau)
    data.T = float(T)
    data.meta = meta

    # Backward-compatible aliases still used by the current class code
    data.p_i = data.p_i_rho[:, 0].copy()
    data.cH = float(data.c_rho[0])
    data.cM = float(data.c_rho[1])

    # ------------------------------------------------------------
    # Manual validation
    # ------------------------------------------------------------
    if data.a.shape != (data.I, data.m):
        raise ValueError(f"a must have shape {(data.I, data.m)}, got {data.a.shape}")
    if data.b.shape != (data.K, data.m):
        raise ValueError(f"b must have shape {(data.K, data.m)}, got {data.b.shape}")
    if data.xi.shape != (data.I,):
        raise ValueError(f"xi must have shape {(data.I,)}, got {data.xi.shape}")
    if data.p_i_rho.shape != (data.I, data.R):
        raise ValueError(f"p_i_rho must have shape {(data.I, data.R)}, got {data.p_i_rho.shape}")
    if data.c_rho.shape != (data.R,):
        raise ValueError(f"c_rho must have shape {(data.R,)}, got {data.c_rho.shape}")

    if not np.allclose(np.sum(data.p_i_rho, axis=1), 1.0, atol=1e-8):
        raise ValueError("Each row of p_i_rho must sum to 1.")

    if np.any(data.c_rho <= 0):
        raise ValueError("All entries of c_rho must be positive.")
    if data.Delta <= 0:
        raise ValueError("Delta must be positive.")
    if data.T <= 0:
        raise ValueError("T must be positive.")

    return data, df_demand_sel, df_origins_sel



import os
import json
import math
import numpy as np
import pandas as pd


import os
import json
import math
import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R * math.asin(math.sqrt(a))


def detect_column(df, candidates, required=True):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Could not detect any of these columns: {candidates}")
    return None


def nearest_row_to_point(df, lat_col, lon_col, target_lat, target_lon):
    d = (df[lat_col].to_numpy() - target_lat) ** 2 + (df[lon_col].to_numpy() - target_lon) ** 2
    return int(np.argmin(d))


def normalize_positive(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    x = np.maximum(x, 0.0)
    s = x.sum()
    if s <= eps:
        return np.ones_like(x) / len(x)
    return x / s


def construct_western_europe_case_study(
    raw_csv,
    out_prefix=str(INSTANCES_DIR / "caida_cdn_europe_case"),
    I=80,
    K=3,
    seed=0,
    region_bbox=None,
):
    """
    Build a Western/Central Europe CDN case-study dataset and save:
        <out_prefix>_demand.csv
        <out_prefix>_origins.csv
        <out_prefix>_meta.json
    """
    rng = np.random.default_rng(seed)

    # Ensure output folder exists
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(raw_csv)

    lat_col = detect_column(df, ["lat", "latitude", "node_lat", "geo_lat"])
    lon_col = detect_column(df, ["lon", "lng", "longitude", "node_lon", "geo_lon"])
    name_col = detect_column(df, ["city", "place", "location", "node", "label", "name", "site", "id"], required=False)
    country_col = detect_column(df, ["country", "country_code", "cc", "nation"], required=False)
    degree_col = detect_column(df, ["degree", "asn_degree", "traffic", "weight", "score", "rank"], required=False)

    df = df.dropna(subset=[lat_col, lon_col]).copy()

    if region_bbox is None:
        region_bbox = {
            "lat_min": 47.0,
            "lat_max": 53.5,
            "lon_min": -1.5,
            "lon_max": 10.5,
        }

    df_region = df[
        (df[lat_col] >= region_bbox["lat_min"]) &
        (df[lat_col] <= region_bbox["lat_max"]) &
        (df[lon_col] >= region_bbox["lon_min"]) &
        (df[lon_col] <= region_bbox["lon_max"])
    ].copy().reset_index(drop=True)

    if len(df_region) < max(I, 30):
        raise ValueError(
            f"Too few points ({len(df_region)}) in selected region. "
            f"Expand the bounding box or use a denser input file."
        )

    hub_targets = [
        ("Amsterdam", 52.3676, 4.9041),
        ("Frankfurt", 50.1109, 8.6821),
        ("London", 51.5074, -0.1278),
        ("Paris", 48.8566, 2.3522),
        ("Brussels", 50.8503, 4.3517),
    ]

    if K > len(hub_targets):
        raise ValueError(f"K={K} is too large; max supported here is {len(hub_targets)}.")

    hub_targets = hub_targets[:K]

    origin_rows = []
    used_idx = set()

    for hub_name, hub_lat, hub_lon in hub_targets:
        idx = nearest_row_to_point(df_region, lat_col, lon_col, hub_lat, hub_lon)
        if idx in used_idx:
            d = (df_region[lat_col].to_numpy() - hub_lat) ** 2 + (df_region[lon_col].to_numpy() - hub_lon) ** 2
            for cand in np.argsort(d):
                cand = int(cand)
                if cand not in used_idx:
                    idx = cand
                    break
        used_idx.add(idx)

        row = df_region.iloc[idx]
        rec = {
            "origin_id": len(origin_rows),
            "hub_name": hub_name,
            "lat": float(row[lat_col]),
            "lon": float(row[lon_col]),
        }
        if name_col is not None:
            rec["source_name"] = row[name_col]
        if country_col is not None:
            rec["country"] = row[country_col]
        origin_rows.append(rec)

    df_origins = pd.DataFrame(origin_rows)

    hub_lats = df_origins["lat"].to_numpy()
    hub_lons = df_origins["lon"].to_numpy()

    prox_score = []
    for _, row in df_region.iterrows():
        lat = float(row[lat_col])
        lon = float(row[lon_col])
        dmin = min(haversine_km(lat, lon, hl, ho) for hl, ho in zip(hub_lats, hub_lons))
        prox_score.append(1.0 / (1.0 + dmin / 100.0))
    prox_score = np.asarray(prox_score, dtype=float)

    if degree_col is not None:
        deg = df_region[degree_col].to_numpy(dtype=float)
        deg = np.maximum(deg - np.nanmin(deg), 0.0)
        if np.nanmax(deg) > 0:
            deg = deg / np.nanmax(deg)
        topo_score = 0.5 + deg
    else:
        topo_score = np.ones(len(df_region), dtype=float)

    sample_weights = normalize_positive(0.65 * prox_score + 0.35 * topo_score)

    candidate_idx = [i for i in range(len(df_region)) if i not in used_idx]
    if len(candidate_idx) < I:
        raise ValueError(f"Not enough non-origin points to sample I={I} demand points.")

    candidate_weights = normalize_positive(sample_weights[candidate_idx])

    chosen_idx = rng.choice(candidate_idx, size=I, replace=False, p=candidate_weights)
    df_demand_raw = df_region.iloc[chosen_idx].copy().reset_index(drop=True)

    centrality = []
    for _, row in df_demand_raw.iterrows():
        lat = float(row[lat_col])
        lon = float(row[lon_col])
        dmin = min(haversine_km(lat, lon, hl, ho) for hl, ho in zip(hub_lats, hub_lons))
        centrality.append(1.0 / (1.0 + dmin / 150.0))
    centrality = np.asarray(centrality, dtype=float)

    if degree_col is not None:
        local_topo = df_demand_raw[degree_col].to_numpy(dtype=float)
        local_topo = local_topo - np.nanmin(local_topo)
        if np.nanmax(local_topo) > 0:
            local_topo = local_topo / np.nanmax(local_topo)
        else:
            local_topo = np.zeros_like(local_topo)
    else:
        local_topo = rng.uniform(0.0, 1.0, size=I)

    market_score = 0.55 * centrality + 0.45 * local_topo

    base_demand = rng.lognormal(mean=0.0, sigma=0.6, size=I)
    xi = base_demand * (0.8 + 1.8 * market_score)
    xi = xi / np.mean(xi)

    p_i = 0.35 + 0.55 * (market_score - market_score.min()) / max(1e-12, market_score.max() - market_score.min())
    p_i = np.clip(p_i + rng.normal(0.0, 0.03, size=I), 0.25, 0.95)

    demand_rows = []
    for i in range(I):
        row = df_demand_raw.iloc[i]
        rec = {
            "demand_id": i,
            "lat": float(row[lat_col]),
            "lon": float(row[lon_col]),
            "xi": float(xi[i]),
            "p_i": float(p_i[i]),
        }
        if name_col is not None:
            rec["source_name"] = row[name_col]
        if country_col is not None:
            rec["country"] = row[country_col]
        demand_rows.append(rec)

    df_demand = pd.DataFrame(demand_rows)

    demand_file = f"{out_prefix}_demand.csv"
    origins_file = f"{out_prefix}_origins.csv"
    meta_file = f"{out_prefix}_meta.json"

    df_demand.to_csv(demand_file, index=False)
    df_origins.to_csv(origins_file, index=False)

    meta = {
        "raw_csv": raw_csv,
        "out_prefix": out_prefix,
        "I": int(I),
        "K": int(K),
        "seed": int(seed),
        "region_bbox": region_bbox,
        "mean_xi": float(df_demand["xi"].mean()),
        "std_xi": float(df_demand["xi"].std()),
        "mean_p_i": float(df_demand["p_i"].mean()),
        "std_p_i": float(df_demand["p_i"].std()),
        "origin_hubs": df_origins["hub_name"].tolist(),
    }

    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Generated files:")
    print("  ", demand_file)
    print("  ", origins_file)
    print("  ", meta_file)

    return df_demand, df_origins, df_region

# ============================================================
# Example usage
# ============================================================

# if __name__ == "__main__":
#     # Replace with your geolocated CAIDA-derived file
#     raw_csv = "caida_geolocated_points.csv"

#     df_demand, df_origins, df_region = construct_western_europe_case_study(
#         raw_csv=raw_csv,
#         out_prefix="caida_cdn_europe_case",
#         I=80,
#         K=3,
#         seed=0,
#     )

#     print("\nDemand sample:")
#     print(df_demand.head())

#     print("\nOrigins:")
#     print(df_origins)


import numpy as np
import matplotlib.pyplot as plt


def plot_case_study_points_map(
    df_demand,
    df_origins,
    *,
    lat_col_demand="lat",
    lon_col_demand="lon",
    lat_col_origin="lat",
    lon_col_origin="lon",
    demand_label_col=None,
    origin_label_col="hub_name",
    figsize=(10, 8),
    title="Case study: demand points and origin servers",
    show_labels=False,
    zoom=True,
    pad_ratio=0.08,
    demand_size=20,
    origin_size=180,
):
    """
    Plot selected demand points and origin servers on a map background.

    Parameters
    ----------
    df_demand : pandas.DataFrame
        Must contain demand latitude/longitude columns.
    df_origins : pandas.DataFrame
        Must contain origin latitude/longitude columns.
    lat_col_demand, lon_col_demand : str
        Column names for demand coordinates.
    lat_col_origin, lon_col_origin : str
        Column names for origin coordinates.
    demand_label_col : str or None
        Optional column for labeling demand points.
    origin_label_col : str or None
        Optional column for labeling origins.
    figsize : tuple
        Figure size.
    title : str
        Plot title.
    show_labels : bool
        Whether to annotate points.
    zoom : bool
        If True, zoom around the data. Otherwise show Europe-wide bounds.
    pad_ratio : float
        Padding ratio used when zoom=True.
    demand_size : float
        Marker size for demand points.
    origin_size : float
        Marker size for origin servers.
    """

    try:
        import geopandas as gpd
    except ImportError as e:
        raise ImportError(
            "This function requires geopandas. Install it with:\n"
            "    pip install geopandas"
        ) from e

    # Natural Earth world map
    world = gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
    )

    # Convert coordinates
    dlat = np.asarray(df_demand[lat_col_demand], dtype=float)
    dlon = np.asarray(df_demand[lon_col_demand], dtype=float)

    olat = np.asarray(df_origins[lat_col_origin], dtype=float)
    olon = np.asarray(df_origins[lon_col_origin], dtype=float)

    fig, ax = plt.subplots(figsize=figsize)

    # Background map
    world.plot(ax=ax, color="whitesmoke", edgecolor="gray", linewidth=0.5)

    # Demand points
    ax.scatter(
        dlon,
        dlat,
        marker="o",
        s=demand_size,
        alpha=0.85,
        label="Demand points",
        zorder=3,
    )

    # Origin servers
    ax.scatter(
        olon,
        olat,
        marker="*",
        s=origin_size,
        c="red",
        alpha=0.95,
        label="Origin servers",
        zorder=4,
    )

    # Optional labels
    if show_labels:
        if demand_label_col is not None and demand_label_col in df_demand.columns:
            for _, row in df_demand.iterrows():
                ax.text(
                    row[lon_col_demand],
                    row[lat_col_demand],
                    str(row[demand_label_col]),
                    fontsize=7,
                    ha="left",
                    va="bottom",
                    zorder=5,
                )

        if origin_label_col is not None and origin_label_col in df_origins.columns:
            for _, row in df_origins.iterrows():
                ax.text(
                    row[lon_col_origin],
                    row[lat_col_origin],
                    str(row[origin_label_col]),
                    fontsize=9,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                    zorder=5,
                )

    # Bounds
    if zoom:
        all_lat = np.concatenate([dlat, olat])
        all_lon = np.concatenate([dlon, olon])

        lat_min, lat_max = np.min(all_lat), np.max(all_lat)
        lon_min, lon_max = np.min(all_lon), np.max(all_lon)

        dlat_span = max(1e-6, lat_max - lat_min)
        dlon_span = max(1e-6, lon_max - lon_min)

        lat_pad = pad_ratio * dlat_span
        lon_pad = pad_ratio * dlon_span

        ax.set_xlim(lon_min - lon_pad, lon_max + lon_pad)
        ax.set_ylim(lat_min - lat_pad, lat_max + lat_pad)
    else:
        # Europe-ish default window
        ax.set_xlim(-12, 20)
        ax.set_ylim(42, 58)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.4)
    ax.legend()

    plt.show()
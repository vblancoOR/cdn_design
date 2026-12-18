import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cdn_paths import INSTANCES_DIR, RAW_CAIDA_DIR

import bz2
import json
import math
import os
import random
from collections import defaultdict

import numpy as np
import pandas as pd


# ============================================================
# USER PARAMETERS
# ============================================================

FILE_GEO = str(RAW_CAIDA_DIR / "midar-iff.nodes.geo.bz2")
FILE_LINKS = str(RAW_CAIDA_DIR / "midar-iff.links.bz2")
FILE_NODES_AS = str(RAW_CAIDA_DIR / "midar-iff.nodes.as.bz2")

GEO_SUBSAMPLE = 50000
MIN_DEGREE = 2

N_DEMAND = 80
Q_ORIGINS = 3

SEED = 1

XI_MODE = "degree_gamma_mix"   # "degree", "degree_gamma_mix"

P_SCENARIO = "degree_linear"   # "homogeneous", "degree_linear", "zipf_hotspots"
P0 = 0.80
P_MIN = 0.55
P_MAX = 0.95
ALPHA = 1.0

OUT_PREFIX = str(INSTANCES_DIR / "caida_cdn_europe_case")
GENERATE_MAP = True
MAX_MARKERS_ON_MAP = 1500

# Western/Central Europe box
REGION = {
    "name": "western_central_europe",
    "lat_min": 47.0,
    "lat_max": 53.8,
    "lon_min": -1.8,
    "lon_max": 10.8,
}

# Representative hub targets for selecting origins
ORIGIN_TARGETS = [
    ("Amsterdam", 52.3676, 4.9041),
    ("Frankfurt", 50.1109, 8.6821),
    ("London", 51.5074, -0.1278),
    ("Paris", 48.8566, 2.3522),
    ("Brussels", 50.8503, 4.3517),
]


# ============================================================
# HELPERS
# ============================================================

def open_text_maybe_bz2(path: str):
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def clean_token(tok: str) -> str:
    return tok.strip().rstrip(":")


def is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except Exception:
        return False


def extract_node_id_from_tokens(tokens):
    if len(tokens) >= 2 and tokens[0].startswith("node"):
        return clean_token(tokens[1])
    return clean_token(tokens[0])


def extract_two_node_ids_from_link_tokens(tokens):
    node_like = []
    for tok in tokens:
        tok = clean_token(tok)
        if ":" in tok:
            left = tok.split(":")[0]
        else:
            left = tok
        if left.startswith("N"):
            node_like.append(left)

    if len(node_like) >= 2:
        return node_like[0], node_like[1]

    if len(tokens) >= 2:
        return clean_token(tokens[0]), clean_token(tokens[1])

    return None, None


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R * math.asin(math.sqrt(a))


def nearest_row_to_point(df: pd.DataFrame, target_lat: float, target_lon: float):
    d = (df["lat"].to_numpy() - target_lat) ** 2 + (df["lon"].to_numpy() - target_lon) ** 2
    return int(np.argmin(d))


# ============================================================
# GEO SAMPLING
# ============================================================

def reservoir_sample_geo_nodes(path_geo: str, n_sample: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    reservoir = []
    seen = 0

    with open_text_maybe_bz2(path_geo) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            toks = line.split()
            if len(toks) < 3:
                continue

            node = extract_node_id_from_tokens(toks)

            nums = []
            for tok in toks:
                tok2 = clean_token(tok)
                if is_number(tok2):
                    nums.append(float(tok2))
                if len(nums) >= 2:
                    break

            if len(nums) < 2:
                continue

            lat, lon = nums[0], nums[1]
            row = (node, lat, lon)
            seen += 1

            if len(reservoir) < n_sample:
                reservoir.append(row)
            else:
                j = rng.randrange(seen)
                if j < n_sample:
                    reservoir[j] = row

    print(f"  (debug) geo rows seen in file: {seen:,}")

    if not reservoir:
        raise RuntimeError("No valid geo rows parsed from FILE_GEO.")

    return pd.DataFrame(reservoir, columns=["node", "lat", "lon"])


# ============================================================
# ASN
# ============================================================

def load_nodes_as_for_subset(path_nodes_as: str, nodes_subset: set) -> dict:
    mapping = {}

    with open_text_maybe_bz2(path_nodes_as) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            toks = line.split()
            if len(toks) < 2:
                continue

            node = extract_node_id_from_tokens(toks)
            if node not in nodes_subset:
                continue

            asn = None
            for tok in toks[2:] if toks[0].startswith("node") else toks[1:]:
                tok2 = clean_token(tok)
                if tok2.isdigit():
                    asn = tok2
                    break

            mapping[node] = asn

    return mapping


# ============================================================
# DEGREES
# ============================================================

def compute_degrees_on_subset(path_links: str, nodes_subset: set) -> dict:
    deg = defaultdict(int)
    n_links_seen = 0
    n_hits = 0

    with open_text_maybe_bz2(path_links) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            toks = line.split()
            if len(toks) < 2:
                continue

            u, v = extract_two_node_ids_from_link_tokens(toks)
            if u is None or v is None:
                continue

            n_links_seen += 1

            if u in nodes_subset:
                deg[u] += 1
                n_hits += 1
            if v in nodes_subset:
                deg[v] += 1
                n_hits += 1

    print(f"  (debug) links seen: {n_links_seen:,}")
    print(f"  (debug) sampled-node incidences counted: {n_hits:,}")

    return dict(deg)


# ============================================================
# CACHE-HIT SCENARIOS
# ============================================================

def p_hit_homogeneous(n: int) -> np.ndarray:
    return np.full(n, P0, dtype=float)


def p_hit_degree(degvals: np.ndarray) -> np.ndarray:
    d = degvals.astype(float)
    dmin, dmax = float(d.min()), float(d.max())
    if abs(dmax - dmin) < 1e-12:
        return np.full(len(d), (P_MIN + P_MAX) / 2.0, dtype=float)
    x = (d - dmin) / (dmax - dmin)
    return P_MIN + (P_MAX - P_MIN) * x


def p_hit_zipf(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n + 1, dtype=float)
    w = ranks ** (-ALPHA)
    w /= w.max()
    vals = P_MIN + (P_MAX - P_MIN) * w
    perm = rng.permutation(n)
    out = np.empty(n, dtype=float)
    out[perm] = vals
    return out


# ============================================================
# INSTANCE CONSTRUCTION
# ============================================================

def build_regional_instance(df_geo_sample: pd.DataFrame, deg: dict, node_as: dict):
    rng = np.random.default_rng(SEED)

    df = df_geo_sample.copy()
    df["degree"] = df["node"].map(deg).fillna(0).astype(int)
    df["asn"] = df["node"].map(node_as)

    # Restrict to region
    df = df[
        (df["lat"] >= REGION["lat_min"]) &
        (df["lat"] <= REGION["lat_max"]) &
        (df["lon"] >= REGION["lon_min"]) &
        (df["lon"] <= REGION["lon_max"])
    ].copy()

    df = df[df["degree"] >= MIN_DEGREE].reset_index(drop=True)

    print(f"  (debug) rows after region filter: {len(df):,}")
    if len(df) < N_DEMAND + Q_ORIGINS:
        raise ValueError(
            f"After regional and degree filtering, only {len(df)} nodes remain.\n"
            f"Need at least {N_DEMAND + Q_ORIGINS}. "
            f"Increase GEO_SUBSAMPLE or relax filters."
        )

    # Origins: choose nodes nearest to representative hubs, among high-degree nodes
    df_sorted = df.sort_values("degree", ascending=False).reset_index(drop=True)
    top_pool = df_sorted.head(min(500, len(df_sorted))).copy()

    targets = ORIGIN_TARGETS[:Q_ORIGINS]
    origin_rows = []
    used_nodes = set()

    for k, (hub_name, lat0, lon0) in enumerate(targets, start=1):
        cand = top_pool[~top_pool["node"].isin(used_nodes)].copy()
        if cand.empty:
            raise RuntimeError("No more distinct candidates available for origins.")

        idx = nearest_row_to_point(cand.reset_index(drop=True), lat0, lon0)
        row = cand.reset_index(drop=True).iloc[idx]

        used_nodes.add(row["node"])
        origin_rows.append({
            "k": k,
            "hub_name": hub_name,
            "node": row["node"],
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "degree": int(row["degree"]),
            "asn": row["asn"],
        })

    origins = pd.DataFrame(origin_rows)
    origin_nodes = set(origins["node"].tolist())

    # Demand points from remaining regional nodes
    df_dem = df[~df["node"].isin(origin_nodes)].copy()
    if len(df_dem) < N_DEMAND:
        raise ValueError("Not enough non-origin nodes to sample demand points.")

    # Weighted sampling: prefer moderate/high-degree nodes but keep diversity
    weights = df_dem["degree"].to_numpy(dtype=float) + 1.0
    weights = weights / weights.sum()

    chosen_idx = rng.choice(df_dem.index.to_numpy(), size=N_DEMAND, replace=False, p=weights)
    demand = df_dem.loc[chosen_idx].copy().reset_index(drop=True)
    demand["i"] = np.arange(1, N_DEMAND + 1)

    degvals = demand["degree"].to_numpy(dtype=float)

    if XI_MODE == "degree":
        xi = np.maximum(degvals, 1.0)
        xi = xi / xi.mean()
    elif XI_MODE == "degree_gamma_mix":
        degnorm = (degvals - degvals.min()) / (degvals.max() - degvals.min() + 1e-12)
        noise = rng.gamma(shape=2.0, scale=1.0, size=N_DEMAND)
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-12)
        xi = 0.7 * (0.2 + degnorm) + 0.3 * (0.2 + noise)
        xi = xi / xi.mean()
    else:
        raise ValueError("Unknown XI_MODE")

    if P_SCENARIO == "homogeneous":
        p_hit = p_hit_homogeneous(N_DEMAND)
    elif P_SCENARIO == "degree_linear":
        p_hit = p_hit_degree(degvals)
    elif P_SCENARIO == "zipf_hotspots":
        p_hit = p_hit_zipf(N_DEMAND, seed=SEED)
    else:
        raise ValueError("Unknown P_SCENARIO")

    demand["xi"] = xi
    demand["p_hit"] = p_hit

    demand = demand[["i", "node", "lat", "lon", "degree", "xi", "p_hit", "asn"]]

    meta = {
        "seed": SEED,
        "geo_subsample": GEO_SUBSAMPLE,
        "min_degree": MIN_DEGREE,
        "region": REGION,
        "n_demand": N_DEMAND,
        "q_origins": Q_ORIGINS,
        "xi_mode": XI_MODE,
        "p_scenario": P_SCENARIO,
        "origin_targets": [x[0] for x in targets],
        "stats": {
            "geo_sample_rows": int(len(df_geo_sample)),
            "after_region_degree_filter": int(len(df)),
            "xi_mean": float(np.mean(xi)),
            "p_hit_mean": float(np.mean(p_hit)),
        },
    }

    return demand, origins, meta


# ============================================================
# MAP
# ============================================================

def create_map(demand: pd.DataFrame, origins: pd.DataFrame, out_html: str):
    import folium
    from folium.plugins import MarkerCluster

    center = [float(demand["lat"].mean()), float(demand["lon"].mean())]
    m = folium.Map(location=center, zoom_start=5, tiles="CartoDB positron")

    dem = demand.copy()
    if len(dem) > MAX_MARKERS_ON_MAP:
        dem = dem.sample(MAX_MARKERS_ON_MAP, random_state=SEED).reset_index(drop=True)

    pmin, pmax = float(dem["p_hit"].min()), float(dem["p_hit"].max())
    if abs(pmax - pmin) < 1e-12:
        pmax = pmin + 1e-12

    def color_for(p):
        t = (p - pmin) / (pmax - pmin)
        r = int(255 * t)
        b = int(255 * (1 - t))
        return f"#{r:02x}00{b:02x}"

    cluster = MarkerCluster().add_to(m)

    for _, r in dem.iterrows():
        col = color_for(float(r["p_hit"]))
        folium.CircleMarker(
            location=[float(r["lat"]), float(r["lon"])],
            radius=4,
            color=col,
            fill=True,
            fill_color=col,
            fill_opacity=0.75,
            popup=(
                f"i={int(r['i'])}, xi={float(r['xi']):.3f}, "
                f"p_hit={float(r['p_hit']):.3f}, deg={int(r['degree'])}"
            ),
        ).add_to(cluster)

    for _, r in origins.iterrows():
        folium.Marker(
            location=[float(r["lat"]), float(r["lon"])],
            icon=folium.Icon(color="red"),
            popup=f"origin {int(r['k'])} ({r['hub_name']}), deg={int(r['degree'])}",
        ).add_to(m)

    m.save(out_html)


# ============================================================
# MAIN
# ============================================================

def main():
    random.seed(SEED)
    np.random.seed(SEED)

    outdir = os.path.dirname(OUT_PREFIX)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    print("Sampling GEO nodes...")
    geo_sample = reservoir_sample_geo_nodes(FILE_GEO, GEO_SUBSAMPLE, seed=SEED)
    print(f"  geo sample rows: {len(geo_sample):,}")

    nodes_subset = set(geo_sample["node"].tolist())

    print("Loading ASN mapping...")
    node_as = load_nodes_as_for_subset(FILE_NODES_AS, nodes_subset)
    print(f"  node->asn mappings: {len(node_as):,}")

    print("Computing degrees on sampled GEO nodes...")
    deg = compute_degrees_on_subset(FILE_LINKS, nodes_subset)
    print(f"  degree entries: {len(deg):,}")

    print("Building regional case-study instance...")
    demand, origins, meta = build_regional_instance(geo_sample, deg, node_as)

    demand.to_csv(OUT_PREFIX + "_demand.csv", index=False)
    origins.to_csv(OUT_PREFIX + "_origins.csv", index=False)

    with open(OUT_PREFIX + "_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    if GENERATE_MAP:
        print("Creating map...")
        create_map(demand, origins, OUT_PREFIX + "_map.html")

    print("Done.")
    print("Files generated:")
    print(" ", OUT_PREFIX + "_demand.csv")
    print(" ", OUT_PREFIX + "_origins.csv")
    print(" ", OUT_PREFIX + "_metadata.json")
    if GENERATE_MAP:
        print(" ", OUT_PREFIX + "_map.html")


if __name__ == "__main__":

    print("cwd:", os.getcwd())
    print("exists?", os.path.exists(FILE_GEO))
    main()
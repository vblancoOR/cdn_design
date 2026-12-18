import numpy as np
import matplotlib.pyplot as plt

def plot_edge_locations_list(
    data,
    X,
    *,
    title="Edge locations",
    edge_marker="s",
    edge_size=25,
    alpha=0.5,
    show_labels=True,
    figsize=(8, 6),
):
    """
    Plot demand points a_i, origin servers b_k, and a list of edge-location sets X.

    Parameters
    ----------
    data : dict or CDNInputData
        Must contain/define:
            I, J, K, m, a, b
    X : list of array-like
        Each element X[t] must be an array of shape (J,2) (or (J,m) with m=2).
        All edge locations from all arrays are plotted.
    title : str
        Plot title.
    edge_marker : str
        Marker used for edge locations.
    edge_size : float
        Marker size for edge locations.
    alpha : float
        Transparency for edge locations.
    show_labels : bool
        Whether to show legend.
    figsize : tuple
        Figure size.
    """

    # Accept both dict-style data and dataclass-style data
    if isinstance(data, dict):
        I = int(data["I"])
        J = int(data["J"])
        K = int(data["K"])
        m = int(data["m"])
        a = np.asarray(data["a"], dtype=float)
        b = np.asarray(data["b"], dtype=float)
    else:
        I = int(data.I)
        J = int(data.J)
        K = int(data.K)
        m = int(data.m)
        a = np.asarray(data.a, dtype=float)
        b = np.asarray(data.b, dtype=float)

    if m != 2:
        raise ValueError(f"This plotting function only supports m=2, got m={m}.")

    fig, ax = plt.subplots(figsize=figsize)

    # Demand points
    ax.scatter(a[:, 1], a[:, 0], marker="o", s=5,label="$a_i$")

    # Origin servers
    ax.scatter(b[:, 1], b[:, 0], marker="*", s=edge_size,label="$b_k$")

    # Plot all edge-location sets
    first_edge = True
    for t, x in enumerate(X):
        x = np.asarray(x, dtype=float)

        if x.ndim != 2:
            raise ValueError(f"X[{t}] must be a 2D array, got ndim={x.ndim}.")
        if x.shape[1] != 2:
            raise ValueError(f"X[{t}] must have shape (?,2), got {x.shape}.")
        if x.shape[0] != J:
            raise ValueError(f"X[{t}] must have {J} rows, got {x.shape[0]}.")

        ax.scatter(
            x[:, 1],
            x[:, 0],
            marker=edge_marker,
            s=edge_size,
            c="k",
            alpha=alpha,
            label="edge locations" if first_edge else None,
        )
        first_edge = False

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.axis("equal")
    ax.grid(True, linewidth=0.3)

    if show_labels:
        ax.legend()

    plt.show()


import numpy as np
import matplotlib.pyplot as plt

import geopandas as gpd

def load_world_map():
    url = "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
    world = gpd.read_file(url)
    return world

def plot_cdn_solution_worldmap(
    data,
    x,
    z,
    y,
    *,
    title="CDN solution on world map",
    figsize=(12, 8),
):
    import numpy as np
    import matplotlib.pyplot as plt

    world = load_world_map()

    # unpack data
    if isinstance(data, dict):
        I = int(data["I"])
        J = int(data["J"])
        K = int(data["K"])
        a = np.asarray(data["a"])
        b = np.asarray(data["b"])
    else:
        I = int(data.I)
        J = int(data.J)
        K = int(data.K)
        a = np.asarray(data.a)
        b = np.asarray(data.b)

    x = np.asarray(x)
    z = np.asarray(z)
    y = np.asarray(y)

    fig, ax = plt.subplots(figsize=figsize)

    # world background
    world.plot(ax=ax, color="whitesmoke", edgecolor="gray", linewidth=0.4)

    # user -> edge lines
    for i in range(I):
        for j in range(J):
            if z[i, j] > 0.5:
                ax.plot(
                    [a[i,1], x[j,1]],
                    [a[i,0], x[j,0]],
                    color="steelblue",
                    linewidth=0.6,
                    alpha=0.6
                )

    # edge -> origin lines
    for j in range(J):
        for k in range(K):
            if y[j, k] > 0.5:
                ax.plot(
                    [x[j,1], b[k,1]],
                    [x[j,0], b[k,0]],
                    color="darkred",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.7
                )

    # points
    ax.scatter(a[:,1], a[:,0], s=10, marker="o", label="$a_i$")
    ax.scatter(x[:,1], x[:,0], s=30, marker="s", c="black", label="$x_j$")
    ax.scatter(b[:,1], b[:,0], s=80, marker="*", label="$b_k$")

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.axis("off")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)

    ax.legend()
    plt.show()
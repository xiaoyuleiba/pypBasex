"""Plot the NPZ study and optional benchmark JSON lines in build/uncertainty."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

OUT = Path("build/uncertainty")


def load(name):
    with np.load(OUT / f"{name}.npz") as data:
        return dict(data)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def compare(d):
    r = d["r"]
    fig, axes = plt.subplots(5, 3, figsize=(12, 12), layout="constrained", sharex=True)
    for i, (a, b, c) in enumerate(axes):
        a.plot(r, d["sd"][i], label="Analytical")
        a.plot(r, d["mc"][i], "x", label="MC")
        a.set_ylabel(f"H{i} SD (density units)")
        b.plot(r, d["ratio"][i], ".-")
        b.axhline(1, color="0.5", ls=":")
        b.set_ylabel("Analytical / MC SD")
        x, y = (d["bs"][i], d["bmc"][i]) if i < 4 else (d["qs"], d["qmc"])
        c.semilogy(r, x)
        c.semilogy(r, np.where(d["valid"], y, np.nan), "x")
        c.set_ylabel(("b" + str(i + 1) if i < 4 else "PECD") + " SD (unitless)")
    for a in axes[-1]:
        a.set_xlabel("Radius (px)")
    axes[0, 0].legend()
    fig.suptitle(
        "Chiral shell   |   5,000 draws   |   seed 3132   |   ratios shown at valid denominators"
    )
    save(fig, "radial")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    axes[0, 0].plot(r, 4 * np.pi * r**2 * d["truth"][0])
    axes[0, 0].set(xlabel="Radius (px)", ylabel="True yield (counts / px)")
    axes[0, 1].bar(np.arange(1, 5), d["truth"][1:, 6] / d["truth"][0, 6])
    axes[0, 1].set(xlabel="Degree", ylabel="True b (unitless)", xticks=range(1, 5))
    for ax, key, title in zip(axes[1], ["cov", "empirical"], ["Analytical", "MC"]):
        matrix = d[key][:, :, 6]
        s = np.sqrt(matrix.diagonal())
        corr = matrix / np.outer(s, s)
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        for (i, j), v in np.ndenumerate(corr):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.65 else "black",
            )
        ax.set(title=f"{title} correlation at 6 px", xlabel="Degree", ylabel="Degree")
    fig.colorbar(im, ax=axes[1], label="Correlation")
    save(fig, "shell")


def scaling(d):
    levels = [load(name) for name in ("low", "medium", "chiral", "high")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for ax, keys, label in zip(
        axes[0],
        [("sd", "mc"), ("qs", "qmc")],
        ["H0 SD (density units)", "PECD SD (unitless)"],
    ):
        for key, style, title in zip(keys, ["-", "x"], ["Analytical", "MC"]):
            ax.loglog(
                [a["counts"] for a in levels],
                [a[key].reshape(-1, 11)[0, 6] for a in levels],
                style,
                label=title,
            )
        ax.set(xlabel="Expected total counts", ylabel=label)
        ax.legend()
    trunc = load("truncated")
    for ax, key, label in zip(
        axes[1], ["bias", "sd"], ["Bias (density units)", "Variance (density units²)"]
    ):
        for a in [d, trunc]:
            y = a[key][0]
            ax.plot(a["r"], y if key == "bias" else y**2, label=f"rcond = {a['cut']}")
        ax.set(xlabel="Radius (px)", ylabel=label)
        ax.legend()
    save(fig, "scaling")


def timing(path):
    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    labels = [f"{d['size']} / {d['block']}" for d in rows]
    for key in ["prepare_factor_s", "nominal", "analytical", "repeat", "mc100"]:
        axes[0].semilogy(labels, [d[key] for d in rows], "o-", label=key)
    axes[0].legend()
    axes[0].set_ylabel("Wall time (s)")
    axes[1].bar(labels, [d["peak_mib"] for d in rows])
    axes[1].set_ylabel("Process peak RSS (MiB)")
    for ax in axes:
        ax.set_xlabel("Detector side (px) / radii per block")
    save(fig, "benchmark")


if __name__ == "__main__":
    data = load("chiral")
    compare(data)
    scaling(data)
    path = OUT / "timing.jsonl"
    if path.exists():
        timing(path)

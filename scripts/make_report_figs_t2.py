"""Task 2 report figures (vector PDF) built only from the exported results in results/task2/.

    python scripts/make_report_figs_t2.py

Writes results/task2/report_figs/{fig_t2a,fig_t2b_curves,fig_t2b_heatmap}.pdf and prints,
for every figure, the exact source files it read. Nothing under results/task2/{a,b,c,tables,plots}
is modified.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T2 = ROOT / "results" / "task2"
OUT = T2 / "report_figs"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "legend.frameon": False,
    "savefig.bbox": None,  # fixed page size = figsize (layouts below fit inside it)
})

# Okabe-Ito (colourblind safe). One fixed colour per entity across every figure; no colour is
# reused for two different entities.
OKABE = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}
# Task 2A methods
A_METHODS = ["dense", "tiled", "sdpa", "sdpa_math"]
A_LABEL = {"dense": "dense", "tiled": "tiled", "sdpa": "SDPA auto", "sdpa_math": "SDPA math"}
A_COLOUR = {"dense": OKABE["black"], "tiled": OKABE["orange"], "sdpa": OKABE["blue"],
            "sdpa_math": OKABE["green"]}
REGIME_LS = {"mixed": "-", "near": "--"}
# Task 2B mechanisms (dense keeps its Task 2A colour; no other colour is shared)
M_COLOUR = {"dense": OKABE["black"], "window": OKABE["sky"], "linear": OKABE["vermillion"],
            "dilated": OKABE["purple"], "local_linear": "#7A7A7A"}

SEEDS = (6304, 6305, 6306)
MECH_ORDER = ["dense", "window", "linear", "dilated", "local_linear"]
MECH_LABEL = {"dense": "dense", "window": "window", "linear": "linear",
              "dilated": "local/dilated", "local_linear": "local_linear (B3)"}
STEP_OF = {"dense": "B1", "window": "B1", "linear": "B2", "dilated": "B2", "local_linear": "B3"}

_READ: dict[str, list[Path]] = defaultdict(list)


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def _open(fig: str, p: Path):
    _READ[fig].append(p)
    return open(p, newline="")


def panel_letter(ax, i, x=0.02, y=0.97, **kw):
    ax.text(x, y, f"({chr(97 + i)})", transform=ax.transAxes, fontweight="bold",
            va="top", ha="left", fontsize=7.5, **kw)


# ---------------------------------------------------------------- Figure 1: Task 2A
def fig_t2a():
    name = "fig_t2a"
    src = T2 / "tables" / "a_conditions.csv"
    with _open(name, src) as f:
        rows = list(csv.DictReader(f))
    Ls = sorted({int(r["L"]) for r in rows})
    data = {}  # (dtype, method) -> {L: row}; only status == ok
    for r in rows:
        if r["method"] in A_METHODS and r["status"] == "ok":
            data.setdefault((r["dtype"], r["method"]), {})[int(r["L"])] = r

    def series(dtype, method, col):
        d = data.get((dtype, method), {})
        # NaN for missing / non-ok conditions -> matplotlib breaks the line, no interpolation
        return np.array([float(d[L][col]) if L in d and d[L][col] != "" else np.nan for L in Ls])

    # 3 panels: FP16 time, FP32 time, FP16 peak allocated memory (FP32 memory is in the caption/table)
    panels = [("fp16", "fwdbwd_ms", "fwd_ms", "FP16 time (ms)"),
              ("fp32", "fwdbwd_ms", "fwd_ms", "FP32 time (ms)"),
              ("fp16", "fwdbwd_peak_alloc_mb", "fwd_peak_alloc_mb", "FP16 peak allocated (MB)")]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0))
    for k, (dtype, c_fb, c_f, ylab) in enumerate(panels):
        ax = axes[k]
        for m in A_METHODS:
            kw = dict(color=A_COLOUR[m], marker="o", ms=2.0)
            ax.plot(Ls, series(dtype, m, c_fb), ls="-", **kw)
            ax.plot(Ls, series(dtype, m, c_f), ls="--", mfc="white", mew=0.7, **kw)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels(["256", "", "1k", "", "4k", "8k"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylabel(ylab)
        ax.set_xlabel("sequence length $L$")
        ax.grid(True, which="major", lw=0.3, alpha=0.4)
        panel_letter(ax, k, x=0.04, y=0.96)
    handles = [Line2D([], [], color=A_COLOUR[m], marker="o", ms=2.5, label=A_LABEL[m]) for m in A_METHODS]
    handles += [Line2D([], [], color="0.3", ls="-", label="forward+backward"),
                Line2D([], [], color="0.3", ls="--", label="forward only")]
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.87))
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handlelength=2.0)
    return name, fig


# ---------------------------------------------------------------- Task 2B run loading
def _runs():
    runs = sorted((T2 / "b" / "runs").glob("*"))
    return [r for r in runs if r.is_dir()]


def _parse(run_dir: Path):
    # <attn>_K<k>_<regime>_s<seed>, attn may contain '_' (local_linear)
    parts = run_dir.name.split("_")
    seed = int(parts[-1][1:])
    regime = parts[-2]
    K = int(parts[-3][1:])
    attn = "_".join(parts[:-3])
    return attn, K, regime, seed


def _configs():
    cfg = defaultdict(dict)  # (attn, K, regime) -> {seed: dir}
    for d in _runs():
        attn, K, regime, seed = _parse(d)
        if seed in SEEDS:
            cfg[(attn, K, regime)][seed] = d
    def key(c):
        return (MECH_ORDER.index(c[0]), c[1], c[2])
    return dict(sorted(cfg.items(), key=lambda kv: key(kv[0])))


# ---------------------------------------------------------------- Figure 2: learning curves
def fig_t2b_curves():
    name = "fig_t2b_curves"
    cfgs = _configs()
    win = 50
    # 3 panels by training K; colour = mechanism, line style = training regime
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0), sharey=True)
    for p, Kp in enumerate((4, 8, 16)):
        ax = axes[p]
        for (attn, K, regime), seeds in cfgs.items():
            if K != Kp:
                continue
            curves = []
            for s in SEEDS:
                src = seeds[s] / "curves.json"
                with _open(name, src) as f:
                    loss = np.asarray(json.load(f)["loss"], dtype=float)
                curves.append(np.convolve(loss, np.ones(win) / win, mode="valid"))  # trailing 50-update MA
            n = min(len(c) for c in curves)
            C = np.stack([c[:n] for c in curves])
            x = np.arange(win, win + n)
            col, ls = M_COLOUR[attn], REGIME_LS[regime]
            ax.fill_between(x, C.min(0), C.max(0), color=col, alpha=0.2, lw=0)
            ax.plot(x, C.mean(0), color=col, ls=ls, lw=1.0, label=f"{MECH_LABEL[attn]} {regime}")
        for v in (math.log(64), math.log(16)):
            ax.axhline(v, color=OKABE["grey"], ls=":", lw=0.8)
        ax.set_xlim(0, 4500)
        ax.set_ylim(-0.1, 4.6)
        ax.set_xticks([0, 1000, 2000, 3000, 4000])
        ax.set_xticklabels(["0", "1k", "2k", "3k", "4k"])
        ax.set_xlabel("update")
        ax.text(1.0, 1.02, f"trained at K={Kp}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
        ax.text(0.0, 1.02, f"({chr(97 + p)})", transform=ax.transAxes, ha="left", va="bottom",
                fontweight="bold", fontsize=7.5)
        ax.grid(True, lw=0.3, alpha=0.4)
    for v, lab in [(math.log(64), r"$\ln 64$"), (math.log(16), r"$\ln 16$")]:
        axes[-1].text(1.02, v, lab, transform=axes[-1].get_yaxis_transform(), ha="left", va="center",
                      fontsize=6, color="0.3")
    axes[0].set_ylabel("train loss (50-upd. MA)")
    # one legend for all three panels (same encoding everywhere): colour = mechanism, style = regime
    handles = [Line2D([], [], color=M_COLOUR[m], label=MECH_LABEL[m]) for m in MECH_ORDER]
    handles += [Line2D([], [], color="0.3", ls="-", label="mixed-trained"),
                Line2D([], [], color="0.3", ls="--", label="near-trained"),
                matplotlib.patches.Patch(color="0.5", alpha=0.3, lw=0, label="seed min–max")]
    fig.tight_layout(w_pad=0.4, rect=(0, 0, 0.955, 0.82))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handlelength=1.8, handletextpad=0.4, fontsize=6)
    return name, fig


# ---------------------------------------------------------------- Figure 3: distance x load heatmap
def _row_label(cfg, tK):
    attn, K, regime = cfg
    return f"{attn} K{K}-{regime} | test K={tK}"


def fig_t2b_heatmap():
    name = "fig_t2b_heatmap"
    cfgs = _configs()
    binw, maxd = 16, 256
    nb = maxd // binw
    test_Ks = [4, 8, 16]
    rows = []  # (cfg, testK, acc[nb] masked)
    for (attn, K, regime), seeds in cfgs.items():
        for tK in test_Ks:
            n = np.zeros(nb)
            c = np.zeros(nb)
            for s in SEEDS:
                src = seeds[s] / "summary.json"
                with _open(name, src) as f:
                    bkd = json.load(f)["test"]["by_K_distance"][f"K{tK}"]
                nn = np.asarray(bkd["n"], dtype=float)[:maxd]
                cc = np.asarray(bkd["correct"], dtype=float)[:maxd]
                n += nn.reshape(nb, binw).sum(1)
                c += cc.reshape(nb, binw).sum(1)
            acc = np.ma.masked_where(n == 0, np.divide(c, np.where(n == 0, 1, n)))
            rows.append(((attn, K, regime), tK, acc))
    groups = [[r for r in rows if STEP_OF[r[0][0]] == "B1"],
              [r for r in rows if STEP_OF[r[0][0]] != "B1"]]
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("white")

    nmax = max(len(g) for g in groups)
    fig = plt.figure(figsize=(5.5, 3.0))
    # two heatmap panels + colourbar; heights proportional to row count (same row height)
    W, H = 5.5, 3.0
    top, bot = 0.12, 0.40
    rowh = (H - top - bot) / nmax
    # label widths measured at 6 pt bold, so panel (b)'s labels never run into panel (a)
    rend = fig.canvas.get_renderer()

    def lab_w(g):
        ws = []
        for cfg, tK, _ in g:
            t = fig.text(0, 0, _row_label(cfg, tK), fontsize=6, fontweight="bold")
            ws.append(t.get_window_extent(rend).width / fig.dpi)
            t.remove()
        return max(ws) + 0.06
    lw = [lab_w(g) for g in groups]
    hmw = (W - lw[0] - lw[1] - 0.12 - 0.22) / 2
    left_lab, gap = lw[0], lw[1] + 0.12
    axes = []
    for gi, g in enumerate(groups):
        x0 = left_lab + gi * (hmw + gap)
        h = rowh * len(g)
        ax = fig.add_axes([x0 / W, (H - top - h) / H, hmw / W, h / H])
        axes.append(ax)
        M = np.ma.vstack([r[2] for r in g])
        im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                       extent=(0, maxd, len(g), 0))
        ax.axvline(126, color="white", ls=":", lw=1.0)
        ax.axvline(126, color="black", ls=(0, (1, 2)), lw=0.6)
        labels = []
        prev = None
        for ri, (cfg, tK, _) in enumerate(g):
            attn, K, regime = cfg
            if prev is not None and cfg != prev:
                ax.axhline(ri, color="white", lw=1.2)
            prev = cfg
            labels.append(_row_label(cfg, tK))
            if tK == K:  # training-K row: white-over-black box, visible on both ends of the map
                for ec, lwid, z in (("white", 1.8, 5), ("black", 0.8, 6)):
                    ax.add_patch(Rectangle((1.2, ri + 0.1), maxd - 2.4, 0.8, fill=False,
                                           ec=ec, lw=lwid, zorder=z))
        ax.set_yticks(np.arange(len(g)) + 0.5)
        ax.set_yticklabels(labels, fontsize=6)
        for lab, (cfg, tK, _) in zip(ax.get_yticklabels(), g):
            if tK == cfg[1]:
                lab.set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=1.5)
        ax.set_xticks([0, 64, 128, 192, 256])
        ax.set_xlabel("key–query distance $d$")
        ax.text(-0.02, 1.0, f"({chr(97 + gi)})", transform=ax.transAxes, ha="right", va="bottom",
                fontweight="bold", fontsize=7.5)
    # horizontal colourbar + marker legend in the free space under panel (b)
    pb = axes[1].get_position()
    cax = fig.add_axes([pb.x0, pb.y0 - 0.15, pb.width, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("accuracy (3 seeds pooled)", fontsize=6.5, labelpad=1)
    cb.ax.tick_params(labelsize=6)
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec="black", lw=0.8, label="trained-K row (boxed, bold)"),
               Line2D([], [], color="black", ls=(0, (1, 2)), lw=0.8, label=r"$d=126=2(W{-}1)$, $W=64$"),
]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(pb.x0 - 0.2, pb.y0 - 0.235),
               handlelength=1.6, fontsize=6, borderaxespad=0)
    return name, fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for build in (fig_t2a, fig_t2b_curves, fig_t2b_heatmap):
        name, fig = build()
        path = OUT / f"{name}.pdf"
        fig.savefig(path)
        plt.close(fig)
        srcs = sorted(set(_READ[name]))
        print(f"{_rel(path)}  <- {len(srcs)} source file(s):")
        for s in srcs:
            print(f"    {_rel(s)}")


if __name__ == "__main__":
    main()

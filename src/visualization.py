"""All figures of the repository.

plot_sets draws Figure 1 of the paper. style="print" is the version of the paper (serif,
white background); style="dark" is the dark theme used in the README.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm

COLORS = {
    'primary':   '#2ecc71',
    'danger':    '#e74c3c',
    'warning':   '#e67e22',
    'info':      '#3498db',
    'neutral':   '#95a5a6',
    'highlight': '#f1c40f',
}
DARK = '#0d1117'
NAMES = {"NFP/neg": "NFP, negative", "CPI/neg": "CPI, negative", "FOMC/neg": "FOMC, negative",
         "CPI/pos": "CPI, positive", "FOMC/pos": "FOMC, positive", "NFP/pos": "NFP, positive"}
XMIN, XMAX = -4.6, 5.2


def _style(style):
    """Colours and fonts of the two styles."""
    if style == "dark":
        return dict(bg=DARK, ink='white', bar=COLORS['info'], note=COLORS['neutral'], spine='#333',
                    rc={"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    for f in fm.findSystemFonts():
        if "lmroman10-" in f.lower():
            fm.fontManager.addfont(f)
    have = {f.name for f in fm.fontManager.ttflist}
    serif = next(f for f in ("LM Roman 10", "Latin Modern Roman", "CMU Serif", "DejaVu Serif") if f in have)
    return dict(bg='white', ink='#111111', bar='#3b5f85', note='#6b6b6b', spine='#111111',
                rc={"font.family": serif, "mathtext.fontset": "cm"})


def _rows(cells, zlb):
    """Sets of the six cells and of the two NFP/neg subcells, as (label, (lo, hi) or None)."""
    def st(r):
        return None if pd.isna(r.set_A_lo) else (r.set_A_lo, r.set_A_hi)
    c = cells.set_index("cell")
    z = zlb[zlb.cell == "NFP/neg"].set_index("zlb")
    top = [(NAMES[k], st(c.loc[k])) for k in NAMES]
    bottom = [("Zero lower bound", st(z.loc[True])), ("Other years", st(z.loc[False]))]
    return top, bottom


def _panel(ax, rows, title, letter, dy, s):
    for k, (_, st) in enumerate(rows):
        y = len(rows) - 1 - k
        if st is None:
            ax.text(0.12, y, "n.d.", va="center", ha="left", color=s["note"], fontsize=8)
            continue
        a, b = max(st[0], XMIN + 0.55), min(st[1], XMAX)
        ax.plot([a, b], [y, y], color=s["bar"], lw=5.5, solid_capstyle="butt", zorder=2)
        if st[0] < XMIN:
            ax.annotate("", xy=(XMIN + 0.12, y), xytext=(a + 0.02, y),
                        arrowprops=dict(arrowstyle="->", color=s["bar"], lw=1.4))
            ax.text(a + 0.25, y + 0.42, f"to ${st[0]:.1f}$", va="center", ha="left", color=s["note"], fontsize=8)
    ax.axvline(0, color=s["ink"], lw=0.8, zorder=1)
    ax.set_facecolor(s["bg"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], color=s["ink"])
    ax.tick_params(axis="x", colors=s["ink"], labelsize=8, direction="out")
    ax.tick_params(axis="y", colors=s["ink"], labelsize=8, length=0)
    for side, spine in ax.spines.items():
        spine.set_color(s["spine"])
        spine.set_visible(side in ("left", "bottom"))
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_title(title, color=s["ink"], loc="left", fontsize=9)
    ax.text(-0.27, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10,
            va="bottom", ha="left", color=s["ink"])


def plot_sets(cells, zlb, style="print", save_path=None):
    """Estimated sets for beta*: six cells and the employment releases split by the zero lower bound."""
    s = _style(style)
    top, bottom = _rows(cells, zlb)
    with plt.rc_context({**s["rc"], "font.size": 9, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.5), sharex=True,
                                 gridspec_kw={"height_ratios": [6, 2], "hspace": 0.55})
        fig.patch.set_facecolor(s["bg"])
        _panel(axes[0], top, "Six cells: the endpoints of a set differ by a factor of 2 to 8", "a", 1.04, s)
        _panel(axes[1], bottom, "Employment releases, negative regime: a tight set only at the zero lower bound",
               "b", 1.12, s)
        axes[1].set_xlim(XMIN, XMAX)
        axes[1].set_xlabel(r"Ratio of equity to bond response along the excluded direction, $\beta^{*}$",
                           color=s["ink"], fontsize=9)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=s["bg"])
        plt.show()
        plt.close()
    return fig

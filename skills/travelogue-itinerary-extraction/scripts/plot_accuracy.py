"""Plot the four itinerary metrics for all six public baselines.

Input: evals/benchmark.csv (percentages). Outputs: figures/accuracy.{png,pdf,svg}.
Run with Matplotlib >= 3.8 and an installed Chinese serif font.
Only the six public aggregates are read. No credentials or network are needed.
"""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

METHODS = ("地名词典", "规则触发词", "HanLP", "BERT-BiLSTM", "普通LLM", "本文方法")
COLORS = ("#D6D6D6", "#FCD28C", "#9CCDC0", "#82ADD0", "#CCB5DB", "#EB6368")
FIELDS = ("节点F1", "有向边F1", "序列Dice", "整链完全匹配率")
LABELS = ("节点级 F1", "边级 F1", "序列 Dice", "完全匹配率")


def fonts(tmp):
    """Prefer the paper fonts. On Linux, expose the SC face of Noto's collection."""
    names = {item.name for item in fm.fontManager.ttflist}
    chinese = ("SimSun", "宋体", "STSong", "Noto Serif CJK SC", "Source Han Serif SC",
               "Songti SC", "Noto Serif CJK JP", "Noto Sans CJK SC", "Noto Sans CJK JP")
    ttc = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
    if ttc.exists() and not names.intersection(chinese[:5]):
        from fontTools.ttLib import TTFont
        for i in range(5):
            with TTFont(ttc, fontNumber=i) as font:
                if font["name"].getDebugName(1) == "Noto Serif CJK SC":
                    face = Path(tmp) / "sc.otf"
                    font.save(face)
                    fm.fontManager.addfont(str(face))
                    names.add("Noto Serif CJK SC")
                    break
    cn = next((c for c in chinese if c in names), None)
    if cn is None:
        raise RuntimeError("Install SimSun or Noto Serif CJK SC before rendering.")
    western = ("Times New Roman", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif")
    return next(c for c in western if c in names), cn


def plot(source, target):
    with open(source, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = {row["方法"]: row for row in rows}
    if set(records) != set(METHODS) or len(rows) != len(METHODS):
        raise ValueError("Expected exactly one aggregate for each of the six methods.")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as tmp, mpl.rc_context():
        latin, cn = fonts(tmp)
        mpl.rcParams.update({
            "font.family": [latin, cn], "font.size": 8.65, "pdf.fonttype": 3,
            "svg.fonttype": "none", "svg.hashsalt": "itinerary-figures-v45",
            "axes.linewidth": .57, "axes.axisbelow": True, "axes.unicode_minus": True,
            "xtick.labelsize": 8, "ytick.labelsize": 8,
            "xtick.major.size": 2.4, "ytick.major.size": 2.4,
            "xtick.major.width": .55, "ytick.major.width": .55,
            "legend.frameon": False, "legend.borderpad": .15,
            "legend.handletextpad": .44, "legend.labelspacing": .38,
        })
        fig = plt.figure(figsize=(160/25.4, 88/25.4), dpi=110, facecolor="white")
        ax = fig.add_axes([.105, .15, .878, .698])
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#c9c9c9", lw=.42, ls=(0, (2, 2)))
        ax.tick_params(pad=2)
        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            scores = [Decimal(records[method][k]) for k in FIELDS]
            if not all(x.is_finite() and 0 <= x <= 100 for x in scores):
                raise ValueError("Each metric must be a percentage in [0, 100].")
            positions = [j + (i - 2.5)*.137 for j in range(4)]
            ax.bar(positions, [float(x) for x in scores], width=.122, fc=color,
                   ec="#666666", lw=.45, label=method, zorder=2)
            for x, y in zip(positions, scores):
                label = str(y.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
                ax.text(x, float(y)+1.26, label, fontsize=7.35, va="bottom", ha="center")
        ax.set(ylim=(0, 105), xlim=(-.51, 3.51), xticks=range(4), xticklabels=LABELS,
               yticks=range(0, 101, 20), ylabel="指标值（%）")
        ax.tick_params(axis="x", length=0, pad=4)
        ax.yaxis.labelpad = 4.5
        ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(.5, 1.045),
                  fontsize=8, handlelength=1.35, columnspacing=1.04)
        for ext in ("png", "pdf", "svg"):
            path = Path(str(target) + "." + ext)
            fig.savefig(path, facecolor="white", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    plot(root / "evals" / "benchmark.csv", root / "figures" / "accuracy")

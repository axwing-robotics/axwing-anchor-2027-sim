#!/usr/bin/env python3
"""
Portable shared styling, Korean/English typography, and output utilities for
Team AXWING — 2027 SNU ANCHOR Pre-Official-AirSim Verification Suite.

All outputs are strictly relative to the repository root (zero hardcoded paths).
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

# Portable repository-relative directory layout
REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
CHARTS_DIR = REPO_ROOT / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# IEEE Transactions (T-RO / ICRA) Restrained Academic Palette
IEEE_NAVY = "#1B365D"
IEEE_NAVY_ALT = "#0F4C81"
IEEE_ORANGE = "#B84A14"
IEEE_RUST = "#9A3412"
IEEE_STEEL = "#5A7D9A"
IEEE_OCHRE = "#C47F17"
IEEE_GRAY = "#8C96A5"
IEEE_INK = "#111827"
IEEE_SUBINK = "#374151"
IEEE_MUTED = "#64748B"

IEEE_NAVY_TINT = "#EEF2F7"
IEEE_ORANGE_TINT = "#FDF2EC"
IEEE_OCHRE_TINT = "#FBF5E8"
IEEE_GRAY_TINT = "#F3F4F6"

NAVY = IEEE_NAVY
STEEL = IEEE_STEEL
TEAL = IEEE_NAVY
AMBER = IEEE_OCHRE
CRIMSON = IEEE_ORANGE
SLATE = IEEE_MUTED
DARK_TEXT = IEEE_INK
LIGHT_BG = "#F8FAFC"
GRID_COLOR = "#E2E8F0"
BORDER_COLOR = "#94A3B8"
TEAL_LIGHT = IEEE_NAVY_TINT
AMBER_LIGHT = IEEE_OCHRE_TINT
CRIMSON_LIGHT = IEEE_ORANGE_TINT
NAVY_LIGHT = IEEE_NAVY_TINT

SIM_DISCLAIMER_KO = (
    "사전 물리·센서 몬테카를로 해석 기준선 (Pre-Official-AirSim Synthetic Model — 공식 시뮬레이터·실기 성적 아님)"
)


def pick_korean_font() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    preferred = [
        "Apple SD Gothic Neo",
        "AppleGothic",
        "NanumGothic",
        "NanumBarunGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "Malgun Gothic",
    ]
    for name in preferred:
        if name in available:
            return name
    for f in fm.fontManager.ttflist:
        low = f.fname.lower()
        if any(k in low for k in ("applesdgothicneo", "applegothic", "nanumgothic", "notosanscjk")):
            return f.name
    return "DejaVu Sans"


KOREAN_FONT = pick_korean_font()


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": [KOREAN_FONT, "DejaVu Sans"],
        "font.sans-serif": [KOREAN_FONT, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "axes.edgecolor": IEEE_INK,
        "axes.linewidth": 0.95,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "axes.labelcolor": IEEE_INK,
        "axes.titlecolor": IEEE_INK,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.color": IEEE_SUBINK,
        "ytick.color": IEEE_SUBINK,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.96,
        "legend.fontsize": 8.8,
        "lines.linewidth": 2.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def clean_ax(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(IEEE_INK)
    ax.spines["bottom"].set_color(IEEE_INK)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.grid(True, axis=grid_axis, color=GRID_COLOR, linestyle="--", linewidth=0.65, alpha=0.85)


def add_header_and_footer(fig, title: str, subtitle: str, seed_note: str = "", top_y: float = 0.978) -> None:
    fig.text(0.025, top_y, title, fontsize=12.6, fontweight="bold", color=IEEE_INK, ha="left", va="top")
    fig.text(0.025, top_y - 0.036, subtitle, fontsize=9.2, color=IEEE_SUBINK, ha="left", va="top")
    fig.add_artist(Line2D([0.025, 0.975], [top_y - 0.068, top_y - 0.068], transform=fig.transFigure, color=IEEE_INK, linewidth=0.9))
    footer = f"{SIM_DISCLAIMER_KO}  |  {seed_note}" if seed_note else SIM_DISCLAIMER_KO
    fig.text(0.025, 0.008, footer, fontsize=7.8, color=IEEE_MUTED, ha="left", va="bottom")


def save_figure(fig, filename: str) -> Path:
    out_path = CHARTS_DIR / filename
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.20, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  [SAVED CHART] {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size / 1024.0:.1f} KB)")
    return out_path


def save_json(obj: dict, filename: str) -> Path:
    out_path = RESULTS_DIR / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"  [SAVED JSON]  {out_path.relative_to(REPO_ROOT)}")
    return out_path

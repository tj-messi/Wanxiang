#!/usr/bin/env python3
"""Flat-vector icon primitives & soft-shadow cards for Multi-Agent System style diagrams.

All icons are pure Matplotlib patches (crisp at 300 DPI, zero emoji/glyph fallback issues).
Coordinate system assumes an axes with xlim/ylim in [0, 100] and roughly 5.45:3.86 aspect,
so horizontal radius is scaled by (3.86 / 5.45) ≈ 0.708 to keep circles visually round!
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge

# Aspect correction: fig is 5.45 in wide x 3.86 in tall
ASPECT = 3.86 / 5.45  # ≈ 0.70826 (dx = dy * ASPECT appears visually square)


def _sq_e(ax, cx: float, cy: float, rx: float, ry: float | None = None, **kw):
    """Add a visually circular ellipse using figure aspect correction."""
    if ry is None:
        ry = rx
    return ax.add_patch(Ellipse((cx, cy), 2 * rx * ASPECT, 2 * ry, **kw))


def shadow_rbox(ax, x, y, w, h, fc="white", ec="#D9CEC0", lw=0.95, r=1.8, zorder=1,
                shadow_dx=0.38, shadow_dy=-0.48, shadow_fc="#E8DFD2", shadow_alpha=0.60):
    """Rounded box with subtle warm paper drop shadow."""
    ax.add_patch(FancyBboxPatch(
        (x + shadow_dx, y + shadow_dy), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=shadow_fc, edgecolor="none", alpha=shadow_alpha, zorder=zorder - 0.1,
    ))
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def pill_badge(ax, x, y, w, h, text, ec, fc="white", tc=None, fs=6.1, zorder=6,
               fontweight: str = "bold", fontfamily: str | None = None):
    ax.add_patch(FancyBboxPatch(
        (x + 0.25, y - 0.28), w, h,
        boxstyle=f"round,pad=0,rounding_size={h/2}",
        facecolor="#E5DDD1", edgecolor="none", alpha=0.55, zorder=zorder - 0.1,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={h/2}",
        facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=zorder,
    ))
    kw = {}
    if fontfamily is not None:
        kw["fontfamily"] = fontfamily
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=fontweight, color=tc or ec, zorder=zorder + 1, **kw)


def icon_robot(ax, cx: float, cy: float, s: float = 2.0, color="#4A6A94", fill="#E6EDF5", zorder=6):
    """Friendly flat Multi-Agent / LLM bot head."""
    # Antenna
    ax.plot([cx, cx], [cy + s * 0.58, cy + s * 0.96], color=color, lw=0.85, zorder=zorder)
    _sq_e(ax, cx, cy + s * 1.02, s * 0.18, fc="#D4884B", ec=color, lw=0.55, zorder=zorder + 1)
    # Ears
    ax.add_patch(Rectangle((cx - s * 0.90 * ASPECT, cy - s * 0.20), s * 0.20 * ASPECT, s * 0.42,
                           fc=color, ec="none", zorder=zorder))
    ax.add_patch(Rectangle((cx + s * 0.70 * ASPECT, cy - s * 0.20), s * 0.20 * ASPECT, s * 0.42,
                           fc=color, ec="none", zorder=zorder))
    # Head
    w, h = s * 1.48 * ASPECT, s * 1.18
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={s*0.24}",
                                fc=fill, ec=color, lw=0.95, zorder=zorder + 1))
    # Eyes + smile
    _sq_e(ax, cx - s * 0.30 * ASPECT, cy + s * 0.12, s * 0.15, fc=color, ec="none", zorder=zorder + 2)
    _sq_e(ax, cx + s * 0.30 * ASPECT, cy + s * 0.12, s * 0.15, fc=color, ec="none", zorder=zorder + 2)
    ax.plot([cx - s * 0.28 * ASPECT, cx + s * 0.28 * ASPECT], [cy - s * 0.24, cy - s * 0.24],
            color=color, lw=0.8, solid_capstyle="round", zorder=zorder + 2)


def icon_gear(ax, cx: float, cy: float, s: float = 1.6, color="#4A6A94", fill="#E6EDF5", zorder=6):
    """Deterministic code gear icon."""
    n = 8
    angles = np.linspace(0, 2 * np.pi, n * 2, endpoint=False)
    pts = []
    for i, a in enumerate(angles):
        r = s * (0.98 if i % 2 == 0 else 0.72)
        pts.append((cx + r * np.cos(a) * ASPECT, cy + r * np.sin(a)))
    ax.add_patch(Polygon(pts, closed=True, fc=fill, ec=color, lw=0.8, zorder=zorder))
    _sq_e(ax, cx, cy, s * 0.30, fc="white", ec=color, lw=0.75, zorder=zorder + 1)


def icon_magnifier(ax, cx: float, cy: float, s: float = 1.5, color="#B8733E", fill="#FCEBD8", zorder=6):
    """Hyperparameter search magnifying glass."""
    _sq_e(ax, cx - s * 0.16 * ASPECT, cy + s * 0.16, s * 0.56, fc=fill, ec=color, lw=0.95, zorder=zorder + 1)
    ax.plot([cx + s * 0.24 * ASPECT, cx + s * 0.78 * ASPECT],
            [cy - s * 0.24, cy - s * 0.78], color=color, lw=1.4, solid_capstyle="round", zorder=zorder)


def icon_lock(ax, cx: float, cy: float, s: float = 1.5, color="#B8533E", fill="#FAECE8", zorder=6):
    """Padlock icon representing frozen/masked data."""
    # Shackle arc
    th = np.linspace(0, np.pi, 24)
    sx = cx + np.cos(th) * s * 0.38 * ASPECT
    sy = cy + s * 0.18 + np.sin(th) * s * 0.55
    ax.plot(sx, sy, color=color, lw=1.05, solid_capstyle="round", zorder=zorder)
    # Body
    w, h = s * 1.15 * ASPECT, s * 0.85
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - s * 0.68), w, h,
                                boxstyle=f"round,pad=0,rounding_size={s*0.14}",
                                fc=fill, ec=color, lw=0.85, zorder=zorder + 1))
    _sq_e(ax, cx, cy - s * 0.26, s * 0.13, fc=color, ec="none", zorder=zorder + 2)


def icon_snowflake(ax, cx: float, cy: float, s: float = 1.5, color="#3A7CA5", zorder=6):
    """Snowflake icon matching reference PNG's frozen indicator."""
    for ang in (0, 60, 120):
        rad = np.deg2rad(ang)
        dx, dy = np.cos(rad) * s * 0.92 * ASPECT, np.sin(rad) * s * 0.92
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=0.95, zorder=zorder)
    _sq_e(ax, cx, cy, s * 0.22, fc="white", ec=color, lw=0.75, zorder=zorder + 1)


def icon_doc(ax, cx: float, cy: float, s: float = 1.5, color="#4E7D5E", fill="white", zorder=6):
    """Folded-corner document / report icon."""
    w, h = s * 1.18 * ASPECT, s * 1.48
    x0, y0 = cx - w / 2, cy - h / 2
    fold = s * 0.36
    poly = [
        (x0, y0), (x0 + w, y0),
        (x0 + w, y0 + h - fold),
        (x0 + w - fold * ASPECT, y0 + h),
        (x0, y0 + h),
    ]
    ax.add_patch(Polygon(poly, closed=True, fc=fill, ec=color, lw=0.8, zorder=zorder))
    for ly in (0.62, 0.40, 0.20):
        ax.plot([x0 + w * 0.18, x0 + w * (0.76 if ly < 0.6 else 0.56)],
                [y0 + h * ly, y0 + h * ly], color=color, lw=0.6, zorder=zorder + 1)


def icon_scale(ax, cx: float, cy: float, s: float = 1.8, color="#B8733E", zorder=6):
    """Balance scale icon for validation comparison / standardization."""
    # Stand
    ax.plot([cx, cx], [cy - s * 0.68, cy + s * 0.52], color=color, lw=1.05, zorder=zorder)
    ax.plot([cx - s * 0.46 * ASPECT, cx + s * 0.46 * ASPECT], [cy - s * 0.68, cy - s * 0.68],
            color=color, lw=1.15, solid_capstyle="round", zorder=zorder)
    # Tilted beam
    ax.plot([cx - s * 0.85 * ASPECT, cx + s * 0.85 * ASPECT], [cy + s * 0.36, cy + s * 0.58],
            color=color, lw=1.0, zorder=zorder)
    # Left pan
    lx, ly = cx - s * 0.80 * ASPECT, cy + s * 0.36
    ax.plot([lx, lx - s * 0.25 * ASPECT], [ly, ly - s * 0.55], color=color, lw=0.6, zorder=zorder)
    ax.plot([lx, lx + s * 0.25 * ASPECT], [ly, ly - s * 0.55], color=color, lw=0.6, zorder=zorder)
    ax.add_patch(Polygon([(lx - s * 0.32 * ASPECT, ly - s * 0.55),
                          (lx + s * 0.32 * ASPECT, ly - s * 0.55),
                          (lx + s * 0.22 * ASPECT, ly - s * 0.72),
                          (lx - s * 0.22 * ASPECT, ly - s * 0.72)],
                         closed=True, fc="#FCEBD8", ec=color, lw=0.6, zorder=zorder + 1))
    # Right pan
    rx, ry = cx + s * 0.80 * ASPECT, cy + s * 0.58
    ax.plot([rx, rx - s * 0.25 * ASPECT], [ry, ry - s * 0.55], color=color, lw=0.6, zorder=zorder)
    ax.plot([rx, rx + s * 0.25 * ASPECT], [ry, ry - s * 0.55], color=color, lw=0.6, zorder=zorder)
    ax.add_patch(Polygon([(rx - s * 0.32 * ASPECT, ry - s * 0.55),
                          (rx + s * 0.32 * ASPECT, ry - s * 0.55),
                          (rx + s * 0.22 * ASPECT, ry - s * 0.72),
                          (rx - s * 0.22 * ASPECT, ry - s * 0.72)],
                         closed=True, fc="#E1ECE4", ec="#4E7D5E", lw=0.6, zorder=zorder + 1))


def icon_check(ax, cx: float, cy: float, s: float = 1.15, color="#4E7D5E", fill="#E1ECE4", zorder=6):
    _sq_e(ax, cx, cy, s, fc=fill, ec=color, lw=0.85, zorder=zorder)
    ax.plot([cx - s * 0.42 * ASPECT, cx - s * 0.08 * ASPECT, cx + s * 0.46 * ASPECT],
            [cy - s * 0.02, cy - s * 0.36, cy + s * 0.34],
            color=color, lw=1.05, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 1)


def icon_trophy(ax, cx: float, cy: float, s: float = 1.25, color="#B8733E", fill="#F6D58E", zorder=6):
    # Cup
    cup = [
        (cx - s * 0.58 * ASPECT, cy + s * 0.58),
        (cx + s * 0.58 * ASPECT, cy + s * 0.58),
        (cx + s * 0.40 * ASPECT, cy - s * 0.14),
        (cx - s * 0.40 * ASPECT, cy - s * 0.14),
    ]
    ax.add_patch(Polygon(cup, closed=True, fc=fill, ec=color, lw=0.75, zorder=zorder))
    ax.plot([cx, cx], [cy - s * 0.14, cy - s * 0.54], color=color, lw=0.95, zorder=zorder)
    ax.plot([cx - s * 0.44 * ASPECT, cx + s * 0.44 * ASPECT], [cy - s * 0.56, cy - s * 0.56],
            color=color, lw=1.1, solid_capstyle="round", zorder=zorder)


def icon_cloud(ax, cx: float, cy: float, s: float = 1.5, color="#6B7785", fill="#E8ECF1", zorder=6):
    """Overcast cloud pictogram."""
    _sq_e(ax, cx - s * 0.45 * ASPECT, cy - s * 0.12, s * 0.46, fc=fill, ec=color, lw=0.75, zorder=zorder)
    _sq_e(ax, cx + s * 0.42 * ASPECT, cy - s * 0.12, s * 0.42, fc=fill, ec=color, lw=0.75, zorder=zorder)
    _sq_e(ax, cx, cy + s * 0.22, s * 0.55, fc=fill, ec=color, lw=0.75, zorder=zorder + 1)
    # Clean bottom bar to merge puffs
    ax.add_patch(Rectangle((cx - s * 0.50 * ASPECT, cy - s * 0.54), s * 0.96 * ASPECT, s * 0.46,
                           fc=fill, ec="none", zorder=zorder + 1.5))
    ax.plot([cx - s * 0.52 * ASPECT, cx + s * 0.48 * ASPECT], [cy - s * 0.54, cy - s * 0.54],
            color=color, lw=0.75, zorder=zorder + 2)


def icon_sun(ax, cx: float, cy: float, s: float = 1.45, color="#C88A2E", fill="#FBE6B5", zorder=6):
    """Sunny pictogram with crisp rays."""
    for ang in range(0, 360, 45):
        rad = np.deg2rad(ang)
        r1, r2 = s * 0.62, s * 0.98
        ax.plot([cx + r1 * np.cos(rad) * ASPECT, cx + r2 * np.cos(rad) * ASPECT],
                [cy + r1 * np.sin(rad), cy + r2 * np.sin(rad)],
                color=color, lw=0.85, solid_capstyle="round", zorder=zorder)
    _sq_e(ax, cx, cy, s * 0.48, fc=fill, ec=color, lw=0.8, zorder=zorder + 1)


def icon_partly_cloudy(ax, cx: float, cy: float, s: float = 1.5, zorder=6):
    """Sun peeking behind a cloud."""
    icon_sun(ax, cx + s * 0.34 * ASPECT, cy + s * 0.30, s * 0.68, zorder=zorder)
    icon_cloud(ax, cx - s * 0.14 * ASPECT, cy - s * 0.10, s * 0.88, color="#4A6A94", fill="#E6EDF5", zorder=zorder + 2)


def icon_moon(ax, cx: float, cy: float, s: float = 1.25, color="#4A6A94", fill="#DCE6F2", zorder=6):
    _sq_e(ax, cx, cy, s * 0.72, fc=fill, ec=color, lw=0.75, zorder=zorder)
    _sq_e(ax, cx + s * 0.32 * ASPECT, cy + s * 0.18, s * 0.56, fc="#E1ECE4", ec="none", zorder=zorder + 1)


def icon_solar(ax, cx: float, cy: float, s: float = 1.6, color="#4E7D5E", fill="#DCECE1", zorder=6):
    """Miniature tilted solar panel + tiny sun dot."""
    panel = [
        (cx - s * 0.80 * ASPECT, cy - s * 0.56),
        (cx + s * 0.52 * ASPECT, cy - s * 0.56),
        (cx + s * 0.84 * ASPECT, cy + s * 0.24),
        (cx - s * 0.48 * ASPECT, cy + s * 0.24),
    ]
    ax.add_patch(Polygon(panel, closed=True, fc=fill, ec=color, lw=0.85, zorder=zorder))
    ax.plot([cx - s * 0.14 * ASPECT, cx + s * 0.18 * ASPECT], [cy - s * 0.56, cy + s * 0.24],
            color=color, lw=0.55, zorder=zorder + 1)
    ax.plot([cx - s * 0.64 * ASPECT, cx + s * 0.68 * ASPECT], [cy - s * 0.16, cy - s * 0.16],
            color=color, lw=0.55, zorder=zorder + 1)
    _sq_e(ax, cx + s * 0.78 * ASPECT, cy + s * 0.76, s * 0.28, fc="#FBE6B5", ec="#C88A2E", lw=0.65, zorder=zorder + 1)


def icon_slider(ax, cx: float, cy: float, s: float = 1.6, color="#4E7D5E", fill="#E1ECE4", zorder=6):
    """Single-parameter knob/slider icon."""
    ax.plot([cx - s * 0.90 * ASPECT, cx + s * 0.90 * ASPECT], [cy, cy], color="#9EB3A4", lw=1.6,
            solid_capstyle="round", zorder=zorder)
    _sq_e(ax, cx + s * 0.30 * ASPECT, cy, s * 0.40, fc=fill, ec=color, lw=0.95, zorder=zorder + 1)

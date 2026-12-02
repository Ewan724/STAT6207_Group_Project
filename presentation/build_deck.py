#!/usr/bin/env python3
"""Build the 10-minute AI CV Matching presentation and its figures.

Run from the project root:
    python presentation/build_deck.py

Outputs:
    presentation/AI_CV_Matching_Presentation.pptx
    presentation/assets/*.png
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation"
ASSETS = OUT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Palette and type
# ---------------------------------------------------------------------------
NAVY = "0B1F33"
INK = "16324F"
TEAL = "177E89"
TEAL_DARK = "0E5F68"
TEAL_LIGHT = "E6F2F3"
CORAL = "D1495B"
CORAL_LIGHT = "FBE9EC"
AMBER = "F2B134"
GRAY = "5B6B7B"
MUTED = "8A99A8"
LINE = "DCE5EC"
PALE = "EEF3F7"
WHITE = "FFFFFF"

TITLE_FONT = "Segoe UI"
BODY_FONT = "Segoe UI"

W, H = 13.333, 7.5


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------
def make_figures() -> dict[str, Path]:
    plt.rcParams.update({
        "font.family": "Segoe UI",
        "font.size": 11,
        "axes.edgecolor": "#B8C6D2",
        "axes.labelcolor": "#" + INK,
        "xtick.color": "#" + INK,
        "ytick.color": "#" + INK,
        "text.color": "#" + INK,
        "figure.facecolor": "#" + WHITE,
        "axes.facecolor": "#" + WHITE,
        "savefig.facecolor": "#" + WHITE,
    })

    metrics = pd.read_csv(ROOT / "data" / "processed" / "metrics_summary.csv")
    per_query = pd.read_csv(ROOT / "data" / "processed" / "metrics_per_query.csv")

    # ---- Model comparison -------------------------------------------------
    order = ["M0_random", "M1_tfidf", "M2_svd32", "M3_ae32",
             "M4_ae_meta", "M5_hybrid", "M6_role_heuristic"]
    labels = ["M0\nRandom", "M1\nTF-IDF", "M2\nSVD-32", "M3\nAE-32\n(primary)",
              "M4\nAE + meta", "M5\nAE + must", "M6\nRole heur."]
    colors = ["#D7E0E7", "#" + TEAL, "#" + TEAL, "#" + CORAL, "#AFC0CC", "#AFC0CC", "#AFC0CC"]
    metrics = metrics.set_index("model").loc[order].reset_index()
    vals = metrics["recall_at_10"].to_numpy()
    lo = metrics["bootstrap_ci_low"].to_numpy()
    hi = metrics["bootstrap_ci_high"].to_numpy()
    hits = metrics["hits"].astype(int).to_numpy()

    fig, ax = plt.subplots(figsize=(8.6, 4.35), dpi=240)
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.62, color=colors, zorder=3)
    ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt="none",
                ecolor="#334E68", elinewidth=1.25, capsize=5, capthick=1.25, zorder=4)
    for i, (v, h) in enumerate(zip(vals, hits)):
        if i == 0:
            continue
        ax.text(i, v + 0.038, f"{h}/30", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color="#"+INK, zorder=5)
    rand_line = ax.axhline(10 / 130, color="#"+MUTED, lw=1.1, ls=(0, (4, 3)), zorder=2)
    ax.legend([rand_line], ["random ≈ 7.7%"], loc="upper left", frameon=False,
              fontsize=9, handlelength=2.4, borderaxespad=0.15,
              labelcolor="#"+GRAY, prop={"style": "italic", "size": 9})
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall@10", fontsize=11.5, labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.6, linespacing=1.15)
    ax.tick_params(axis="y", labelsize=10)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.grid(axis="y", color="#E6ECF1", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B8C6D2")
    fig.tight_layout(pad=0.35)
    fig.savefig(ASSETS / "fig_model_comparison.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ---- Rank distribution ------------------------------------------------
    models = ["M1_tfidf", "M2_svd32", "M3_ae32"]
    names = ["M1\nTF-IDF", "M2\nSVD-32", "M3\nAE-32\n(primary)"]
    ranks = [per_query.loc[per_query.model == m, "rank"].to_numpy() for m in models]
    box_colors = ["#8FC3C9", "#F0C96B", "#" + CORAL]
    point_colors = ["#" + TEAL, "#B8860B", "#" + CORAL]

    fig, ax = plt.subplots(figsize=(7.9, 4.25), dpi=240)
    ax.axhspan(0, 10, color="#EDF7F5", zorder=0)
    ax.axhline(10, color="#"+TEAL, lw=1.2, ls=(0, (4, 3)), zorder=2)
    bp = ax.boxplot(ranks, widths=0.46, patch_artist=True, showfliers=False,
                    whis=1.5, zorder=3,
                    medianprops=dict(color="#"+INK, linewidth=2.0),
                    whiskerprops=dict(color="#7D8FA0", linewidth=1.1),
                    capprops=dict(color="#7D8FA0", linewidth=1.1),
                    boxprops=dict(linewidth=0))
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.92)

    rng = np.random.default_rng(42)
    for i, (r, c) in enumerate(zip(ranks, point_colors), start=1):
        jitter = rng.uniform(-0.14, 0.14, len(r))
        ax.scatter(i + jitter, np.clip(r, 0, 65), s=15, color=c,
                   alpha=0.45, edgecolors="none", zorder=4)
        med = float(np.median(r))
        ax.text(i, med + 1.9, f"{med:g}", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color="#"+INK, zorder=5)

    ax.set_ylim(0, 68)
    ax.set_xlim(0.45, 3.55)
    ax.set_ylabel("Rank of hired CV\n(lower is better)", fontsize=11.5, labelpad=8)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(names, fontsize=10, linespacing=1.15)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", color="#E6ECF1", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B8C6D2")
    fig.tight_layout(pad=0.35)
    fig.savefig(ASSETS / "fig_rank_distribution.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    # ---- Error taxonomy ---------------------------------------------------
    err_labels = ["Hard-negative\nlookalike", "Low must-have\ncoverage",
                  "Label noise /\nrecruiter context", "No must-have\nsignal"]
    err_vals = [7, 5, 4, 1]
    err_colors = ["#" + CORAL, "#E07A5F", "#F2B134", "#8EA4B5"]

    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=240)
    ypos = np.arange(len(err_vals))
    ax.barh(ypos, err_vals, height=0.56, color=err_colors, zorder=3)
    for y, v in zip(ypos, err_vals):
        ax.text(v + 0.14, y, str(v), va="center", ha="left",
                fontsize=13, fontweight="bold", color="#"+INK, zorder=4)
    ax.set_yticks(ypos)
    ax.set_yticklabels(err_labels, fontsize=10.5, linespacing=1.1)
    ax.invert_yaxis()
    ax.set_xlim(0, 8.2)
    ax.set_xlabel("Misses (out of 17)", fontsize=11, labelpad=8)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.grid(axis="x", color="#E6ECF1", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B8C6D2")
    fig.tight_layout(pad=0.35)
    fig.savefig(ASSETS / "fig_error_taxonomy.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    return {
        "model": ASSETS / "fig_model_comparison.png",
        "rank": ASSETS / "fig_rank_distribution.png",
        "error": ASSETS / "fig_error_taxonomy.png",
    }


# ---------------------------------------------------------------------------
# pptx helpers
# ---------------------------------------------------------------------------
def add_rect(slide, x, y, w, h, fill=WHITE, line=None, radius=False,
             shape=MSO_SHAPE.RECTANGLE):
    if radius:
        shape = MSO_SHAPE.ROUNDED_RECTANGLE
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.8)
    if radius:
        try:
            s.adjustments[0] = 0.08
        except Exception:
            pass
    try:
        s.shadow.inherit = False
    except Exception:
        pass
    return s


def add_text(slide, x, y, w, h, text, size=14, color=INK, bold=False,
             font=BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.0, italic=False, space_after=0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    p.space_after = Pt(space_after)
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = rgb(color)
    return tb


def add_bullets(slide, x, y, w, h, items, size=13, color=INK,
                bullet_color=TEAL, space_after=7, line_spacing=1.06,
                bullet="•", font=BODY_FONT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.22))))
        pPr.set("indent", str(int(-Inches(0.22))))
        b = p.add_run()
        b.text = bullet + "  "
        b.font.name = font
        b.font.size = Pt(size)
        b.font.bold = True
        b.font.color.rgb = rgb(bullet_color)
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = font
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = rgb(color)
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = font
            r2.font.size = Pt(size)
            r2.font.bold = False
            r2.font.color.rgb = rgb(color)
        else:
            r = p.add_run()
            r.text = item
            r.font.name = font
            r.font.size = Pt(size)
            r.font.bold = False
            r.font.color.rgb = rgb(color)
    return tb


def add_picture_fit(slide, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    nw, nh = iw * scale, ih * scale
    left = x + (w - nw) / 2
    top = y + (h - nh) / 2
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                    Inches(nw), Inches(nh))


def add_badge(slide, x, y, d, text, fill=TEAL, color=WHITE, size=11):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    tf = s.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = BODY_FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = rgb(color)
    return s


def add_card(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True):
    return add_rect(slide, x, y, w, h, fill=fill, line=line, radius=radius)


def footer(slide, page: str, total: str = "12"):
    add_rect(slide, 0.7, 7.08, 11.93, 0.012, fill=LINE)
    add_text(slide, 0.7, 7.16, 6.0, 0.22, "STAT6207 · AI CV Matching",
             size=8.5, color=MUTED)
    add_text(slide, 9.6, 7.16, 3.03, 0.22, f"{page} / {total}",
             size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)


def content_slide(prs, kicker, title, subtitle=None, page="", total="12",
                  title_size=28):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, W, 0.055, fill=TEAL)
    add_text(slide, 0.7, 0.40, 11.9, 0.24, kicker.upper(),
             size=9.5, color=TEAL, bold=True)
    add_text(slide, 0.7, 0.67, 11.95, 0.62, title, size=title_size,
             color=NAVY, bold=True, line_spacing=0.98)
    if subtitle:
        add_text(slide, 0.7, 1.38, 11.9, 0.38, subtitle,
                 size=12.8, color=GRAY, line_spacing=1.05)
    footer(slide, page, total)
    return slide


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, x, y, w, h, rows, col_widths, header_fill=NAVY,
              font_size=10.5, header_size=10, row_height=0.40,
              highlight_rows=None, highlight_fill=CORAL_LIGHT,
              align_center_from=1):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    table = shape.table
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    for r_idx in range(len(rows)):
        table.rows[r_idx].height = Inches(row_height)
        for c_idx in range(len(rows[r_idx])):
            cell = table.cell(r_idx, c_idx)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
            elif highlight_rows and r_idx in highlight_rows:
                cell.fill.fore_color.rgb = rgb(highlight_fill)
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = rgb("F7F9FB")
            else:
                cell.fill.fore_color.rgb = rgb(WHITE)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx < align_center_from else PP_ALIGN.CENTER
            p.space_after = Pt(0)
            r = p.add_run()
            r.text = str(rows[r_idx][c_idx])
            r.font.name = BODY_FONT
            r.font.size = Pt(header_size if r_idx == 0 else font_size)
            r.font.bold = r_idx == 0
            r.font.color.rgb = rgb(WHITE if r_idx == 0 else INK)
    return table


# ---------------------------------------------------------------------------
# Deck
# ---------------------------------------------------------------------------
def build(figs):
    per_query = pd.read_csv(ROOT / "data" / "processed" / "metrics_per_query.csv")
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "AI CV Matching — Baseline Results"
    prs.core_properties.subject = "STAT6207 group project presentation"
    prs.core_properties.author = "STAT6207 Group Project"
    blank = prs.slide_layouts[6]

    # =====================================================================
    # 1. Title
    # =====================================================================
    s = prs.slides.add_slide(blank)
    add_rect(s, 0, 0, W, H, fill=NAVY)
    add_rect(s, 0, 0, 0.09, H, fill=TEAL)
    add_rect(s, 0.7, 1.30, 0.55, 0.045, fill=CORAL)
    add_text(s, 0.7, 0.82, 8.6, 0.3, "STAT6207 · GROUP PROJECT · DECEMBER 2026",
             size=10, color="8FD0D6", bold=True)
    add_text(s, 0.7, 1.55, 8.2, 1.4, "AI CV Matching",
             size=54, color=WHITE, bold=True, line_spacing=0.9)
    add_text(s, 0.7, 2.95, 8.0, 1.1,
             "A leakage-audited baseline for ranking 130 candidates\nagainst a job description",
             size=21, color="D7E3EC", line_spacing=1.1)
    add_rect(s, 0.7, 4.22, 7.5, 0.012, fill="33526A")
    title_stats = [("30", "labelled JD–CV pairs"), ("130", "candidates ranked"), ("16/16", "integrity checks")]
    for i, (val, lab) in enumerate(title_stats):
        xx = 0.7 + i * 2.55
        add_text(s, xx, 4.42, 2.2, 0.38, val, size=20, color=WHITE, bold=True)
        add_text(s, xx, 4.82, 2.2, 0.25, lab, size=8.6, color="AFC4D4")
    add_text(s, 0.7, 5.55, 7.4, 0.35,
             "Prepared for Second Talent's AI shortlisting brief",
             size=12.5, color="AFC4D4")
    add_text(s, 0.7, 6.55, 8.0, 0.3,
             "10-minute presentation · fully local pipeline · reproducible seed 42",
             size=9.5, color="7F97AB")

    # right card
    add_card(s, 9.15, 1.30, 3.45, 5.25, fill="102A43", line="27445C")
    add_text(s, 9.45, 1.58, 2.85, 0.25, "WHAT IT DOES", size=9, color="8FD0D6", bold=True)
    steps = [
        ("01", "Reads a job description", "Extracts must-haves, tools, domain, seniority."),
        ("02", "Ranks 130 anonymised CVs", "Cosine similarity in a 32-d embedding."),
        ("03", "Returns a top-10 shortlist", "Each with must-have coverage and gaps."),
    ]
    yy = 2.05
    for num, head, body in steps:
        add_text(s, 9.45, yy, 0.38, 0.26, num, size=10, color=CORAL, bold=True)
        add_text(s, 9.88, yy - 0.01, 2.42, 0.28, head, size=11.2, color=WHITE, bold=True)
        add_text(s, 9.88, yy + 0.30, 2.42, 0.55, body, size=9.2, color="AFC4D4", line_spacing=1.05)
        yy += 1.05
    add_rect(s, 9.45, 5.55, 2.85, 0.012, fill="33526A")
    add_text(s, 9.45, 5.72, 2.85, 0.55,
             "No external APIs.\nNo unmasked personal data.",
             size=9.2, color="8FD0D6", line_spacing=1.15)

    add_notes(s, "OPENING (0:00–0:40). Good morning. Our project asks a simple question: given a job "
                 "description, can we rank 130 anonymised CVs and put the right person in the top ten — "
                 "with a reason a recruiter can check? We built a fully local, leakage-audited baseline for "
                 "Second Talent's AI shortlisting brief. Everything runs on a laptop, with no external APIs. "
                 "And we will be honest: the model we pre-registered did not win. The interesting part is why.")

    # =====================================================================
    # 2. Brief
    # =====================================================================
    s = content_slide(prs, "01 · The brief", "The brief: faster shortlists, not automatic hiring",
                      "Second Talent's recruiters match CVs by hand. The ask is decision support, not an auto-hire button.",
                      page="02")
    add_card(s, 0.7, 1.95, 7.35, 2.05, fill=NAVY, line=NAVY)
    add_rect(s, 1.0, 2.22, 0.055, 1.05, fill=CORAL)
    add_text(s, 1.30, 2.20, 6.4, 1.2,
             "Given a job description, get back a ranked shortlist of CVs, each with a short reason, "
             "that an experienced Second Talent recruiter would agree with.",
             size=17.5, color=WHITE, line_spacing=1.12)
    add_text(s, 1.30, 3.52, 6.3, 0.28, "— Project brief", size=10, color="8FD0D6", italic=True)

    stat_cards = [
        ("70–80%", "of roles are tech", TEAL_LIGHT, TEAL_DARK),
        ("50", "target labelled pairs", PALE, INK),
        ("30", "pairs delivered", CORAL_LIGHT, CORAL),
        ("100–200", "target tech JDs", PALE, INK),
    ]
    sx = [8.35, 10.72, 8.35, 10.72]
    sy = [1.95, 1.95, 3.10, 3.10]
    for (val, lab, bg, fg), xx, yy in zip(stat_cards, sx, sy):
        add_card(s, xx, yy, 2.18, 0.98, fill=bg, line=bg)
        add_text(s, xx + 0.16, yy + 0.10, 1.9, 0.45, val, size=20, color=fg, bold=True)
        add_text(s, xx + 0.16, yy + 0.58, 1.9, 0.28, lab, size=9.5, color=GRAY)

    deliverables = [
        ("01", "Prepare the data", "Anonymised tech JDs and CVs, plus recruiter-approved good-match pairs.",
         "Output: manifest + ground truth"),
        ("02", "Write the matching guide", "What to extract from a JD and a CV, and how much each factor matters.",
         "Output: MATCHING_GUIDE.md"),
        ("03", "Build and test a baseline", "A simple matcher plus a test showing how often it picks the right person.",
         "Output: pipeline + metrics"),
    ]
    for i, (num, head, body, out) in enumerate(deliverables):
        x = 0.7 + i * 4.05
        add_card(s, x, 4.35, 3.8, 1.85)
        add_badge(s, x + 0.22, 4.58, 0.38, num, fill=TEAL, size=9.5)
        add_text(s, x + 0.72, 4.58, 2.9, 0.3, head, size=13.5, color=NAVY, bold=True)
        add_text(s, x + 0.22, 5.06, 3.35, 0.72, body, size=10.5, color=GRAY, line_spacing=1.08)
        add_text(s, x + 0.22, 5.88, 3.35, 0.22, out, size=8.4, color=TEAL_DARK, bold=True)

    add_text(s, 0.7, 6.52, 11.9, 0.3,
             "Out of scope: live HRIS feature · unmasked personal data · unauthorised scraping · sales roles",
             size=9.5, color=MUTED)
    add_notes(s, "BRIEF (0:40–1:35). The brief is clear. Second Talent places tech talent, and 70 to 80 percent "
                 "of their roles are technical. Recruiters match CVs by hand today. They want a ranked shortlist "
                 "that an experienced recruiter would agree with, not an auto-hire button. Our deliverables were "
                 "three: prepare the data, write the matching guide, and build a baseline with a test showing how "
                 "often it picks the right person. The target was 100 to 200 JDs and about 50 labelled pairs. We "
                 "had 30 labelled pairs, so we treated this as a small-n baseline, not a production claim. Out of "
                 "scope: live HRIS integration, unmasked PII, unauthorised scraping, and sales roles.")

    # =====================================================================
    # 3. Data protocol
    # =====================================================================
    s = content_slide(prs, "02 · Evaluation design", "Evaluation first: 30 pairs, 130 candidates, zero leakage",
                      "The test set is fixed before modelling. Hired CVs are candidates, never training data.",
                      page="03")

    steps = [
        ("TRAIN", "Training corpus", "100 pool CVs + 45 unlabelled JDs", "5 near-duplicate JDs removed · 145 documents", TEAL),
        ("FIT", "Fit the components", "IDF · 309 keyword clusters · AE-32", "Fit on the 145 training documents only", TEAL_DARK),
        ("RANK", "Rank every query", "30 held-out JDs × 130 candidates", "Top 10 returned for each JD", CORAL),
        ("EVALUATE", "Score the shortlist", "Recall@10 · Hit@1/5 · MRR · nDCG", "One relevant CV per JD · bootstrap 95% CIs", AMBER),
    ]
    y = 1.95
    for tag, head, body, note, accent in steps:
        add_card(s, 0.7, y, 7.35, 1.02)
        add_rect(s, 0.7, y, 0.08, 1.02, fill=accent)
        add_text(s, 0.95, y + 0.12, 0.9, 0.22, tag, size=8.2, color=accent, bold=True)
        add_text(s, 1.78, y + 0.10, 2.15, 0.28, head, size=12.2, color=NAVY, bold=True)
        add_text(s, 4.02, y + 0.10, 3.8, 0.28, body, size=11.2, color=INK, bold=True)
        add_text(s, 1.78, y + 0.53, 5.95, 0.28, note, size=9.2, color=GRAY)
        y += 1.18

    add_card(s, 8.35, 1.95, 4.28, 4.5, fill="F8FAFC", line=LINE)
    add_text(s, 8.6, 2.15, 3.8, 0.3, "WHY THIS IS HARD", size=9.2, color=TEAL, bold=True)
    add_bullets(s, 8.6, 2.55, 3.75, 3.65, [
        ("Small n. ", "30 labelled queries; intervals are wide."),
        ("One relevant CV. ", "Recall@10 is the honest headline."),
        ("Hired ≠ best on paper. ", "Recruiter context, budget and availability matter."),
        ("Coverage gap. ", "P08 has zero mapped clusters; we flag it, not hide it."),
    ], size=10.5, space_after=9, line_spacing=1.07)

    add_text(s, 0.7, 6.55, 11.9, 0.3,
             "16/16 integrity checks pass · 0 ground-truth documents in training · candidate pool fixed at 130",
             size=9.5, color=GRAY)
    add_notes(s, "DATA PROTOCOL (1:35–2:35). Before modelling, we fixed the evaluation. We had 100 pool CVs and "
                 "50 unlabelled JDs. Five JDs were near-duplicates of our test JDs, so we removed them. That leaves "
                 "145 training documents. The 30 labelled PDFs each contain a JD and the hired CV, split at a literal "
                 "marker. The hired CVs are separate candidates — they are never added to the training pool. So the "
                 "system ranks 130 candidates for each query: 100 pool CVs plus 30 hired CVs. The target is one "
                 "relevant CV per JD, which makes Recall@10 the headline metric. With n=30, confidence intervals are "
                 "wide, and we make no significance claims. One JD, P08, has no exact cluster match after training-only "
                 "canonicalisation — we flag that rather than hide it.")

    # =====================================================================
    # 4. Pipeline
    # =====================================================================
    s = content_slide(prs, "03 · Method", "Six auditable steps from PDF to ranked shortlist",
                      "Every stage is deterministic, logged, and fitted on training documents only.",
                      page="04")
    pipeline = [
        ("01", "Parse & mask", "Split GT PDFs at the marker; strip headers; mask PII; record SHA-256.",
         "→ manifest + SHA-256"),
        ("02", "Extract", "Local qwen3.5:4b; schema-constrained JSON; every keyword grounded in source.",
         "→ extraction cache"),
        ("03", "Canonicalise", "Aliases + character TF-IDF clustering; 3,123 terms → 309 clusters.",
         "→ 309 canonical clusters"),
        ("04", "Represent", "Weighted counts: must-have 3.0, skills/tools 2.0, context 0.5; train-only IDF.",
         "→ weighted matrix"),
        ("05", "Embed", "309 → 256 → 64 → 32 autoencoder; reconstruction objective.",
         "→ 32-d embeddings"),
        ("06", "Rank & explain", "Cosine top 10; must-have coverage, gaps, role family; hash tie-break.",
         "→ top-10 shortlist"),
    ]
    for i, (num, head, body, out) in enumerate(pipeline):
        col = i % 3
        row = i // 3
        x = 0.7 + col * 4.05
        y = 1.98 + row * 2.12
        add_card(s, x, y, 3.8, 1.88)
        add_badge(s, x + 0.22, y + 0.20, 0.40, num, fill=TEAL if row == 0 else TEAL_DARK, size=9.5)
        add_text(s, x + 0.74, y + 0.22, 2.9, 0.3, head, size=13.5, color=NAVY, bold=True)
        add_text(s, x + 0.22, y + 0.72, 3.35, 0.72, body, size=10.5, color=GRAY, line_spacing=1.1)
        add_text(s, x + 0.22, y + 1.53, 3.35, 0.22, out, size=8.4, color=TEAL_DARK, bold=True)
    add_rect(s, 0.7, 6.18, 11.93, 0.46, fill=TEAL_LIGHT)
    add_text(s, 0.92, 6.27, 11.5, 0.28,
             "No external APIs  ·  seed 42  ·  every stage cached and logged  ·  train-only fit for IDF, clusters and AE",
             size=10, color=TEAL_DARK, bold=True)
    add_notes(s, "PIPELINE (2:35–3:30). The pipeline has six steps, and every step is auditable. Parse and mask: split "
                 "the PDFs, strip headers, mask PII, record a SHA-256 for each file. Extract: a local qwen3.5 model "
                 "returns schema-constrained JSON; every keyword must appear in the source text. Canonicalise: aliases "
                 "and clustering turn 3,123 raw terms into 309 canonical clusters. Represent: each document becomes a "
                 "weighted keyword vector — must-haves weigh 3.0, tools and skills 2.0, context 0.5. Embed: a 32-dimensional "
                 "autoencoder compresses that vector. Rank: cosine similarity, top ten, with must-have coverage and missing "
                 "skills as the reason. The guardrail is that IDF, clusters, and the autoencoder are fit on training "
                 "documents only.")

    # =====================================================================
    # 5. Extraction and canonicalisation
    # =====================================================================
    s = content_slide(prs, "04 · Evidence quality", "Extraction is grounded; canonicalisation is deliberate",
                      "The goal is not perfect NLP. It is evidence a recruiter can audit and a pipeline can reproduce.",
                      page="05")
    quality = [
        ("210", "documents extracted", TEAL),
        ("6,413", "terms extracted", TEAL),
        ("94.5%", "grounded in source", CORAL),
        ("100%", "valid JSON", TEAL_DARK),
    ]
    for i, (val, lab, col) in enumerate(quality):
        x = 0.7 + (i % 2) * 2.55
        y = 1.98 + (i // 2) * 1.35
        add_card(s, x, y, 2.32, 1.12)
        add_text(s, x + 0.18, y + 0.14, 1.95, 0.45, val, size=24, color=col, bold=True)
        add_text(s, x + 0.18, y + 0.67, 1.95, 0.3, lab, size=9.8, color=GRAY)

    add_card(s, 6.0, 1.98, 6.63, 2.42, fill="F8FAFC", line=LINE)
    add_text(s, 6.25, 2.16, 3.0, 0.3, "CANONICALISATION", size=9.2, color=TEAL, bold=True)
    add_text(s, 6.25, 2.48, 5.9, 0.55, "3,123 raw keywords  →  309 canonical clusters",
             size=17, color=NAVY, bold=True)
    cstats = [("20.7%", "singletons"), ("0.769", "mean coherence"), ("0.378", "silhouette")]
    for i, (val, lab) in enumerate(cstats):
        xx = 6.25 + i * 2.05
        add_text(s, xx, 3.20, 1.85, 0.35, val, size=18, color=TEAL_DARK, bold=True)
        add_text(s, xx, 3.58, 1.85, 0.28, lab, size=9.3, color=GRAY)
    add_text(s, 6.25, 3.98, 6.0, 0.28, "Character TF-IDF → SVD → agglomerative clustering",
             size=9.2, color=MUTED, italic=True)

    add_card(s, 0.7, 4.68, 11.93, 1.62)
    add_text(s, 0.95, 4.86, 4.0, 0.28, "RULES THAT PREVENT SILENT ERRORS", size=9.2, color=TEAL, bold=True)
    add_bullets(s, 0.95, 5.18, 3.55, 1.0, [
        ("Grounding. ", "A keyword must appear in the source text, or be a standard alias."),
    ], size=9.8, space_after=4, line_spacing=1.05)
    add_bullets(s, 4.55, 5.18, 3.65, 1.0, [
        ("Aliases. ", "js → JavaScript; gcp → Google Cloud Platform; postgres → PostgreSQL."),
    ], size=9.8, space_after=4, line_spacing=1.05)
    add_bullets(s, 8.2, 5.18, 4.2, 1.0, [
        ("Splits. ", "Java ≠ JavaScript; SQL ≠ NoSQL; React ≠ React Native; AWS ≠ GCP."),
    ], size=9.8, space_after=4, line_spacing=1.05)
    add_text(s, 0.95, 5.92, 11.4, 0.22,
             "Human spot-check: a 20-document random sample is written to results/tables/extraction_manual_audit_sample.csv.",
             size=8.4, color=MUTED, italic=True)

    add_text(s, 0.7, 6.55, 11.9, 0.3,
             "JD grounding is lower than CV grounding (87.4% vs 95.8%) — job descriptions are messier prose.",
             size=9.5, color=GRAY)
    add_notes(s, "EXTRACTION QUALITY (3:30–4:15). Two quality checks matter. First, extraction is grounded: across 210 "
                 "documents and 6,413 terms, 94.5 percent of extracted keywords appear in the source text, and every JSON "
                 "response was valid. JD grounding is lower — 87.4 percent — because job descriptions are messier prose. "
                 "Second, canonicalisation is deliberate. We use a curated alias table — JS becomes JavaScript, GCP becomes "
                 "Google Cloud Platform — and split rules so Java never merges with JavaScript, or SQL with NoSQL. The result "
                 "is 309 clusters with 0.77 coherence. This is not a perfect ontology, but it is inspectable and reproducible.")

    # =====================================================================
    # 6. Autoencoder
    # =====================================================================
    s = content_slide(prs, "05 · Primary model", "The pre-registered model: a 32-dimensional autoencoder",
                      "M3 was fixed by reconstruction validation before any held-out recall was seen.",
                      page="06")
    # architecture
    add_text(s, 0.72, 1.95, 4.2, 0.25, "ENCODER", size=8.8, color=TEAL, bold=True)
    add_text(s, 5.30, 1.95, 2.8, 0.25, "DECODER", size=8.8, color=TEAL, bold=True)
    boxes = [
        ("Input\n309", 1.95, 0.98, TEAL_LIGHT, TEAL_DARK),
        ("256", 1.55, 0.74, PALE, INK),
        ("64", 1.55, 0.74, PALE, INK),
        ("Bottleneck\n32", 2.00, 0.98, CORAL_LIGHT, CORAL),
        ("64", 1.55, 0.74, PALE, INK),
        ("256", 1.55, 0.74, PALE, INK),
        ("Output\n309", 1.95, 0.98, TEAL_LIGHT, TEAL_DARK),
    ]
    xx = 0.70
    for idx, (label, h, wbox, bg, fg) in enumerate(boxes):
        y = 3.25 - h / 2
        add_card(s, xx, y, wbox, h, fill=bg, line=bg)
        add_text(s, xx + 0.03, y + 0.02, wbox - 0.06, h - 0.04, label,
                 size=8.6 if "\n" in label else 10.5,
                 color=fg, bold=True, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE, line_spacing=0.95)
        if idx < len(boxes) - 1:
            add_text(s, xx + wbox + 0.02, 3.14, 0.20, 0.22, "›", size=16,
                     color=MUTED, align=PP_ALIGN.CENTER)
        xx += wbox + 0.22
    add_text(s, 0.72, 4.55, 3.6, 0.28, "compress", size=9.2, color=MUTED, italic=True)
    add_text(s, 5.35, 4.55, 2.4, 0.28, "reconstruct", size=9.2, color=MUTED, italic=True)

    # training protocol strip
    add_card(s, 0.70, 5.02, 7.35, 0.78, fill=PALE, line=PALE)
    for i, (val, lab) in enumerate([("124", "training rows"), ("21", "validation rows"), ("60", "held-out docs")]):
        xx = 0.92 + i * 2.38
        add_text(s, xx, 5.13, 0.75, 0.30, val, size=15, color=TEAL_DARK, bold=True)
        add_text(s, xx + 0.70, 5.18, 1.55, 0.22, lab, size=8.6, color=GRAY)

    add_card(s, 8.55, 1.95, 4.08, 4.25, fill="F8FAFC", line=LINE)
    add_text(s, 8.8, 2.15, 3.6, 0.3, "WHY THIS MODEL?", size=9.2, color=TEAL, bold=True)
    add_text(s, 8.8, 2.50, 3.6, 0.55, "309 → 32", size=30, color=NAVY, bold=True)
    add_text(s, 8.8, 3.08, 3.55, 0.28, "weighted keywords → latent vector", size=9.5, color=GRAY)
    add_bullets(s, 8.8, 3.50, 3.55, 2.4, [
        ("Compress. ", "The bottleneck forces shared structure across documents."),
        ("Reconstruct. ", "Validation MSE 0.0026 on 21 validation rows."),
        ("Rank. ", "L2-normalise the bottleneck; cosine similarity."),
        ("Tie-break. ", "MD5 hash of CV ID, never ID order."),
    ], size=9.8, space_after=7, line_spacing=1.05)

    add_rect(s, 0.7, 6.35, 11.93, 0.42, fill=TEAL_LIGHT)
    add_text(s, 0.92, 6.43, 11.5, 0.26,
             "Pre-registered: M3 is primary. M1/M2 are baselines; M4–M6 are exploratory ablations.",
             size=10, color=TEAL_DARK, bold=True)
    add_notes(s, "MODEL (4:15–5:00). The primary model was fixed before we looked at held-out recall. It is a "
                 "32-dimensional autoencoder: 309 inputs, down to 256, 64, a 32-dimensional bottleneck, then back up. "
                 "It is trained to reconstruct the weighted keyword vector. On 21 validation documents, reconstruction "
                 "MSE is 0.0026. We then L2-normalise the bottleneck and rank by cosine similarity. Ties are broken by "
                 "an MD5 hash of the CV ID, not by ID order. That matters because the old lexicographic tie-break would "
                 "have inflated the lexical baselines by one hit each. The point of pre-registering M3 was to stop us "
                 "from switching models after seeing the test set.")

    # =====================================================================
    # 7. Headline results
    # =====================================================================
    s = content_slide(prs, "06 · Results", "Headline: 13 of 30 hired CVs land in the top 10",
                      "Recall@10 = 43.3% (95% bootstrap CI 26.7–60.0%), about 5.6× random — but not the best model.",
                      page="07")
    add_picture_fit(s, figs["model"], 0.55, 1.82, 8.35, 4.72)
    add_card(s, 9.08, 1.82, 3.58, 4.72, fill="F8FAFC", line=LINE)
    add_text(s, 9.32, 2.02, 3.1, 0.24, "PRIMARY RESULT", size=8.8, color=CORAL, bold=True)
    add_text(s, 9.32, 2.30, 3.1, 0.72, "43.3%", size=40, color=CORAL, bold=True)
    add_text(s, 9.32, 3.02, 3.1, 0.26, "Recall@10 · 13 of 30", size=10, color=GRAY)
    add_rect(s, 9.32, 3.42, 3.05, 0.012, fill=LINE)
    add_bullets(s, 9.32, 3.60, 3.05, 2.55, [
        ("Random: ", "7.7% (10/130 expected)"),
        ("TF-IDF: ", "63.3% (19/30)"),
        ("SVD-32: ", "66.7% (20/30)"),
        ("M4 / M6: ", "exploratory only, not headline"),
    ], size=9.8, space_after=6, line_spacing=1.03)
    add_text(s, 9.32, 5.88, 3.05, 0.45,
             "Negative result reported,\nnot tuned away.", size=9.2, color=CORAL, bold=True,
             line_spacing=1.1)

    add_text(s, 0.7, 6.65, 11.9, 0.28,
             "n=30. M0 is one random draw; the dashed line is the analytic 10/130 expectation. M4–M6 are exploratory.",
             size=8.8, color=MUTED)
    add_notes(s, "HEADLINE (5:00–6:05). Here is the headline. The pre-registered AE-32 puts 13 of 30 hired CVs in the "
                 "top ten. That is Recall@10 of 43.3 percent, with a 95 percent bootstrap interval from 26.7 to 60.0. "
                 "Random expectation is 10 out of 130, or 7.7 percent, so the model is about 5.6 times random. That is a "
                 "real signal. But it is not the best model. TF-IDF gets 19 of 30 — 63.3 percent. SVD-32 gets 20 of 30 — "
                 "66.7 percent. Both simple baselines beat the autoencoder. The exploratory hybrids do better still: AE plus "
                 "role metadata gets 86.7 percent, and the role-family heuristic gets 96.7 percent. But those were added after "
                 "the primary was fixed, so we do not use them for the headline. This is a negative result, and we report it as one.")

    # =====================================================================
    # 8. Rank distribution
    # =====================================================================
    s = content_slide(prs, "07 · Where it fails", "The median hired CV sits just outside the cut-off",
                      "M3's central mass is worse than the lexical baselines, even though its worst-case tail is shorter.",
                      page="08")
    add_picture_fit(s, figs["rank"], 0.55, 1.82, 7.9, 4.55)

    stats = [
        ("11", "median rank for AE-32", "vs 5.5 for TF-IDF · 7.5 for SVD-32", CORAL),
        ("5 / 30", "ranked first by AE-32", "Hit@1 = 16.7%", TEAL_DARK),
        ("64", "worst AE-32 miss", "5 misses below rank 30", AMBER),
    ]
    for i, (val, head, sub, col) in enumerate(stats):
        y = 1.90 + i * 1.48
        add_card(s, 8.65, y, 4.0, 1.28)
        add_text(s, 8.88, y + 0.12, 1.3, 0.55, val, size=24, color=col, bold=True)
        add_text(s, 10.18, y + 0.18, 2.25, 0.26, head, size=10.2, color=NAVY, bold=True)
        add_text(s, 10.18, y + 0.52, 2.25, 0.46, sub, size=8.8, color=GRAY, line_spacing=1.05)

    add_rect(s, 0.7, 6.45, 11.93, 0.38, fill=TEAL_LIGHT)
    add_text(s, 0.92, 6.53, 11.5, 0.24,
             "M3 has a shorter tail than TF-IDF (129) or SVD (96), but a worse median. Recruiters only read the top 10.",
             size=9.8, color=TEAL_DARK, bold=True)
    add_text(s, 0.7, 6.88, 8.6, 0.18,
             "Dashed line = top-10 cut-off. Ranks capped at 65 for display; two points beyond the cap are not shown.",
             size=7.8, color=MUTED, italic=True)
    add_notes(s, "RANK DISTRIBUTION (6:05–6:50). The rank distribution shows why. For the AE, the median hired CV sits "
                 "at rank 11 — just outside the top ten. TF-IDF's median is 5.5, SVD's is 7.5. The AE does have a shorter "
                 "tail: its worst miss is rank 64, versus 129 for TF-IDF and 96 for SVD. But a shorter tail does not help a "
                 "recruiter who only looks at ten CVs. Only 5 of 30 hired CVs are ranked first by the AE, and 9 of 30 are in "
                 "the top five. The problem is the central mass, not a few outliers.")

    # =====================================================================
    # 9. Error analysis
    # =====================================================================
    s = content_slide(prs, "08 · Error analysis", "Why the autoencoder lost: reconstruction is not ranking",
                      "The misses cluster into hard negatives, weak must-have signal, and label noise.",
                      page="09")
    add_picture_fit(s, figs["error"], 0.55, 1.90, 7.2, 4.15)
    reasons = [
        ("01", "Objective mismatch", "The AE minimises reconstruction error. It preserves keyword co-occurrence, not the fine-grained must-have signal."),
        ("02", "Hard negatives", "7 of 17 misses are near-lookalikes: an HR officer ranked for a finance controller, an account manager for a product manager."),
        ("03", "Signal gaps", "5 misses have low must-have coverage; 4 look like label noise or recruiter context; P08 has zero mapped clusters."),
    ]
    y = 1.88
    for num, head, body in reasons:
        add_card(s, 8.0, y, 4.63, 1.32, fill="F8FAFC", line=LINE)
        add_text(s, 8.22, y + 0.12, 0.4, 0.25, num, size=9.5, color=CORAL, bold=True)
        add_text(s, 8.62, y + 0.10, 3.8, 0.28, head, size=11.8, color=NAVY, bold=True)
        add_text(s, 8.22, y + 0.44, 4.18, 0.80, body, size=9.1, color=GRAY, line_spacing=1.04)
        y += 1.44

    add_text(s, 0.7, 6.42, 11.9, 0.42,
             "A better compressor is not automatically a better ranker.",
             size=17, color=NAVY, bold=True, italic=True)
    add_text(s, 0.7, 6.85, 7.8, 0.18,
             "17 misses for M3 AE-32; categories from the error analysis.",
             size=7.8, color=MUTED, italic=True)
    add_notes(s, "ERROR ANALYSIS (6:50–7:50). So why did the autoencoder lose? The objective is the first reason. It "
                 "minimises reconstruction error, so it preserves what keywords co-occur — not what makes one candidate "
                 "better than another. The second reason is hard negatives. Seven of the seventeen misses are near-lookalikes: "
                 "an HR officer ranked for a finance controller, an account manager ranked for a product manager. Keyword "
                 "overlap is high; the role is wrong. The third reason is signal gaps. Five misses have low must-have coverage. "
                 "Four look like label noise or recruiter context — the hired candidate was not the best on paper. And P08 has "
                 "no mapped clusters at all, so its rank is content-blind. A better compressor is not automatically a better ranker.")

    # =====================================================================
    # 10. Audit and limits
    # =====================================================================
    s = content_slide(prs, "09 · Audit", "The result survives the audit — with clear limits",
                      "All integrity checks pass. The honest reading still includes small-n uncertainty and one broken query.",
                      page="10")
    add_card(s, 0.7, 1.90, 6.05, 4.35, fill="F8FAFC", line=LINE)
    add_text(s, 0.95, 2.08, 4.0, 0.28, "INTEGRITY CHECKS", size=9.2, color=TEAL, bold=True)
    add_text(s, 0.95, 2.38, 2.8, 0.55, "16 / 16", size=30, color=TEAL_DARK, bold=True)
    add_text(s, 2.55, 2.52, 3.9, 0.28, "checks pass", size=12, color=GRAY)
    checks = [
        "0 ground-truth documents in training",
        "IDF, clusters, and AE fit on training only",
        "Hash tie-break, not ID order",
        "130 candidates ranked, pool size fixed",
        "29 / 30 JDs have at least one mapped cluster",
        "All models reported; no post-hoc primary switch",
    ]
    add_bullets(s, 0.95, 3.12, 5.45, 2.25, checks, size=10.2, space_after=7,
                line_spacing=1.05, bullet="✓", bullet_color=TEAL)
    add_rect(s, 0.95, 5.42, 5.45, 0.012, fill=LINE)
    add_text(s, 0.95, 5.58, 5.45, 0.48,
             "Automated in scripts/07_quality_checks.py; recorded in results/checks_report.json.",
             size=8.6, color=MUTED, italic=True, line_spacing=1.05)

    add_card(s, 7.0, 1.90, 5.63, 4.35, fill=WHITE, line=LINE)
    add_text(s, 7.25, 2.08, 4.8, 0.28, "WHAT CHANGES THE READING", size=9.2, color=CORAL, bold=True)
    add_bullets(s, 7.25, 2.48, 5.1, 3.55, [
        ("Tie-break correction. ", "The old lexicographic rule would have reported M1 20/30 and M2 21/30. We use hash-based."),
        ("P08 is content-blind. ", "Zero mapped clusters; its rank is not model evidence."),
        ("Tech-only subset. ", "M3 3/14 vs M1 7/14 and M2 8/14 — the negative result holds."),
        ("Small n. ", "Wide intervals; no significance claims."),
        ("Label noise. ", "Hired is not always best on paper."),
    ], size=9.6, space_after=7, line_spacing=1.04, bullet_color=CORAL)
    add_rect(s, 7.25, 5.42, 5.1, 0.012, fill=LINE)
    add_text(s, 7.25, 5.58, 5.1, 0.48,
             "Cannot claim: statistical significance, production readiness, or that the AE is the best architecture.",
             size=8.8, color=CORAL, bold=True, line_spacing=1.05)

    add_rect(s, 0.7, 6.42, 11.93, 0.40, fill=PALE)
    add_text(s, 0.92, 6.50, 11.5, 0.24,
             "This is a baseline result, not a production claim. The repo records every deviation.",
             size=10, color=INK, bold=True)
    add_notes(s, "AUDIT (7:50–8:40). We also audited the result. All 16 integrity checks pass: zero ground-truth documents "
                 "in training, IDF and clusters and the autoencoder fit on training only, a fixed candidate pool of 130, and a "
                 "hash tie-break. The audit changes how you read two numbers. First, the old lexicographic tie-break would have "
                 "reported 20/30 for TF-IDF and 21/30 for SVD instead of 19 and 20. We use the hash rule. Second, on the tech-only "
                 "subset — the brief's actual focus — the AE gets 3 of 14, versus 7 for TF-IDF and 8 for SVD. So the negative result "
                 "is not an artefact of non-tech roles. With n=30, these intervals are wide; this is a baseline, not a production claim.")

    # =====================================================================
    # 11. Recommendations
    # =====================================================================
    s = content_slide(prs, "10 · Recommendations", "What we would ship next: a hybrid shortlist assistant",
                      "Do not deploy AE-32 as-is. Combine lexical similarity, must-have coverage, and role metadata.",
                      page="11")
    columns = [
        ("NOW", "0–4 weeks", TEAL, [
            "Must-have coverage filter / re-rank",
            "Hard filters: location, language, seniority, years",
            "Second extraction pass or stronger local model",
        ], "Success: +1–2 more hits in the top 10"),
        ("NEXT", "1–2 months", TEAL_DARK, [
            "Ontology review of the 309 clusters",
            "Ranking-aware embeddings or cross-encoder",
            "Calibrated scores and evidence spans",
        ], "Success: calibrated, explainable scores"),
        ("LATER", "One quarter", CORAL, [
            "Collect more labelled pairs",
            "Learning-to-rank on recruiter decisions",
            "Structured domain and years features",
        ], "Success: learning-to-rank on 100+ pairs"),
    ]
    for i, (tag, horizon, col, items, success) in enumerate(columns):
        x = 0.7 + i * 4.05
        add_card(s, x, 1.95, 3.8, 3.55)
        add_rect(s, x, 1.95, 3.8, 0.55, fill=col)
        add_text(s, x + 0.22, 2.08, 1.2, 0.26, tag, size=10, color=WHITE, bold=True)
        add_text(s, x + 1.15, 2.09, 2.4, 0.24, horizon, size=9, color=WHITE, align=PP_ALIGN.RIGHT)
        add_bullets(s, x + 0.22, 2.78, 3.35, 1.9, items, size=10.8, space_after=10,
                    line_spacing=1.08, bullet_color=col)
        add_rect(s, x + 0.22, 4.62, 3.35, 0.012, fill=LINE)
        add_text(s, x + 0.22, 4.78, 3.35, 0.48, success, size=9.0, color=col, bold=True,
                 line_spacing=1.05)

    add_card(s, 0.7, 5.72, 11.93, 1.05, fill=NAVY, line=NAVY)
    add_text(s, 0.95, 5.88, 11.4, 0.28,
             "The ablation points the same way: role metadata is highly predictive (M4 86.7%, M6 96.7% exploratory).",
             size=11.2, color=WHITE, bold=True)
    add_text(s, 0.95, 6.23, 11.4, 0.28,
             "Ship a hybrid: lexical similarity + must-have coverage + role metadata, with a recruiter in the loop.",
             size=10.2, color="AFC4D4")

    add_notes(s, "RECOMMENDATIONS (8:40–9:30). What would we ship next? Not the AE as-is. The first priority is must-have "
                 "coverage: filter or re-rank by the skills the JD marks as mandatory. The second is hard filters — location, "
                 "language, seniority, years — which the brief lists and our baseline deliberately left out. The third is better "
                 "extraction: a second pass or a stronger local model. Then a proper ontology review, and a ranking-aware objective — "
                 "sentence embeddings or a cross-encoder — instead of reconstruction. The ablation points the same way: role metadata "
                 "is highly predictive. So the production baseline should combine lexical similarity, must-have coverage, and role "
                 "metadata, with a recruiter in the loop. That is a hybrid shortlist assistant, not a bigger autoencoder.")

    # =====================================================================
    # 12. Conclusion
    # =====================================================================
    s = content_slide(prs, "11 · Conclusion", "Three things to remember",
                      "The brief was delivered end-to-end; the negative result is part of the deliverable.",
                      page="12")
    takeaways = [
        ("01", "Brief delivered", "Data protocol, matching guide, baseline, evaluation, Streamlit report, and a generated validation record.",
         "Evidence: 16/16 integrity checks pass", TEAL),
        ("02", "Honest negative result", "AE-32: 43.3% Recall@10, 5.6× random — but below TF-IDF (63.3%) and SVD (66.7%).",
         "Evidence: 13/30 vs 19/30 and 20/30", CORAL),
        ("03", "Hybrid is the next win", "Lexical + must-have + role metadata, with a recruiter in the loop. Not a bigger autoencoder.",
         "Next: collect 100+ labelled pairs", TEAL_DARK),
    ]
    for i, (num, head, body, evidence, col) in enumerate(takeaways):
        x = 0.7 + i * 4.05
        add_card(s, x, 1.95, 3.8, 2.95)
        add_text(s, x + 0.22, 2.10, 0.6, 0.45, num, size=20, color=col, bold=True)
        add_text(s, x + 0.22, 2.62, 3.3, 0.32, head, size=13.5, color=NAVY, bold=True)
        add_text(s, x + 0.22, 3.05, 3.35, 1.15, body, size=10.4, color=GRAY, line_spacing=1.08)
        add_rect(s, x + 0.22, 4.28, 3.35, 0.012, fill=LINE)
        add_text(s, x + 0.22, 4.42, 3.35, 0.28, evidence, size=8.8, color=col, bold=True)

    add_rect(s, 0.7, 5.28, 11.93, 1.15, fill=NAVY)
    add_text(s, 1.0, 5.48, 11.35, 0.5,
             "A shortlist assistant, not an auto-hire button.",
             size=24, color=WHITE, bold=True)
    add_text(s, 1.0, 6.02, 11.35, 0.25,
             "Questions welcome · repo: run_all.py · app.py · VALIDATION.md",
             size=9.5, color="AFC4D4")

    add_notes(s, "CLOSE (9:30–10:00). Three things to remember. One: we delivered the brief end-to-end — data protocol, "
                 "matching guide, baseline, evaluation, app, and a validation record. Two: the pre-registered autoencoder is an "
                 "honest negative result — 43.3 percent, better than random but worse than TF-IDF and SVD. Three: the next win is "
                 "hybrid and human-in-the-loop, not a bigger model. The repository is reproducible end-to-end. Thank you — we are "
                 "happy to take questions.")

    # =====================================================================
    # Appendix A1: full metrics
    # =====================================================================
    s = content_slide(prs, "Appendix A", "Full model comparison", "All seven models, same 30 queries and 130-candidate pool.",
                      page="A1", total="A3")
    rows = [
        ["Model", "Hits", "Recall@10", "Hit@1", "Hit@5", "MRR@10", "nDCG@10", "95% bootstrap CI"],
        ["M0 random", "1/30", "3.3%", "0.0%", "0.0%", "0.004", "0.010", "0.0–10.0%"],
        ["M1 TF-IDF", "19/30", "63.3%", "20.0%", "50.0%", "0.334", "0.405", "46.7–80.0%"],
        ["M2 SVD-32", "20/30", "66.7%", "6.7%", "33.3%", "0.219", "0.323", "50.0–83.3%"],
        ["M3 AE-32 (primary)", "13/30", "43.3%", "16.7%", "30.0%", "0.229", "0.276", "26.7–60.0%"],
        ["M4 AE + metadata", "26/30", "86.7%", "26.7%", "46.7%", "0.375", "0.486", "73.3–96.7%"],
        ["M5 AE + must-have", "12/30", "40.0%", "13.3%", "20.0%", "0.187", "0.235", "23.3–56.7%"],
        ["M6 role heuristic", "29/30", "96.7%", "33.3%", "56.7%", "0.455", "0.571", "90.0–100.0%"],
    ]
    add_table(s, 0.7, 1.95, 11.93, 4.7, rows,
              [2.55, 0.9, 1.15, 1.0, 1.0, 1.0, 1.15, 2.4],
              font_size=11, header_size=10, row_height=0.50, highlight_rows={4})
    add_text(s, 0.7, 6.55, 11.9, 0.3,
             "M4–M6 are exploratory and were not used to select the primary. No significance test is claimed.",
             size=9.2, color=GRAY)
    add_notes(s, "Appendix. Full metric table. M3 is the pre-registered primary; M4–M6 are exploratory.")

    # =====================================================================
    # Appendix A2: per-role
    # =====================================================================
    s = content_slide(prs, "Appendix B", "Recall@10 by role family", "Where the AE helps and where it loses to TF-IDF.",
                      page="A2", total="A3")
    role = per_query[per_query.model.isin(["M1_tfidf", "M2_svd32", "M3_ae32"])]
    pivot = role.pivot_table(index="role_family", columns="model",
                             values="hit_at_10", aggfunc="mean")
    counts = role.groupby("role_family")["jd_id"].nunique()
    role_order = ["Data & AI", "Engineering", "Product", "Design & Creative",
                  "Marketing", "Sales & BD", "Finance & Legal", "Operations & HR"]
    rows = [["Role family", "n", "M1 TF-IDF", "M2 SVD-32", "M3 AE-32"]]
    for fam in role_order:
        r1 = pivot.loc[fam, "M1_tfidf"] if fam in pivot.index else np.nan
        r2 = pivot.loc[fam, "M2_svd32"] if fam in pivot.index else np.nan
        r3 = pivot.loc[fam, "M3_ae32"] if fam in pivot.index else np.nan
        rows.append([fam, str(int(counts.get(fam, 0))), f"{r1:.0%}", f"{r2:.0%}", f"{r3:.0%}"])
    add_table(s, 0.7, 1.95, 8.1, 4.7, rows, [2.9, 0.7, 1.45, 1.45, 1.45],
              font_size=10.5, header_size=10, row_height=0.46)
    add_card(s, 9.15, 1.95, 3.48, 2.1, fill="F8FAFC", line=LINE)
    add_text(s, 9.38, 2.12, 3.0, 0.28, "READ THIS", size=9.2, color=TEAL, bold=True)
    add_bullets(s, 9.38, 2.45, 3.0, 1.45, [
        "M3 is strongest in Sales & BD and Marketing.",
        "M3 collapses in Data & AI — the core tech brief (14%).",
        "Small cells: 2–7 queries per role; descriptive only.",
    ], size=9.2, space_after=5, line_spacing=1.04)
    add_card(s, 9.15, 4.25, 3.48, 1.55, fill=CORAL_LIGHT, line=CORAL_LIGHT)
    add_text(s, 9.38, 4.42, 3.0, 0.28, "TECH-ONLY SUBSET", size=9.2, color=CORAL, bold=True)
    add_text(s, 9.38, 4.75, 3.0, 0.8,
             "M3 3/14 · M1 7/14 · M2 8/14\nSame held-out pairs; secondary analysis.",
             size=9.5, color=INK, line_spacing=1.1)
    add_text(s, 0.7, 6.78, 11.9, 0.2,
             "Role families parsed from the JD header. Per-role n is small; differences are descriptive, not inferential.",
             size=8.5, color=MUTED, italic=True)
    add_notes(s, "Appendix. Per-role recall. M3 is strongest in Sales & BD and Marketing, weakest in Data & AI, which is "
                 "the brief's core. Cells are small, so this is descriptive.")

    # =====================================================================
    # Appendix A3: reproducibility
    # =====================================================================
    s = content_slide(prs, "Appendix C", "Reproducibility and artifacts",
                      "One command rebuilds the run; the validation record is generated from artifacts, not hand-written.",
                      page="A3", total="A3")
    cards = [
        ("RUN", "python run_all.py", "validate → extract → cluster → AE → rank → report → checks", TEAL),
        ("REPORT", "streamlit run app.py", "Five-page interactive report: data, method, results, errors, evidence", TEAL_DARK),
        ("AUDIT", "python scripts/07_quality_checks.py", "Leakage, tie-bias, pool-size and integrity checks", CORAL),
        ("READ", "VALIDATION.md", "Generated run record: splits, extraction, metrics, feedback audit, deviations", AMBER),
    ]
    for i, (tag, cmd, desc, col) in enumerate(cards):
        col_i = i % 2
        row_i = i // 2
        x = 0.7 + col_i * 6.05
        y = 1.95 + row_i * 2.15
        add_card(s, x, y, 5.8, 1.9)
        add_text(s, x + 0.22, y + 0.16, 1.0, 0.24, tag, size=9.2, color=col, bold=True)
        add_text(s, x + 0.22, y + 0.48, 5.3, 0.38, cmd, size=15, color=NAVY, bold=True)
        add_text(s, x + 0.22, y + 1.02, 5.25, 0.7, desc, size=10, color=GRAY, line_spacing=1.05)
    add_rect(s, 0.7, 6.35, 11.93, 0.4, fill=TEAL_LIGHT)
    add_text(s, 0.92, 6.43, 11.5, 0.24,
             "Seed 42 · local Ollama only · SHA-256 cache per document · all figures and tables regenerated from run artifacts",
             size=9.5, color=TEAL_DARK, bold=True)
    add_notes(s, "Appendix. Reproducibility: run_all.py rebuilds the pipeline, app.py opens the five-page report, "
                 "07_quality_checks.py audits leakage and tie bias, and VALIDATION.md is generated from artifacts.")

    out = OUT / "AI_CV_Matching_Presentation.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    figures = make_figures()
    path = build(figures)
    print(f"Wrote {path}")

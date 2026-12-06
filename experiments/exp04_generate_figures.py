"""
Étape 6 : Génération des 5 figures vectorielles SVG haute qualité et du récapitulatif
des tableaux formatés (Markdown + LaTeX) à partir des JSON d'expériences.

Figures générées dans results/figures/ :
- fig1_noniid_vs_fl.svg          : Non-IID vs FL (Recall A, B, C)
- fig2_convergence_aggregators.svg : Convergence PR-AUC (rounds 1..25) des 7 agrégateurs
- fig3_heterogeneity_fednova.svg : Correction de l'hétérogénéité E=[1,2,3] (FedAvg vs FedNova vs Hybride)
- fig4_attacks_defenses_prauc.svg: Robustesse PR-AUC sur les 13 scénarios (Attaques x Défenses)
- fig5_backdoor_stealth.svg      : Furtivité du Backdoor (PR-AUC propre vs ASR %)

Tableaux générés dans results/tables_recap.md (formats Markdown et LaTeX).
"""

import html
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FONT = "Segoe UI, Arial, Helvetica, sans-serif"


def esc(text: str) -> str:
    return html.escape(str(text))


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'  <rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'  <rect x="0.5" y="0.5" width="{width-1}" height="{height-1}" fill="none" stroke="#E2E8F0" rx="8"/>',
        f'  <text x="{width/2:.1f}" y="34" text-anchor="middle" font-family="{FONT}" font-size="18" font-weight="700" fill="#0F172A">{esc(title)}</text>',
        f'  <text x="{width/2:.1f}" y="54" text-anchor="middle" font-family="{FONT}" font-size="12.5" fill="#475569">{esc(subtitle)}</text>',
    ]


def draw_y_grid(
    lines: list[str],
    x0: float,
    x1: float,
    y_top: float,
    y_bot: float,
    ticks: list[float],
    ymin: float,
    ymax: float,
    fmt: str = "{:.0f}%",
    axis_label: str = "",
):
    for t in ticks:
        y = y_bot - (t - ymin) / (ymax - ymin) * (y_bot - y_top)
        stroke = "#CBD5E1" if t == ymin else "#E2E8F0"
        dash = "" if t == ymin else ' stroke-dasharray="4,4"'
        lines.append(f'  <line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        lines.append(
            f'  <text x="{x0-10:.1f}" y="{y+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#475569">{esc(fmt.format(t))}</text>'
        )
    lines.append(f'  <line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x0:.1f}" y2="{y_bot:.1f}" stroke="#94A3B8" stroke-width="1.2"/>')
    if axis_label:
        ymid = (y_top + y_bot) / 2.0
        lines.append(
            f'  <text x="22" y="{ymid:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155" transform="rotate(-90 22 {ymid:.1f})">{esc(axis_label)}</text>'
        )


def draw_legend_horizontal(lines: list[str], items: list[tuple[str, str]], cx: float, y: float, item_w: float = 145):
    total_w = len(items) * item_w
    start_x = cx - total_w / 2.0
    for i, (label, color) in enumerate(items):
        x = start_x + i * item_w
        lines.append(f'  <rect x="{x:.1f}" y="{y-10:.1f}" width="13" height="13" rx="2.5" fill="{color}"/>')
        lines.append(
            f'  <text x="{x+19:.1f}" y="{y+1:.1f}" font-family="{FONT}" font-size="12" fill="#1E293B">{esc(label)}</text>'
        )


# ----------------------------------------------------------------------
# FIG 1 : Non-IID vs FL (Recall par type de fraude A, B, C)
# ----------------------------------------------------------------------
def make_fig1(baselines: dict, aggs: dict):
    W, H = 980, 500
    lines = svg_header(
        W,
        H,
        "Fig. 1 — Impact du régime Non-IID vs Apprentissage Fédéré",
        "Recall (%) par type de fraude (A : E-commerce, B : POS, C : Services) sur le jeu de test global intact (555 719 transactions)",
    )

    x0, x1 = 76, W - 30
    y_top, y_bot = 105, H - 78
    draw_y_grid(lines, x0, x1, y_top, y_bot, [0, 20, 40, 60, 80, 100], 0, 100, "{:.0f}%", "Recall par type de fraude (%)")

    colors = ["#2563EB", "#0D9488", "#D97706"]  # A, B, C
    draw_legend_horizontal(
        lines,
        [
            ("Fraude A (E-commerce)", colors[0]),
            ("Fraude B (Point de vente)", colors[1]),
            ("Fraude C (Services & loisirs)", colors[2]),
        ],
        W / 2.0,
        82,
        item_w=215,
    )

    groups = [
        ("Client 1\n(seul)", baselines["runs"]["local_client_1"]["final"]),
        ("Client 2\n(seul)", baselines["runs"]["local_client_2"]["final"]),
        ("Client 3\n(seul)", baselines["runs"]["local_client_3"]["final"]),
        ("FedAvg", aggs["runs"]["fedavg"]["final"]),
        ("FedProx", aggs["runs"]["fedprox"]["final"]),
        ("FedNova", aggs["runs"]["fednova"]["final"]),
        ("FedAvgM", aggs["runs"]["fedavgm"]["final"]),
        ("SCAFFOLD", aggs["runs"]["scaffold"]["final"]),
        ("Centralisé\n(borne sup.)", baselines["runs"]["centralized"]["final"]),
    ]

    n_g = len(groups)
    slot_w = (x1 - x0) / n_g
    bar_w = slot_w * 0.23
    gap = 3.5

    # Séparateurs visuels entre Locaux | FL | Centralisé
    for sep_idx in [3, 8]:
        sx = x0 + sep_idx * slot_w
        lines.append(f'  <line x1="{sx:.1f}" y1="{y_top:.1f}" x2="{sx:.1f}" y2="{y_bot:.1f}" stroke="#94A3B8" stroke-width="1" stroke-dasharray="5,4"/>')

    for i, (label, m) in enumerate(groups):
        gx = x0 + (i + 0.5) * slot_w
        vals = [m["recall_A"] * 100.0, m["recall_B"] * 100.0, m["recall_C"] * 100.0]
        total_bw = 3 * bar_w + 2 * gap
        bx_start = gx - total_bw / 2.0

        for k, (v, col) in enumerate(zip(vals, colors)):
            bx = bx_start + k * (bar_w + gap)
            bh = (v / 100.0) * (y_bot - y_top)
            by = y_bot - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 0.8):.1f}" rx="2" fill="{col}"/>')
            if v >= 12.0 or v < 5.0:
                ty = by - 4 if v >= 8 else y_bot - 5
                txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                lines.append(
                    f'  <text x="{bx + bar_w/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="600" fill="#334155">{txt}</text>'
                )

        # Étiquette X multi-ligne
        parts = label.split("\n")
        for li, part in enumerate(parts):
            fw = "700" if "Centralisé" in label or "SCAFFOLD" in label else "500"
            lines.append(
                f'  <text x="{gx:.1f}" y="{y_bot + 18 + li*14:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="{fw}" fill="#1E293B">{esc(part)}</text>'
            )

    # Annotations de zone en bas
    lines.append(f'  <text x="{x0 + 1.5*slot_w:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT}" font-size="11" font-style="italic" fill="#64748B">Modèles locaux isolés (Non-IID)</text>')
    lines.append(f'  <text x="{x0 + 5.5*slot_w:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT}" font-size="11" font-style="italic" fill="#2563EB">Apprentissage Fédéré (sans partage de données)</text>')
    lines.append(f'  <text x="{x0 + 8.5*slot_w:.1f}" y="{H-14}" text-anchor="middle" font-family="{FONT}" font-size="11" font-style="italic" fill="#059669">Référence</text>')

    lines.append("</svg>")
    (FIG_DIR / "fig1_noniid_vs_fl.svg").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# FIG 2 : Convergence PR-AUC des 7 agrégateurs (rounds 1 à 25)
# ----------------------------------------------------------------------
def make_fig2(baselines: dict, aggs: dict):
    W, H = 980, 520
    lines = svg_header(
        W,
        H,
        "Fig. 2 — Convergence PR-AUC des 7 méthodes d'agrégation FL",
        "Évolution du PR-AUC sur le jeu de test global (25 rounds, hétérogénéité locale E = [1, 2, 3])",
    )

    x0, x1 = 76, W - 210
    y_top, y_bot = 82, H - 62
    ymin, ymax = 0.0, 0.90
    draw_y_grid(lines, x0, x1, y_top, y_bot, [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90], ymin, ymax, "{:.2f}", "PR-AUC (Average Precision)")

    # Axe X (rounds 1..25)
    for r in [1, 5, 10, 15, 20, 25]:
        x = x0 + (r - 1) / 24.0 * (x1 - x0)
        lines.append(f'  <line x1="{x:.1f}" y1="{y_top:.1f}" x2="{x:.1f}" y2="{y_bot:.1f}" stroke="#F1F5F9" stroke-width="1"/>')
        lines.append(f'  <text x="{x:.1f}" y="{y_bot+20:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#475569">{r}</text>')
    lines.append(f'  <text x="{(x0+x1)/2:.1f}" y="{H-16}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="600" fill="#334155">Round de communication</text>')

    # Borne supérieure centralisée
    cent_prauc = baselines["runs"]["centralized"]["final"]["pr_auc"]
    yc = y_bot - (cent_prauc - ymin) / (ymax - ymin) * (y_bot - y_top)
    lines.append(f'  <line x1="{x0:.1f}" y1="{yc:.1f}" x2="{x1:.1f}" y2="{yc:.1f}" stroke="#0F172A" stroke-width="2" stroke-dasharray="7,5"/>')
    lines.append(
        f'  <text x="{x0+8:.1f}" y="{yc-7:.1f}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#0F172A">Borne supérieure Centralisé ({cent_prauc:.4f})</text>'
    )

    series = [
        ("scaffold", "SCAFFOLD", "#DC2626", "2.6", ""),
        ("fedavgm", "FedAvgM", "#2563EB", "2.6", ""),
        ("fedprox", "FedProx", "#059669", "2.2", ""),
        ("fednova", "FedNova", "#D97706", "2.2", ""),
        ("hybrid", "FedProx+FedNova", "#7C3AED", "2.0", "5,3"),
        ("fedma", "FedMA", "#0891B2", "2.0", "3,3"),
        ("fedavg", "FedAvg", "#64748B", "2.2", ""),
    ]

    for key, label, col, sw, dash in series:
        hist = aggs["runs"][key]["history"]
        pts = []
        for h in hist:
            x = x0 + (h["round"] - 1) / 24.0 * (x1 - x0)
            y = y_bot - (h["pr_auc"] - ymin) / (ymax - ymin) * (y_bot - y_top)
            pts.append((x, y))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} points="{poly}"/>')
        # Marqueur au dernier point
        lx, ly = pts[-1]
        lines.append(f'  <circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.8" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')

    # Légende à droite (triée par PR-AUC final décroissant)
    leg_x = x1 + 18
    leg_y = y_top + 14
    lines.append(f'  <rect x="{leg_x-8}" y="{leg_y-18}" width="186" height="{len(series)*34 + 34}" rx="6" fill="#F8FAFC" stroke="#E2E8F0"/>')
    lines.append(f'  <text x="{leg_x+4}" y="{leg_y-1}" font-family="{FONT}" font-size="12" font-weight="700" fill="#0F172A">Méthodes (PR-AUC final)</text>')

    for idx, (key, label, col, sw, dash) in enumerate(series):
        val = aggs["runs"][key]["final"]["pr_auc"]
        yy = leg_y + 26 + idx * 32
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <line x1="{leg_x+4}" y1="{yy-4}" x2="{leg_x+26}" y2="{yy-4}" stroke="{col}" stroke-width="2.6"{dash_attr}/>')
        lines.append(f'  <circle cx="{leg_x+15}" cy="{yy-4}" r="3" fill="{col}"/>')
        lines.append(f'  <text x="{leg_x+34}" y="{yy}" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#1E293B">{esc(label)}</text>')
        lines.append(f'  <text x="{leg_x+170}" y="{yy}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{col}">{val:.4f}</text>')

    lines.append("</svg>")
    (FIG_DIR / "fig2_convergence_aggregators.svg").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# FIG 3 : Correction de l'hétérogénéité E=[1,2,3] (FedAvg vs FedNova vs Hybride)
# ----------------------------------------------------------------------
def make_fig3(aggs: dict):
    W, H = 840, 470
    lines = svg_header(
        W,
        H,
        "Fig. 3 — Correction de l'hétérogénéité locale (E = [1, 2, 3])",
        "Comparaison du Recall (%) par type de fraude : FedAvg vs FedNova vs Hybride FedProx+FedNova",
    )

    x0, x1 = 76, W - 36
    y_top, y_bot = 132, H - 68
    draw_y_grid(lines, x0, x1, y_top, y_bot, [0, 20, 40, 60, 80, 100], 0, 100, "{:.0f}%", "Recall (%)")

    methods = [
        ("fedavg", "FedAvg", "#64748B"),
        ("fednova", "FedNova", "#2563EB"),
        ("hybrid", "Hybride FedProx+FedNova", "#7C3AED"),
    ]
    draw_legend_horizontal(lines, [(m[1], m[2]) for m in methods], W / 2.0, 80, item_w=205)

    cats = [
        ("recall_A", "Fraude A — Client 1 (E = 1 époque)"),
        ("recall_B", "Fraude B — Client 2 (E = 2 époques)"),
        ("recall_C", "Fraude C — Client 3 (E = 3 époques)"),
        ("recall", "Recall Global (A + B + C)"),
    ]

    slot_w = (x1 - x0) / len(cats)
    bar_w = slot_w * 0.23
    gap = 6.0

    for i, (metric_key, cat_label) in enumerate(cats):
        gx = x0 + (i + 0.5) * slot_w
        total_bw = 3 * bar_w + 2 * gap
        bx_start = gx - total_bw / 2.0

        for k, (mkey, _, col) in enumerate(methods):
            v = aggs["runs"][mkey]["final"][metric_key] * 100.0
            bx = bx_start + k * (bar_w + gap)
            bh = (v / 100.0) * (y_bot - y_top)
            by = y_bot - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lines.append(
                f'  <text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="{col}">{v:.1f}%</text>'
            )

        # Étiquette X
        parts = cat_label.split(" — ")
        if len(parts) == 2:
            lines.append(f'  <text x="{gx:.1f}" y="{y_bot+20:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#0F172A">{esc(parts[0])}</text>')
            lines.append(f'  <text x="{gx:.1f}" y="{y_bot+35:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#475569">{esc(parts[1])}</text>')
        else:
            lines.append(f'  <text x="{gx:.1f}" y="{y_bot+24:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#0F172A">{esc(cat_label)}</text>')

    # Callout visuel placé proprement dans l'espace dédié au-dessus de Fraude A (zéro chevauchement)
    cx_a = x0 + 0.5 * slot_w
    lines.append(f'  <rect x="{cx_a-90:.1f}" y="94" width="180" height="22" rx="4" fill="#EFF6FF" stroke="#BFDBFE"/>')
    lines.append(f'  <text x="{cx_a:.1f}" y="109" text-anchor="middle" font-family="{FONT}" font-size="10.8" font-weight="700" fill="#1D4ED8">+18,8 à +19,7 pts sur Client 1</text>')

    lines.append("</svg>")
    (FIG_DIR / "fig3_heterogeneity_fednova.svg").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# FIG 4 : Robustesse Attaques x Défenses (PR-AUC sur les 13 scénarios)
# ----------------------------------------------------------------------
def make_fig4(ad: dict):
    W, H = 960, 500
    lines = svg_header(
        W,
        H,
        "Fig. 4 — Robustesse : Impact des 3 attaques et apport des 3 défenses",
        "PR-AUC sur le jeu de test global intact (FedAvg, 20 rounds, Client 1 malveillant)",
    )

    x0, x1 = 76, W - 34
    y_top, y_bot = 112, H - 70
    ymin, ymax = 0.0, 0.85
    draw_y_grid(lines, x0, x1, y_top, y_bot, [0.0, 0.20, 0.40, 0.60, 0.80], ymin, ymax, "{:.2f}", "PR-AUC (données propres)")

    defenses = [
        ("none", "Sans défense", "#DC2626"),
        ("clipping", "Gradient Clipping (C=0,69)", "#2563EB"),
        ("krum", "Krum (k=1)", "#D97706"),
        ("median", "Médiane", "#059669"),
    ]
    draw_legend_horizontal(lines, [(d[1], d[2]) for d in defenses], W / 2.0, 86, item_w=195)

    # Ligne de référence saine
    clean_prauc = ad["scenarios"]["clean_none"]["final"]["pr_auc"]
    yc = y_bot - (clean_prauc - ymin) / (ymax - ymin) * (y_bot - y_top)
    lines.append(f'  <line x1="{x0:.1f}" y1="{yc:.1f}" x2="{x1:.1f}" y2="{yc:.1f}" stroke="#0F172A" stroke-width="2" stroke-dasharray="7,5"/>')
    lines.append(
        f'  <text x="{x1-6:.1f}" y="{yc-7:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#0F172A">Référence saine FedAvg ({clean_prauc:.4f})</text>'
    )

    attacks = [
        ("label_flip", "Empoisonnement des données\n(Label Flipping)"),
        ("backdoor", "Attaque Backdoor*\n(sur données propres)"),
        ("model_poison", "Empoisonnement de modèle\n(Sign-Flipping α = 15)"),
    ]

    slot_w = (x1 - x0) / len(attacks)
    bar_w = slot_w * 0.17
    gap = 8.0

    for i, (akey, alabel) in enumerate(attacks):
        gx = x0 + (i + 0.5) * slot_w
        total_bw = 4 * bar_w + 3 * gap
        bx_start = gx - total_bw / 2.0

        for k, (dkey, _, col) in enumerate(defenses):
            v = ad["scenarios"][f"{akey}__{dkey}"]["final"]["pr_auc"]
            bx = bx_start + k * (bar_w + gap)
            bh = (v - ymin) / (ymax - ymin) * (y_bot - y_top)
            by = y_bot - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 2.0):.1f}" rx="3" fill="{col}"/>')
            ty = by - 6 if bh > 12 else y_bot - 10
            lines.append(
                f'  <text x="{bx+bar_w/2:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="{col}">{v:.3f}</text>'
            )

        for li, part in enumerate(alabel.split("\n")):
            fw = "700" if li == 0 else "400"
            lines.append(
                f'  <text x="{gx:.1f}" y="{y_bot+22+li*15:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="{fw}" fill="#1E293B">{esc(part)}</text>'
            )

    lines.append(
        f'  <text x="{x0}" y="{H-12}" font-family="{FONT}" font-size="10.5" font-style="italic" fill="#64748B">*Pour Backdoor, un PR-AUC propre élevé masque une compromission sévère (ASR = 87,8 % à 100 %, voir Fig. 5).</text>'
    )

    lines.append("</svg>")
    (FIG_DIR / "fig4_attacks_defenses_prauc.svg").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# FIG 5 : Furtivité du Backdoor (PR-AUC propre vs ASR %)
# ----------------------------------------------------------------------
def make_fig5(ad: dict):
    W, H = 860, 470
    lines = svg_header(
        W,
        H,
        "Fig. 5 — Furtivité de l'attaque Backdoor : PR-AUC propre vs ASR",
        "Comparaison entre performance apparente sur données propres et taux de contournement par trigger (ASR sur 1 446 fraudes)",
    )

    x0, x1 = 76, W - 36
    y_top, y_bot = 110, H - 68
    draw_y_grid(lines, x0, x1, y_top, y_bot, [0, 20, 40, 60, 80, 100], 0, 100, "{:.0f}%", "Score (%)")

    draw_legend_horizontal(
        lines,
        [
            ("PR-AUC sur données propres (×100)", "#2563EB"),
            ("ASR — Attack Success Rate (%)", "#DC2626"),
        ],
        W / 2.0,
        84,
        item_w=275,
    )

    # Ligne de référence PR-AUC sain
    clean_pct = ad["scenarios"]["clean_none"]["final"]["pr_auc"] * 100.0
    yc = y_bot - (clean_pct / 100.0) * (y_bot - y_top)
    lines.append(f'  <line x1="{x0:.1f}" y1="{yc:.1f}" x2="{x1:.1f}" y2="{yc:.1f}" stroke="#2563EB" stroke-width="1.6" stroke-dasharray="6,4"/>')
    lines.append(
        f'  <text x="{x1-4:.1f}" y="{yc-6:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" font-weight="600" fill="#1D4ED8">PR-AUC sain ({clean_pct:.1f}%)</text>'
    )

    items = [
        ("backdoor__none", "Backdoor\nSans défense"),
        ("backdoor__clipping", "Backdoor\n+ Gradient Clipping"),
        ("backdoor__krum", "Backdoor\n+ Krum (k=1)"),
        ("backdoor__median", "Backdoor\n+ Médiane"),
    ]

    slot_w = (x1 - x0) / len(items)
    bar_w = slot_w * 0.27
    gap = 10.0

    for i, (skey, label) in enumerate(items):
        m = ad["scenarios"][skey]["final"]
        pr_pct = m["pr_auc"] * 100.0
        asr_pct = m["backdoor_asr"] * 100.0
        gx = x0 + (i + 0.5) * slot_w
        bx1 = gx - bar_w - gap / 2.0
        bx2 = gx + gap / 2.0

        for bx, val, col in [(bx1, pr_pct, "#2563EB"), (bx2, asr_pct, "#DC2626")]:
            bh = (val / 100.0) * (y_bot - y_top)
            by = y_bot - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lines.append(
                f'  <text x="{bx+bar_w/2:.1f}" y="{by-6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{col}">{val:.1f}%</text>'
            )

        for li, part in enumerate(label.split("\n")):
            fw = "700" if li == 0 else "500"
            lines.append(
                f'  <text x="{gx:.1f}" y="{y_bot+20+li*15:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="{fw}" fill="#1E293B">{esc(part)}</text>'
            )

    lines.append("</svg>")
    (FIG_DIR / "fig5_backdoor_stealth.svg").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# TABLEAUX RÉCAPITULATIFS (Markdown + LaTeX)
# ----------------------------------------------------------------------
def make_tables_recap(meta: dict, baselines: dict, aggs: dict, ad: dict):
    out = []
    out.append("# Tableaux récapitulatifs — Mini-projet FL (Choix 3)\n")
    out.append("Tableaux formatés en **Markdown** et **LaTeX** prêts à être intégrés dans le rapport final (Étape 7).\n")

    # ---- TABLEAU 1 : Répartition Non-IID ----
    out.append("## Tableau 1 — Répartition Non-IID du dataset Sparkov\n")
    out.append("### Format Markdown\n")
    out.append("| Partition | Total | Normales (0) | Fraude A (`*_net`) | Fraude B (`*_pos`) | Fraude C (Autres) | Taux fraude |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for key, label in [
        ("client_1", "Client 1"),
        ("client_2", "Client 2"),
        ("client_3", "Client 3"),
    ]:
        c = meta["clients"][key]
        out.append(
            f"| **{label}** | {c['total']:,} | {c['normal']:,} | {c['fraud_A']:,} | {c['fraud_B']:,} | {c['fraud_C']:,} | {c['fraud_rate_pct']:.2f} % |"
        )
    tg = meta["test_global"]
    out.append(
        f"| **Test global** | {tg['total']:,} | {tg['normal']:,} | {tg['fraud_A']:,} | {tg['fraud_B']:,} | {tg['fraud_C']:,} | {tg['fraud_rate_pct']:.2f} % |\n"
    )

    out.append("### Format LaTeX\n")
    out.append("```latex")
    out.append("\\begin{table}[ht]")
    out.append("\\centering")
    out.append("\\caption{Répartition Non-IID des transactions entre les 3 clients et le jeu de test global (Sparkov).}")
    out.append("\\label{tab:noniid_split}")
    out.append("\\begin{tabular}{lrrrrrr}")
    out.append("\\hline")
    out.append("\\textbf{Partition} & \\textbf{Total} & \\textbf{Normales} & \\textbf{Fraude A} & \\textbf{Fraude B} & \\textbf{Fraude C} & \\textbf{Taux (\\%)} \\\\")
    out.append("\\hline")
    for key, label in [("client_1", "Client 1"), ("client_2", "Client 2"), ("client_3", "Client 3")]:
        c = meta["clients"][key]
        out.append(
            f"{label} & {c['total']:,} & {c['normal']:,} & {c['fraud_A']:,} & {c['fraud_B']:,} & {c['fraud_C']:,} & {c['fraud_rate_pct']:.2f} \\\\".replace(",", "\\,")
        )
    out.append("\\hline")
    out.append(
        f"Test global & {tg['total']:,} & {tg['normal']:,} & {tg['fraud_A']:,} & {tg['fraud_B']:,} & {tg['fraud_C']:,} & {tg['fraud_rate_pct']:.2f} \\\\".replace(",", "\\,")
    )
    out.append("\\hline")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("```\n")

    # ---- TABLEAU 2 : Baselines + 7 Agrégateurs FL ----
    rows_t2 = [
        ("Centralisé (borne sup.)", baselines["runs"]["centralized"]),
        ("Client 1 seul (Fraude A)", baselines["runs"]["local_client_1"]),
        ("Client 2 seul (Fraude B)", baselines["runs"]["local_client_2"]),
        ("Client 3 seul (Fraude C)", baselines["runs"]["local_client_3"]),
        ("FedAvg", aggs["runs"]["fedavg"]),
        ("FedProx (mu=0.01)", aggs["runs"]["fedprox"]),
        ("FedNova", aggs["runs"]["fednova"]),
        ("Hybride FedProx+FedNova", aggs["runs"]["hybrid"]),
        ("FedMA", aggs["runs"]["fedma"]),
        ("FedAvgM (beta=0.5)", aggs["runs"]["fedavgm"]),
        ("SCAFFOLD", aggs["runs"]["scaffold"]),
    ]

    out.append("## Tableau 2 — Comparaison des Baselines et des 7 agrégateurs FL\n")
    out.append("### Format Markdown\n")
    out.append("| Méthode | Temps (s) | PR-AUC | ROC-AUC | F1 | Recall | Rec A | Rec B | Rec C |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, r in rows_t2:
        m = r["final"]
        out.append(
            f"| {label} | {r['elapsed_sec']:.1f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['f1']:.4f} | "
            f"{m['recall']*100:.1f} % | {m['recall_A']*100:.1f} % | {m['recall_B']*100:.1f} % | {m['recall_C']*100:.1f} % |"
        )

    out.append("\n### Format LaTeX\n")
    out.append("```latex")
    out.append("\\begin{table}[ht]")
    out.append("\\centering")
    out.append("\\caption{Performances comparatives des baselines et des 7 agrégateurs FL (25 rounds, $E=[1,2,3]$).}")
    out.append("\\label{tab:aggregators}")
    out.append("\\begin{tabular}{lrrrrrrrr}")
    out.append("\\hline")
    out.append("\\textbf{Méthode} & \\textbf{Temps (s)} & \\textbf{PR-AUC} & \\textbf{ROC-AUC} & \\textbf{F1} & \\textbf{Rec (\\%)} & \\textbf{Rec A} & \\textbf{Rec B} & \\textbf{Rec C} \\\\")
    out.append("\\hline")
    for idx, (label, r) in enumerate(rows_t2):
        m = r["final"]
        if idx == 4:
            out.append("\\hline")
        out.append(
            f"{label} & {r['elapsed_sec']:.1f} & {m['pr_auc']:.4f} & {m['roc_auc']:.4f} & {m['f1']:.4f} & "
            f"{m['recall']*100:.1f} & {m['recall_A']*100:.1f} & {m['recall_B']*100:.1f} & {m['recall_C']*100:.1f} \\\\"
        )
    out.append("\\hline")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("```\n")

    # ---- TABLEAU 3 : Matrice 13 scénarios Attaques x Défenses ----
    scen_order = [
        ("clean_none", "Aucune (Sain)", "Sans défense"),
        ("label_flip__none", "Label Flipping", "Sans défense"),
        ("label_flip__clipping", "Label Flipping", "Gradient Clipping"),
        ("label_flip__krum", "Label Flipping", "Krum (k=1)"),
        ("label_flip__median", "Label Flipping", "Médiane"),
        ("backdoor__none", "Backdoor", "Sans défense"),
        ("backdoor__clipping", "Backdoor", "Gradient Clipping"),
        ("backdoor__krum", "Backdoor", "Krum (k=1)"),
        ("backdoor__median", "Backdoor", "Médiane"),
        ("model_poison__none", "Model Poisoning (a=15)", "Sans défense"),
        ("model_poison__clipping", "Model Poisoning (a=15)", "Gradient Clipping"),
        ("model_poison__krum", "Model Poisoning (a=15)", "Krum (k=1)"),
        ("model_poison__median", "Model Poisoning (a=15)", "Médiane"),
    ]

    out.append("## Tableau 3 — Matrice Attaques (3) × Défenses (3) (13 scénarios)\n")
    out.append("### Format Markdown\n")
    out.append("| Attaque | Défense | PR-AUC | ROC-AUC | F1 | Recall | Rec A | Rec B | Rec C | ASR |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for skey, alabel, dlabel in scen_order:
        m = ad["scenarios"][skey]["final"]
        asr_str = f"{m['backdoor_asr']*100:.2f} %" if "backdoor_asr" in m else "—"
        out.append(
            f"| {alabel} | {dlabel} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['f1']:.4f} | "
            f"{m['recall']*100:.1f} % | {m['recall_A']*100:.1f} % | {m['recall_B']*100:.1f} % | {m['recall_C']*100:.1f} % | {asr_str} |"
        )

    out.append("\n### Format LaTeX\n")
    out.append("```latex")
    out.append("\\begin{table}[ht]")
    out.append("\\centering")
    out.append("\\caption{Impact des 3 attaques et efficacité des 3 défenses (FedAvg, 20 rounds, Client 1 malveillant).}")
    out.append("\\label{tab:attacks_defenses}")
    out.append("\\begin{tabular}{llrrrrrrrr}")
    out.append("\\hline")
    out.append("\\textbf{Attaque} & \\textbf{Défense} & \\textbf{PR-AUC} & \\textbf{ROC-AUC} & \\textbf{F1} & \\textbf{Rec} & \\textbf{Rec A} & \\textbf{Rec B} & \\textbf{Rec C} & \\textbf{ASR} \\\\")
    out.append("\\hline")
    for idx, (skey, alabel, dlabel) in enumerate(scen_order):
        m = ad["scenarios"][skey]["final"]
        if idx in (1, 5, 9):
            out.append("\\hline")
        asr_str = f"{m['backdoor_asr']*100:.1f}\\%" if "backdoor_asr" in m else "--"
        out.append(
            f"{alabel} & {dlabel} & {m['pr_auc']:.4f} & {m['roc_auc']:.4f} & {m['f1']:.4f} & "
            f"{m['recall']*100:.1f}\\% & {m['recall_A']*100:.1f}\\% & {m['recall_B']*100:.1f}\\% & {m['recall_C']*100:.1f}\\% & {asr_str} \\\\"
        )
    out.append("\\hline")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("```\n")

    (RESULTS_DIR / "tables_recap.md").write_text("\n".join(out), encoding="utf-8")


def main():
    meta = json.loads((PROJECT_DIR / "data" / "metadata.json").read_text(encoding="utf-8"))
    baselines = json.loads((RESULTS_DIR / "baselines.json").read_text(encoding="utf-8"))
    aggs = json.loads((RESULTS_DIR / "aggregators.json").read_text(encoding="utf-8"))
    ad = json.loads((RESULTS_DIR / "attacks_defenses.json").read_text(encoding="utf-8"))

    make_fig1(baselines, aggs)
    make_fig2(baselines, aggs)
    make_fig3(aggs)
    make_fig4(ad)
    make_fig5(ad)
    make_tables_recap(meta, baselines, aggs, ad)

    print("5 figures SVG générées dans :", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.svg")):
        print(f"  - {p.name} ({p.stat().st_size:,} octets)")
    print("Tableaux récapitulatifs générés :", RESULTS_DIR / "tables_recap.md")


if __name__ == "__main__":
    main()

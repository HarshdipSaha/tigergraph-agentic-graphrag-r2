"""Render the README's demo GIF and results chart from saved answer files (no network, no model calls).

    python scripts/make_readme_assets.py --answers answers_public.jsonl --qid r2-pub-041 \
        --questions data/questions_public.jsonl --results docs/assets/results.json

The GIF replays one real answer trace step by step: plan (LLM) -> installed GSQL queries on TigerGraph ->
resolver -> compose (LLM) -> verifier -> answer, citations and certificate. Every number in it comes from the trace.
The chart plots the public-run summary in results.json (accuracy, citation recall, p95 latency per run).
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG, PANEL, BORDER = "#0d1117", "#161b22", "#30363d"
TEXT, DIM = "#e6edf3", "#8b949e"
TG, LLM, OK, WARN = "#f7941e", "#58a6ff", "#3fb950", "#d29922"
W, H = 920, 560
FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]


def _font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    for d in FONT_DIRS:
        for n in names:
            if (d / n).exists():
                return ImageFont.truetype(str(d / n), size)
    return ImageFont.load_default()


MONO = _font(["consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"], 15)
MONO_B = _font(["consolab.ttf", "DejaVuSansMono-Bold.ttf", "Menlo.ttc"], 15)
UI_B = _font(["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"], 19)
UI = _font(["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"], 14)
BIG = _font(["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"], 44)


# ------------------------------------------------------------------------------------------------ trace -> lines

def _k(n: int) -> str:
    return f"{n:,}"


def trace_lines(rec: dict) -> list[list[tuple[str, str]]]:
    """One display line per trace step: a list of (text, colour) segments."""
    lines: list[list[tuple[str, str]]] = []
    for s in rec["trace"]:
        t = s["tool"]
        if t == "catalog_cache":
            lines.append([("cache     ", DIM), ("sport + Games catalogs (read once per run)", DIM)])
        elif t in ("plan", "replan", "compose", "compose_repair", "disambiguate"):
            lines.append([(f"{t:<10}", LLM), (f"LLM {s.get('model', '')}", TEXT),
                          (f"  {_k(s.get('input_tokens', 0))} in / {_k(s.get('output_tokens', 0))} out"
                           f"  {s.get('ms', 0) / 1000:.1f} s", DIM)])
        elif s.get("tigergraph"):
            lines.append([("GSQL      ", TG), (f"{s['query']:<16}", TEXT),
                          (f"{s.get('rows', 0):>4} rows {s.get('ms', 0):>5} ms   req {str(s.get('request_id', ''))[:8]}", DIM)])
        elif t.startswith("tool:"):
            args = ", ".join(f"{k}={v}" for k, v in (s.get("args") or {}).items())
            call = f"{t[5:]}({args})"
            lines.append([("tool      ", TEXT), (call if len(call) <= 84 else call[:83] + "…", TEXT)])
        elif t == "verify":
            res = s.get("result", "")
            extra = f" +{len(s['added'])} cited" if s.get("added") else ""
            extra += f"  {', '.join((s.get('names') or []) + (s.get('numbers') or []))}" if res == "repair" else ""
            lines.append([("verify    ", OK), (f"{s.get('check', ''):<11}", TEXT),
                          (("PASS" if res == "pass" else res) + extra, OK if res in ("pass", "linked") else WARN)])
        elif t == "status_check":
            lines.append([("status    ", OK), (f"{s.get('status')}", TEXT),
                          (f"  missing: {s.get('missing_values') or 'none'}", DIM)])
        elif t == "render":
            lines.append([("render    ", OK), ("answer rendered from graph rows (no LLM)", TEXT)])
    return lines


# ------------------------------------------------------------------------------------------------ drawing

def _seg_line(d: ImageDraw.ImageDraw, x: int, y: int, segs: list[tuple]) -> None:
    """Segments are (text, colour) or (text, colour, font)."""
    for seg in segs:
        text, col, font = seg if len(seg) == 3 else (*seg, MONO)
        d.text((x, y), text, font=font, fill=col)
        x += int(d.textlength(text, font=font))


def frame(question: str, qid: str, typed: int, lines: list, shown: int, footer: list | None = None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((16, 14, W - 16, H - 14), radius=10, fill=PANEL, outline=BORDER)
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse((32 + i * 20, 28, 44 + i * 20, 40), fill=c)
    d.text((W // 2, 34), "Evidence-Ledger GraphRAG  ·  live TigerGraph Savanna", font=UI, fill=DIM, anchor="mm")
    d.text((36, 58), qid, font=MONO_B, fill=TG)
    q = question[:typed] + ("▌" if typed < len(question) else "")
    y = 80
    for ln in textwrap.wrap(q, 88)[:3]:
        d.text((36, y), ln, font=UI_B, fill=TEXT)
        y += 26
    y = max(y, 132) + 6
    d.line((36, y, W - 36, y), fill=BORDER)
    y += 10
    for segs in lines[:shown]:
        _seg_line(d, 36, y, segs)
        y += 22
    if footer:
        y += 6
        for segs in footer:
            _seg_line(d, 36, y, segs)
            y += 22
    return im


def answer_footer(rec: dict) -> list:
    out = [[("answer    ", OK, MONO_B), (f"[{rec['status']}]", OK, MONO_B)]]
    for ln in textwrap.wrap(rec["answer"] or "(abstains: not_in_corpus)", 92)[:4]:
        out.append([(ln, TEXT)])
    c = rec.get("certificate") or {}
    out.append([("cites     ", DIM), (", ".join(rec["citations"])[:84], TEXT)])
    out.append([("cert      ", DIM), (f"{c.get('evidence_set_size')}/{c.get('structural_bound')} records scanned · "
                                     f"completeness {c.get('completeness_check')}", OK),
                (f"   {_k(rec['input_tokens'] + rec['output_tokens'])} tokens · {rec['latency_ms'] / 1000:.1f} s", DIM)])
    return out


def summary_frame(summary: dict) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((16, 14, W - 16, H - 14), radius=10, fill=PANEL, outline=BORDER)
    d.text((W // 2, 62), "Public set · 50 questions · same scorer", font=UI_B, fill=TEXT, anchor="mm")
    runs = summary["runs"]
    cols = [(r, {"baseline": TEXT, "groq": LLM, "xai": TG}.get(r.get("kind"), LLM)) for r in runs]
    cw = (W - 80) // len(cols)
    for i, (r, col) in enumerate(cols):
        cx = 40 + cw * i + cw // 2
        d.text((cx, 118), r["label"], font=UI, fill=DIM, anchor="mm")
        d.text((cx, 178), f"{r['accuracy_pct']:.1f}%", font=BIG, fill=col, anchor="mm")
        d.text((cx, 226), "accuracy", font=UI, fill=DIM, anchor="mm")
        d.text((cx, 280), f"{r['cite_recall']:.3f}", font=UI_B, fill=TEXT, anchor="mm")
        d.text((cx, 304), "citation recall", font=UI, fill=DIM, anchor="mm")
        d.text((cx, 358), f"{r['p95_s']:.1f} s", font=UI_B, fill=TEXT, anchor="mm")
        d.text((cx, 382), "p95 latency", font=UI, fill=DIM, anchor="mm")
        d.text((cx, 436), str(r["system_errors"]), font=UI_B, fill=OK if r["system_errors"] == 0 else WARN, anchor="mm")
        d.text((cx, 460), "system errors", font=UI, fill=DIM, anchor="mm")
    d.text((W // 2, 512), "plan → GSQL on TigerGraph → resolver → compose → verify → one repair round",
           font=UI, fill=DIM, anchor="mm")
    return im


def make_gif(rec: dict, question: str, summary: dict, out: Path) -> None:
    lines = trace_lines(rec)
    frames, durs = [], []
    step = max(1, len(question) // 14)
    for t in list(range(0, len(question), step)) + [len(question)]:
        frames.append(frame(question, rec["qid"], t, lines, 0))
        durs.append(60)
    durs[-1] = 700
    for n in range(1, len(lines) + 1):
        frames.append(frame(question, rec["qid"], len(question), lines, n))
        durs.append(650)
    frames.append(frame(question, rec["qid"], len(question), lines, len(lines), answer_footer(rec)))
    durs.append(5200)
    frames.append(summary_frame(summary))
    durs.append(4500)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True, disposal=1)


# ------------------------------------------------------------------------------------------------ chart

def _bar_panel(ax, runs: list[dict], colours: list[str], key: str, title: str, fmt: str, lim: tuple[float, float]) -> None:
    import matplotlib.pyplot as plt
    vals = [r[key] for r in runs]
    ax.set_facecolor(BG)
    bars = ax.bar(range(len(runs)), [v - lim[0] for v in vals], bottom=lim[0], color=colours, width=0.62,
                  edgecolor=BG, linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (lim[1] - lim[0]) * 0.018, fmt.format(v), ha="center",
                va="bottom", color=TEXT, fontsize=10, fontweight="bold")
    ax.set_ylim(*lim)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=10)
    ax.set_xticks(range(len(runs)), [r["label"].replace(" · ", "\n") for r in runs], color=DIM, fontsize=8.5)
    ax.tick_params(axis="y", colors=DIM, labelsize=8.5)
    ax.grid(axis="y", color=BORDER, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)


def make_chart(summary: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = summary["runs"]
    kind = {"baseline": "#6e7681", "groq": "#338ced", "xai": "#e76624"}
    colours = [kind.get(r.get("kind"), "#338ced") for r in runs]
    metrics = [("accuracy_pct", "Accuracy (%)", "{:.1f}", (0, 108)),
               ("cite_recall", "Citation recall (gold documents cited)", "{:.3f}", (0, 1.08)),
               ("p95_s", "p95 latency (s) · lower is better", "{:.1f}", (0, max(r["p95_s"] for r in runs) * 1.25))]
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), facecolor=BG)
    for ax, (key, title, fmt, lim) in zip(axes, metrics):
        _bar_panel(ax, runs, colours, key, title, fmt, lim)
    fig.suptitle("Public set (50 questions): submitted run vs the verifier architecture on live TigerGraph",
                 color=TEXT, fontsize=12, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)


def make_baselines_chart(rag_metrics: Path, graphrag_metrics: Path, agentic_metrics: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rag = json.loads(rag_metrics.read_text(encoding="utf-8"))
    gr = json.loads(graphrag_metrics.read_text(encoding="utf-8"))
    ag = json.loads(agentic_metrics.read_text(encoding="utf-8"))["public"]
    runs = [
        {"label": "RAG · (top-6 chunks)", "accuracy_pct": rag["accuracy_pct"],
         "tokens": rag["tokens_per_question_avg"], "latency_s": round(rag["latency_ms_avg"] / 1000, 2)},
        {"label": "GraphRAG · (1-hop)", "accuracy_pct": gr["accuracy_pct"],
         "tokens": gr["tokens_per_question_avg"], "latency_s": round(gr["latency_ms_avg"] / 1000, 2)},
        {"label": "Agentic GraphRAG · (Evidence-Ledger)", "accuracy_pct": ag["accuracy_pct"],
         "tokens": ag["tokens_per_question_avg"], "latency_s": round(ag["latency_ms_avg"] / 1000, 2)},
    ]
    colours = ["#6e7681", "#d29922", "#3fb950"]
    metrics = [
        ("accuracy_pct", "Accuracy (%)", "{:.1f}%", (0, 112)),
        ("tokens", "Tokens per query (avg)", "{:,.0f}", (0, max(r["tokens"] for r in runs) * 1.22)),
        ("latency_s", "Avg latency (s)", "{:.2f}s", (0, max(r["latency_s"] for r in runs) * 1.22)),
    ]
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), facecolor=BG)
    for ax, (key, title, fmt, lim) in zip(axes, metrics):
        _bar_panel(ax, runs, colours, key, title, fmt, lim)
    fig.suptitle("Round 2 Public 50 (openai/gpt-oss-120b, live TigerGraph Savanna): RAG vs GraphRAG vs Agentic GraphRAG",
                 color=TEXT, fontsize=11.5, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--results", default="docs/assets/results.json")
    ap.add_argument("--out", default="docs/assets")
    ap.add_argument("--rag-metrics", default="results/baselines/rag_metrics.json")
    ap.add_argument("--graphrag-metrics", default="results/baselines/graphrag_metrics.json")
    ap.add_argument("--agentic-metrics", default="metrics.json")
    a = ap.parse_args()
    rec = next(json.loads(l) for l in open(a.answers, encoding="utf-8") if json.loads(l)["qid"] == a.qid)
    question = next(json.loads(l)["question"] for l in open(a.questions, encoding="utf-8") if json.loads(l)["qid"] == a.qid)
    summary = json.loads(Path(a.results).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    make_gif(rec, question, summary, out / "demo.gif")
    make_chart(summary, out / "results.png")
    wrote = [out / "demo.gif", out / "results.png"]
    if Path(a.rag_metrics).exists() and Path(a.graphrag_metrics).exists() and Path(a.agentic_metrics).exists():
        make_baselines_chart(Path(a.rag_metrics), Path(a.graphrag_metrics), Path(a.agentic_metrics), out / "baselines.png")
        wrote.append(out / "baselines.png")
    print("wrote", *wrote)


if __name__ == "__main__":
    main()

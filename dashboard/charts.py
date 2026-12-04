"""Figures for the benchmark and the recorded investigation trace."""
from __future__ import annotations

import math

import plotly.graph_objects as go

INK = "#173630"
MUTED = "#51645d"
COLORS = {"Planner": "#77a39a", "TigerGraph": "#006655", "Pipeline": "#879993",
          "Answer": "#a04124", "Citation": "#a36b24"}

CHART_CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}
GRAPH_CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": False}


def benchmark_chart(rows: list[dict], field: str, axis: str, suffix: str, decimals: int) -> go.Figure:
    values = [row[field] for row in rows]
    figure = go.Figure(go.Bar(
        x=values, y=[row["Pipeline"] for row in rows],
        orientation="h", width=0.48,
        marker_color=["#a4b6ac", "#62968a", "#006655"],
        text=[f"{value:,.{decimals}f}{suffix}" for value in values],
        textposition="outside", textfont={"color": INK, "size": 15},
        cliponaxis=False, hovertemplate="%{y}<br>%{text}<extra></extra>",
    ))
    figure.update_layout(
        height=248, margin={"l": 12, "r": 54, "t": 8, "b": 38},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Sans, sans-serif", "color": MUTED, "size": 13},
        xaxis={"title": axis, "range": [0, max(values) * 1.18], "gridcolor": "#dfe6dc", "zeroline": False},
        yaxis={"autorange": "reversed", "fixedrange": True},
        transition={"duration": 250, "easing": "cubic-in-out"},
    )
    return figure


def trace_graph(record: dict, *, spatial: bool = True, height: int = 365) -> go.Figure:
    """Map chronological steps and recorded citation links, with no inferred graph edges."""
    nodes = [("Question", "Planner", 0.0, 0.0, 0.0)]
    for i, step in enumerate(record.get("trace") or [], 1):
        tool = step.get("query") or step.get("tool") or "Step"
        category = "TigerGraph" if step.get("tigergraph") else ("Planner" if tool == "plan" else "Pipeline")
        nodes.append((f"{i:02d} · {tool}", category, i * 0.8, 0.43 * math.sin(i * 1.7),
                      0.50 * math.cos(i * 1.2)))
    answer = len(nodes)
    nodes.append(("Answer", "Answer", answer * 0.8, 0.0, 0.0))
    links = [(i - 1, i) for i in range(1, len(nodes))]
    citations = list(dict.fromkeys(record.get("citations") or []))
    for i, citation in enumerate(citations[:12]):
        theta = i * (2 * math.pi / max(1, min(len(citations), 12)))
        links.append((answer, len(nodes)))
        nodes.append((str(citation), "Citation", answer * 0.8 + 1.15,
                      1.15 * math.cos(theta), 1.15 * math.sin(theta)))

    xs, ys, zs = [], [], []
    for start, end in links:
        for coords, index in ((xs, 2), (ys, 3), (zs, 4)):
            coords.extend([nodes[start][index], nodes[end][index], None])

    figure = go.Figure()
    trace_type = go.Scatter3d if spatial else go.Scatter
    line_args = {"z": zs} if spatial else {}
    figure.add_trace(trace_type(
        x=xs, y=ys, **line_args, mode="lines", line={"color": "#809b92", "width": 3 if spatial else 1.5},
        hoverinfo="skip", showlegend=False,
    ))
    for category in ("Planner", "TigerGraph", "Pipeline", "Answer", "Citation"):
        selected = [node for node in nodes if node[1] == category]
        if not selected:
            continue
        labels, _, x, y, z = zip(*selected)
        figure.add_trace(trace_type(
            x=x, y=y, **({"z": z} if spatial else {}), mode="markers", text=labels,
            name=category, marker={"size": 7 if spatial else 10, "color": COLORS[category]},
            hovertemplate="%{text}<extra>" + category + "</extra>",
        ))
    figure.update_layout(
        height=height, margin={"l": 8, "r": 8, "t": 0, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Sans, sans-serif", "color": INK, "size": 12},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": 0, "yanchor": "bottom"},
        uirevision=f"{record.get('qid')}-{spatial}",
    )
    hidden_axis = {"visible": False}
    if spatial:
        figure.update_layout(scene={
            "xaxis": hidden_axis, "yaxis": hidden_axis, "zaxis": hidden_axis,
            "aspectmode": "manual", "aspectratio": {"x": 2.55, "y": 1, "z": 0.85},
            "camera": {"eye": {"x": 0.55, "y": -1.8, "z": 0.8}},
            "domain": {"y": [0.1, 1]}, "dragmode": "orbit", "bgcolor": "rgba(0,0,0,0)",
        })
    else:
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False, range=[-1.7, 1.7])
    return figure

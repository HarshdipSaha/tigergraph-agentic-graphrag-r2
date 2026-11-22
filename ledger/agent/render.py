"""Deterministic answers for structured tool results (no LLM): the graph rows are the answer.

Status comes from coverage, not from a model: `answered` when every requested slot is filled, `partial` when some
requested editions are absent from the corpus, `not_in_corpus` when nothing the question asks for exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ledger.agent.tools import ToolOutput


@dataclass
class Rendered:
    status: str
    answer: Any
    explanation: str
    citations: list[str]


def _strip(rows: list[dict], drop=("doc",)) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in drop} for r in rows]


def render(o: ToolOutput) -> Optional[Rendered]:
    fn = globals().get("_r_" + o.tool)
    return fn(o) if fn else None


def _not_found(o: ToolOutput, what: str) -> Rendered:
    probs = "; ".join(f"{p['code']}({p.get('slot') or p.get('years') or ''})" for p in o.problems)
    return Rendered("not_in_corpus", None, f"{what} Graph lookups found nothing matching [{probs}].", [])


def _r_event_results(o: ToolOutput) -> Rendered:
    d = o.data
    if o.status == "not_found":
        if d.get("event"):
            years = ", ".join(map(str, d["missing_years"]))
            return Rendered("not_in_corpus", None,
                            f"The corpus has {d['sport']} — {d['event']} ({d['season']}) for {', '.join(map(str, d['editions_in_corpus']))}, "
                            f"but no event document for {years}.", [])
        return _not_found(o, "No matching event exists in the corpus.")
    rows = _strip(d["rows"])
    label = f"{d['sport']} — {d['event']} ({d['season']})"
    fields = d["fields"]
    trend = [f for f in ("nations", "competitors") if f in fields and len(rows) > 1]
    if trend:
        f = trend[0]
        answer: Any = {"rows": [{"year": r["year"], f: r.get(f)} | {k: v for k, v in r.items() if k not in ("year", f)} for r in rows]}
        if d.get(f"max_{f}"):
            answer[f"max_year"] = d[f"max_{f}"]["year"]
            answer[f"min_year"] = d[f"min_{f}"]["year"]
        expl = (f"Read {f} for every edition of {label} in the corpus via TigerGraph series_events "
                f"({len(rows)} editions: {', '.join(str(r['year']) for r in rows)}).")
        if d.get(f"max_{f}"):
            expl += f" Most: {d[f'max_{f}']['year']} ({d[f'max_{f}'][f]}); fewest: {d[f'min_{f}']['year']} ({d[f'min_{f}'][f]})."
    elif len(rows) == 1 and len(fields) == 1 and fields[0] in ("gold", "silver", "bronze", "nations", "competitors", "venue", "date") and not d["missing_years"]:
        r = rows[0]
        answer = r.get(fields[0])
        if r.get(fields[0] + "_noc"):
            answer = f"{answer} ({r[fields[0] + '_noc']})" if isinstance(answer, str) and r[fields[0] + "_noc"] not in answer else answer
        expl = f"{label}, {r['year']}: {fields[0]} read from the event's infobox via TigerGraph series_events."
    else:
        answer = rows
        expl = f"{label}: {', '.join(fields)} for {len(rows)} edition(s) via TigerGraph series_events."
    status = "answered"
    if d["missing_years"]:
        status = "partial"
        answer = {"found": rows, "not_in_corpus": d["missing_years"]}
        expl += f" No event document in the corpus for {', '.join(map(str, d['missing_years']))}."
    if o.notes:
        expl += " " + " ".join(o.notes)
    return Rendered(status, answer, expl, o.citations)


def _r_sport_events(o: ToolOutput) -> Rendered:
    if o.status == "not_found":
        return _not_found(o, "No such sport or Games in the corpus.")
    d = o.data
    rows = _strip(d["rows"])
    if d["nation"]:
        expl = (f"Scanned all {d['events_scanned']} {d['sport']} events at the {d['games']} Games (TigerGraph "
                f"games_events) and kept those where {d['nation']} won {d['colour']}: {len(rows)}.")
    else:
        expl = f"All {d['events_scanned']} {d['sport']} events at the {d['games']} Games (TigerGraph games_events)."
    return Rendered("answered", rows, expl, o.citations)


def _r_extreme_event(o: ToolOutput) -> Rendered:
    if o.status == "not_found":
        return _not_found(o, "No events with that measure in the corpus.")
    d = o.data
    best = _strip(d["best"])
    answer: Any = best[0] if len(best) == 1 else best
    word = "most" if d["order"] == "max" else "fewest"
    expl = (f"TigerGraph extreme_event scanned {d['events_scanned']} {d['sport']} events at the {d['games']} Games; "
            f"{d['events_with_value']} have a {d['measure']} value. {word.capitalize()} {d['measure']}: "
            + "; ".join(f"{b['event']} ({b[d['measure']]})" for b in best) + ".")
    if o.notes:
        expl += " " + " ".join(o.notes)
    return Rendered("answered", answer, expl, o.citations)


def _r_medal_table(o: ToolOutput) -> Rendered:
    if o.status == "not_found":
        return _not_found(o, "No medal data for that scope in the corpus.")
    d = o.data
    unit, rows = d["unit"], d["rows"]
    key = "noc" if d["group_by"] == "nation" else "athlete"
    if d["mode"] == "top":
        slim = [{key: r[key], unit: r[unit], **({"noc": r["noc"]} if key == "athlete" else {})} for r in rows]
        answer: Any = slim[0] if len(slim) == 1 else slim
        expl = (f"Counted {d['colour']} medals by {d['group_by']} over {d['events_scanned']} events "
                f"({d['sport']}, {d['games']}) with a TigerGraph accumulator query (medal_tally). Leader: "
                + "; ".join(f"{r[key]} with {r[unit]} ({', '.join(r['events'])})" for r in rows) + ".")
    elif d["mode"] == "distinct":
        names = sorted(r[key] for r in rows)
        answer = {"count": len(names), ("nations" if key == "noc" else "athletes"): names}
        expl = (f"Distinct {d['group_by']}s with at least one {d['colour']} medal over {d['events_scanned']} events "
                f"({d['sport']}, {d['games']}), TigerGraph medal_tally.")
    else:
        answer = {"count": len(rows), "rows": [{key: r[key], unit: r[unit], "events": r["events"],
                                                **({"noc": r["noc"]} if key == "athlete" else {})} for r in rows]}
        expl = (f"{d['colour'].capitalize()} medals by {d['group_by']} over {d['events_scanned']} events "
                f"({d['sport']}, {d['games']}), TigerGraph medal_tally" + (f"; groups with at least {o.args.get('min_count') or 2}." if d["mode"] == "at_least" else "."))
    return Rendered("answered", answer, expl, o.citations)


def _r_repeat_winners(o: ToolOutput) -> Rendered:
    if o.status == "not_found":
        return _not_found(o, "No such sport in the corpus.")
    d = o.data
    rows = [{"athlete": r["athlete"], "event": r["event"], "years": r["years"]} for r in d["rows"]]
    expl = (f"TigerGraph repeat_winners grouped every {o.args.get('colour') or 'gold'} medal by athlete and event "
            f"across {d['series_scanned']} {d['sport']} event series; {len(rows)} athlete-event pairs repeat.")
    return Rendered("answered", rows, expl, o.citations)


def _r_athlete_medals(o: ToolOutput) -> Rendered:
    if o.status == "not_found":
        return _not_found(o, "The athlete is not a medallist in the corpus.")
    d = o.data
    rows = [{k: v for k, v in r.items() if k != "sport"} for r in d["rows"]]
    expl = (f"All MEDAL edges of {d['athlete']} in TigerGraph (athlete_medals): {d['medals_total']} in total; "
            f"{len(rows)} where an event infobox names {d['athlete']} as the medallist.")
    if d.get("team_medals"):
        expl += (" Also a member of medal-winning teams (not listed as individual medals): "
                 + "; ".join(f"{t['year']} {t['event']} ({t['medal']})" for t in d["team_medals"]) + ".")
    return Rendered("answered", rows, expl, o.citations)


def _r_films(o: ToolOutput) -> Rendered:
    if o.status == "not_found":
        p = o.problems[0] if o.problems else {}
        if p.get("code") == "no_film":
            where = p.get("mentioned_in") or []
            return Rendered("not_in_corpus", None,
                            f"The corpus has no article for the film {p['slot']!r}"
                            + (f"; it is only mentioned in {', '.join(where)}, without that information." if where else "."), [])
        return _not_found(o, "No matching film in the corpus.")
    rows = _strip(o.data["rows"])
    answer: Any = rows
    if len(rows) == 1 and o.args.get("limit") == 1:
        answer = rows[0]
    expl = f"Films with their own article matching the filters (TigerGraph films_by_director/films_by_title): {len(rows)}."
    if o.data.get("metric") == "gross_to_budget":
        expl += " Ratios use the infobox budget and gross in the same currency (range midpoints)."
    return Rendered("answered", answer, expl, o.citations)

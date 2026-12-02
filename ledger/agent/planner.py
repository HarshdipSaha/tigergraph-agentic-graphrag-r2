"""Planner, disambiguator and replanner: the only places the model decides what to do next.

The plan is JSON validated by a strict schema whose action space is the tool table (anyOf, one argument schema
per tool). The prompt carries the tool descriptions, a compact catalog read from TigerGraph (sports with their
seasons, Games in the corpus) and a few invented examples. No public or hidden question appears anywhere in code.
"""
from __future__ import annotations

import json
from typing import Any, Optional

S = {"type": ["string", "null"]}
I = {"type": ["integer", "null"]}
B = {"type": ["boolean", "null"]}
N = {"type": ["number", "null"]}
SEASON = {"type": ["string", "null"], "enum": ["Summer", "Winter", None]}
COLOUR = {"type": ["string", "null"], "enum": ["gold", "silver", "bronze", "any", None]}
FIELDS = {"type": ["array", "null"], "items": {"type": "string", "enum": [
    "gold", "silver", "bronze", "medallists", "nations", "competitors", "venue", "date"]}}
YEARS = {"type": ["array", "null"], "items": {"type": "integer"}}

TOOL_SPECS: dict[str, tuple[str, dict]] = {
    "event_results": ("One Olympic event across editions: winners/medallists, nations, competitors, venue, date. "
                      "Use years for one or more specific editions, year_from AND year_to for a bounded range, year_from alone only "
                      "when the range is open-ended, relative_to+direction for "
                      "'the Games held immediately after/before YEAR', or no year for every edition in the corpus. "
                      "With fields nations/competitors over several editions it also returns the editions with the "
                      "most and the fewest, so no other tool is needed for trends. fields nations = the NUMBER of "
                      "competing nations; set with_nations true to get the country of each medallist. Needs one "
                      "event; for several or all events of a sport use sport_events.",
                      {"sport": S, "event": S, "season": SEASON, "years": YEARS, "year_from": I, "year_to": I,
                       "relative_to": I, "direction": {"type": ["string", "null"], "enum": ["next", "previous", None]},
                       "fields": FIELDS, "with_nations": B}),
    "sport_events": ("Every event of one sport at one Games, optionally only events where a nation (IOC code) won a "
                     "medal of a colour.",
                     {"sport": S, "year": I, "season": SEASON, "nation": S, "colour": COLOUR}),
    "extreme_event": ("The event with the most or fewest nations or competitors within one sport at one Games.",
                      {"sport": S, "year": I, "season": SEASON,
                       "measure": {"type": "string", "enum": ["nations", "competitors"]},
                       "order": {"type": "string", "enum": ["max", "min"]}}),
    "medal_table": ("Count medals (by event) at one Games, optionally within one sport, grouped by nation or by "
                    "athlete. output: top (leader with count), ranking (all groups), distinct (which groups won any), "
                    "at_least (groups with >= min_count).",
                    {"sport": S, "year": I, "season": SEASON, "colour": COLOUR,
                     "group_by": {"type": "string", "enum": ["nation", "athlete"]},
                     "output": {"type": "string", "enum": ["top", "ranking", "distinct", "at_least"]},
                     "min_count": I, "individual_only": B}),
    "repeat_winners": ("Athletes who won the same event at several Games (min_games, default 2).",
                       {"sport": S, "season": SEASON, "colour": COLOUR, "min_games": I, "individual_only": B}),
    "athlete_medals": ("Every Olympic medal of one athlete recorded in the corpus, optionally filtered.",
                       {"athlete": S, "sport": S, "year": I, "season": SEASON, "colour": COLOUR, "include_team": B}),
    "films": ("Films with their own article: filter by director, title or release year; compare budget/gross. "
              "metric+op+value filters (op lt/gt; value is a plain number, for gross_to_budget a ratio); sort+limit "
              "ranks.",
              {"director": S, "title": S, "released_before": I, "released_after": I,
               "metric": {"type": ["string", "null"], "enum": ["budget", "gross", "gross_to_budget", None]},
               "op": {"type": ["string", "null"], "enum": ["lt", "gt", None]}, "value": N,
               "sort": {"type": ["string", "null"], "enum": ["asc", "desc", None]}, "limit": I}),
    "office_terms": ("Political offices of a person (term dates, length, predecessor, successor). follow walks to "
                     "predecessors/successors in the same office (depth hops; both = one hop each way).",
                     {"person": S, "office": S,
                      "follow": {"type": ["string", "null"], "enum": ["predecessor", "successor", "both", None]},
                      "depth": I}),
    "mentions": ("Where a work or person without its own article is mentioned in other articles (e.g. filmography "
                 "lists). Use for indirect facts.",
                 {"name": S}),
    "read_text": ("Read the article text about a subject to answer why/how/what-happened questions. subject_type "
                  "event (give sport, event, year, season) or person/film (give name). query = what to look for.",
                  {"subject_type": {"type": "string", "enum": ["event", "person", "film"]}, "sport": S, "event": S,
                   "year": I, "season": SEASON, "name": S, "query": S}),
    "source_claims": ("All claims from LA 2028 source records (jury decisions, official logs, schedules, "
                      "registrations, provisional boards, feeds, blogs, emails) about one LA 2028 event and/or one "
                      "person, with authority tier, status and times. Use for any question about LA 2028 reports, "
                      "provisional or official results, schedules, venues, registrations, splits, inquiries, "
                      "nationality or credit, or anything sources disagree on. as_of = ISO date if the question asks "
                      "about a moment; demand = official when the question asks for the official/confirmed value.",
                      {"sport": S, "event": S, "year": I, "person": S, "topic": S, "as_of": S,
                       "demand": {"type": "string", "enum": ["official", "all_claims"]}}),
}


def _tool_schema(name: str, props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["tool", "args"],
            "properties": {"tool": {"type": "string", "enum": [name]},
                           "args": {"type": "object", "additionalProperties": False, "required": list(props),
                                    "properties": props}}}


PLAN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer_form", "steps"],
               "properties": {"answer_form": {"type": "string", "enum": ["rows", "sentence"]},
                              "steps": {"type": "array", "items": {"anyOf": [
                                  _tool_schema(n, p) for n, (_, p) in TOOL_SPECS.items()]}}}}

EXAMPLES = """Examples (invented, not from any test set):
Q: Which sailing class had the fewest competing nations at the 2012 Games?
{"answer_form":"rows","steps":[{"tool":"extreme_event","args":{"sport":"Sailing","year":2012,"season":"Summer","measure":"nations","order":"min"}}]}
Q: List each Games' winner of the women's pole vault from 2000 on, plus the number of nations each time.
{"answer_form":"rows","steps":[{"tool":"event_results","args":{"sport":"Athletics","event":"Women's pole vault","season":"Summer","year_from":2000,"fields":["gold","nations"]}}]}
Q: Give the men's discus champions between 1996 and 2008 and which country each represented.
{"answer_form":"rows","steps":[{"tool":"event_results","args":{"sport":"Athletics","event":"Men's discus throw","season":"Summer","year_from":1996,"year_to":2008,"fields":["gold"],"with_nations":true}}]}
Q: Which fencing events at the 2012 Games did Italy win?
{"answer_form":"rows","steps":[{"tool":"sport_events","args":{"sport":"Fencing","year":2012,"season":"Summer","nation":"ITA","colour":"gold"}}]}
Q: A swimmer won the 200 metres butterfly in 2004. Did that swimmer take it again at a later Games?
{"answer_form":"sentence","steps":[{"tool":"athlete_medals","args":{"athlete":"Jonas Brandt","sport":"Swimming","colour":"gold"}}]}
Q: Who took gold in the men's moguls at the Winter Games right after 2006?
{"answer_form":"rows","steps":[{"tool":"event_results","args":{"sport":"Freestyle skiing","event":"Men's moguls","season":"Winter","relative_to":2006,"direction":"next","fields":["gold"]}}]}
Q: Which swimmers won two or more golds at the 2008 Olympics, and how many each?
{"answer_form":"rows","steps":[{"tool":"medal_table","args":{"sport":"Swimming","year":2008,"season":"Summer","colour":"gold","group_by":"athlete","output":"at_least","min_count":2}}]}
Q: Why was the 1996 men's road race restarted?
{"answer_form":"sentence","steps":[{"tool":"read_text","args":{"subject_type":"event","sport":"Cycling","event":"Men's individual road race","year":1996,"season":"Summer","name":null,"query":"race restarted reason"}}]}
Q: According to the LA 2028 records, who was officially third in the women's 200 metres, and was any report different?
{"answer_form":"sentence","steps":[{"tool":"source_claims","args":{"sport":"Athletics","event":"Women's 200 metres","year":2028,"topic":"third place / bronze","demand":"official"}}]}"""


def plan_system(catalog: dict) -> str:
    tools = "\n".join(f"- {n}: {d}" for n, (d, _) in TOOL_SPECS.items())
    sports = "; ".join(f"{s['sport']} ({'/'.join(x[0] for x in s['seasons'])})" for s in catalog["sports"])
    games = ", ".join(g["games"] for g in catalog["games"])
    return f"""You plan graph queries that answer one question about a fixed document corpus (Olympic events with
infoboxes; films; politicians and other people; fictional LA 2028 Games with source records). You do not answer
the question. You choose the fewest tool calls (usually exactly one) whose results contain the answer. The graph
does all counting, ranking and filtering; never plan to count yourself.

Tools:
{tools}

Rules:
- Fill arguments from the question. Use the sport names listed below. Write event names as the Olympics name them,
  with the gender ("Men's 400 metres hurdles", "Women's slalom", "Mixed doubles"); drop the sport from the event
  name. Convert host cities to years (e.g. a city's Games -> its year) and use IOC codes for nations.
- "won", "champion", "title", "victory" mean gold. Use colour any only when the question says medals in general.
- medal_table output: top for "which nation/athlete won the most"; distinct for "how many different nations/athletes
  won ... and which"; at_least for thresholds ("three or more"); ranking for full tables.
- If the question asks about editions that may not exist, still plan the lookup; the graph decides.
- A range with two ends ("from X to Y", "between X and Y") sets both year_from and year_to.
- answer_form rows: the tool's rows, as they are, are exactly what was asked for (a lookup, list, ranking or
  trend). answer_form sentence: the rows are only evidence and must be read to answer, as in yes/no questions,
  "did they ... again, and when", comparisons, differences or totals, or one item picked out of a longer list.
- A question about what one named athlete won or did again plans athlete_medals, not a list of all winners.
- "individual" events exclude team/relay events: set individual_only.
- athlete_medals lists the medals where the infobox names the athlete; set include_team to true only if the
  question itself says team or relay. A general "which medals" question keeps it null, and leaves sport, year,
  season and colour null unless the question states them.
- films needs director (full name) or title.
- For questions about why/how something happened, plan read_text (optionally after a lookup).
- Any question about what a document reports or claims (newsletter, blog, bulletin, headline, scoreboard, jury,
  schedule, ticket, registration, entry list, federation notice, operations log, inquiry, split, timing) or about
  provisional / official / confirmed / superseded values plans source_claims. These source documents exist only
  for the LA 2028 Games, even when the question does not say so. Never use source_claims for an earlier Games:
  there "why" questions use read_text. Add read_text only for an event article's story.
- In source_claims fill every detail the question gives: person for each named individual, sport and event, and
  as_of when it asks about a date or about something published on a date.
- Unused arguments are null.

Sports in the graph (seasons): {sports}
Games in the graph: {games}

{EXAMPLES}"""


def make_plan(llm, question: str, catalog: dict, observation: Optional[dict] = None):
    user = question if observation is None else (
        question + "\n\nYour previous plan ran into problems. Fix the arguments using these graph observations, or "
                   "keep them if the graph shows the subject really is absent:\n" + json.dumps(observation, ensure_ascii=False))
    return llm.json(plan_system(catalog), user, PLAN_SCHEMA, "plan", max_tokens=1200)


DISAMBIG_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["choice"],
                   "properties": {"choice": {"type": ["integer", "null"]}}}


def disambiguate(ctx, slot: str, value: str, options: list[str]) -> Optional[int]:
    if len(options) == 1:
        return 0
    numbered = "\n".join(f"{i}: {o}" for i, o in enumerate(options))
    system = ("Pick which graph entity the question refers to. Reply with the option number, or null if none of the "
              "options is what the question asks about.")
    user = f"Question: {ctx.question}\nThe planner wrote {slot} = {value!r}. Options:\n{numbered}"
    r = ctx.llm.json(system, user, DISAMBIG_SCHEMA, "choice", max_tokens=300)
    ctx.record_llm("disambiguate", r)
    c = r.data.get("choice")
    return c if isinstance(c, int) and 0 <= c < len(options) else None

"""Typed records produced by the corpus parsers. These are the rows the loader writes to TigerGraph."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str
    url: Optional[str] = None
    approx_tokens: int = 0
    synthetic: bool = False


@dataclass(frozen=True)
class Medal:
    colour: str          # gold | silver | bronze
    slot: int            # 1 for gold/silver/bronze, 2 for bronze2/gold2, 3 for silver3
    athlete: str         # a person, or a team/nation name for tournaments
    noc: str             # NOC code as written in the infobox ("" when absent)
    team: bool = False   # True when this medal belongs to a team entry
    members_raw: str = ""  # the unsplit infobox value for team entries


@dataclass(frozen=True)
class ResultRow:
    rank: str            # "1", "2", ..., or a flag such as "DSQ"
    athlete: str
    noc: str
    mark: str
    flag: str = ""       # DSQ / DNF / DNS / DQ when the rank column carries a flag


@dataclass
class Event:
    doc_id: str
    title: str
    sport: str
    event_name: str
    year: int
    season: str
    venue: str = ""
    date_text: str = ""
    competitors: Optional[int] = None
    competitors_raw: str = ""
    nations: Optional[int] = None
    prev_year: Optional[int] = None
    next_year: Optional[int] = None
    is_team: bool = False
    kind: str = "event"  # event | tournament
    synthetic: bool = False
    medals: list[Medal] = field(default_factory=list)
    results: list[ResultRow] = field(default_factory=list)

    @property
    def games(self) -> str:
        return f"{self.year} {self.season}"

    @property
    def series_key(self) -> str:
        return f"{self.sport.lower()}|{self.event_name.lower()}|{self.season}"


@dataclass(frozen=True)
class Money:
    low: float
    high: float
    currency: str        # USD, INR, GBP, EUR, JPY, ... or "" when unknown
    raw: str

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2


@dataclass
class Film:
    doc_id: str
    title: str
    year: Optional[int]
    directors: list[str]
    budget: Optional[Money] = None
    gross: Optional[Money] = None

    @property
    def gross_to_budget(self) -> Optional[float]:
        if self.budget and self.gross and self.budget.currency == self.gross.currency and self.budget.mid > 0:
            return self.gross.mid / self.budget.mid
        return None


@dataclass
class OfficeTerm:
    term_id: str
    person: str
    person_doc: str
    office: str          # normalised office title, e.g. "Governor of Maine"
    office_raw: str      # as written, e.g. "72nd Governor of Maine"
    index: int           # 0 = unnumbered infobox block
    start: str = ""
    end: str = ""
    start_iso: Optional[str] = None
    end_iso: Optional[str] = None
    days: Optional[int] = None
    predecessor: str = ""
    successor: str = ""
    alias: str = ""      # the article title, when it differs from the infobox name


@dataclass(frozen=True)
class Mention:
    doc_id: str
    section: str         # heading of the list, e.g. "Films directed by Ron Howard"
    item: str            # the listed title or name
    year: Optional[int]
    detail: str = ""     # parenthetical extra, e.g. another director's name


@dataclass
class SourceRecord:
    doc_id: str
    title: str
    descriptor: str      # the Source: line
    authority: int       # 1 (strongest) .. 5 (weakest)
    authority_label: str
    published_iso: str   # as written, normalised to ISO 8601 with offset
    published_epoch: int # UTC epoch seconds
    body: str


@dataclass
class Claim:
    claim_id: str
    source_doc: str
    event_docs: list[str]
    subject: str
    attribute: str
    value: Optional[str]
    population: Optional[str]
    status: str          # see claims.STATUSES
    basis: str           # measured | decided | scheduled | registered | reported | modeled | estimated | inferred | none
    authority: int
    published_epoch: int
    valid_from_epoch: Optional[int]
    refers_to_epoch: Optional[int]
    quote: str
    supersedes: list[str] = field(default_factory=list)
    derived_from: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    ordinal: int
    section: str
    text: str

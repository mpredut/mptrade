"""Specialized Multi-Source Feeds & Dynamic Crisis Lexicon Discovery (SSOT sub-module)."""
from __future__ import annotations

from functools import partial
import logging
import math
import os
import re
import urllib.parse
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from botcore import (
    lru_dict_put,
    normalize_epoch_sec,
    obj_attr,
    resolve_now_ts,
    split_csv,
)
from cachepaths import (
    CACHE_MACRO_LEXICON_FILENAME,
    cache_path,
    canonical_base_asset,
    is_kraken_tokenized_asset,
    resolve_cachedb_filepath,
)
from instrument_registry import is_equity_symbol, tracked_price_instruments
from intelligence.macro_sentiment_ssot import (
    _cfg_float,
    _cfg_int,
    _cfg_str,
)
from state_stores.macro_lexicon_collect import MacroLexiconCollectStore

logger = logging.getLogger(__name__)

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_LEXICON_FILE_CACHE: Dict[str, Tuple[tuple, Dict[str, Any]]] = {}
_LEXICON_EVAL_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[Any, Dict[str, Any], Any], Dict[str, Tuple[str, ...]]]] = {}

_NOISE_LEXICON_PHRASES: frozenset[str] = frozenset({
    "more than", "first time", "yahoo finance", "financial times", "new york",
    "york times", "wall street", "street journal", "jerusalem post", "military times",
    "associated press", "was heartbroken", "leave everything", "united states",
    "middle east", "according pentagon", "pentagon estimate", "cuba wins",
    "shocks however", "profit thanks", "thanks gold", "insane plan", "focus live",
    "doordash strikes", "billion deal", "rival instacart", "grocery delivery",
    "gillibrand presses", "civilian schools", "hacked emergency", "shock emergency",
    "emergency sanction", "supply shock", "warfare cyber", "bank collapse",
    "naval cruise", "houthi cruise", "fuel tanker", "tanker crash",
})

_NON_CRISIS_STRIKE_CONTEXT_WORDS: frozenset[str] = frozenset({
    "deal", "deals", "agreement", "partnership", "pact", "contract", "bargain",
    "bet", "chord", "balance", "gold", "rich", "pose", "lightning",
    "protest", "protests", "union", "unions", "workers", "rail", "transit",
})

_NON_CRISIS_ATTACK_CONTEXT_WORDS: frozenset[str] = frozenset({
    "allegedly", "alligator", "alligators", "animal", "animals", "arrest", "arrested",
    "baseball", "bat", "bear", "bears", "boy", "burglary", "charged", "cougar", "cougars",
    "dog", "dogs", "grizzly", "heart", "lion", "lions", "mugger", "panic", "robbery",
    "shark", "sharks", "stabbing", "suspect", "suspects", "teenager", "tiger", "tigers",
    "volunteer", "wildlife", "wolf", "wolves",
})

_PARTISAN_ELECTION_CONTEXT_WORDS: frozenset[str] = frozenset({
    "campaign", "congressional", "democrat", "democrats", "desantis", "election",
    "elections", "gop", "maga", "midterm", "midterms", "poll", "polling", "polls",
    "primary", "republican", "republicans", "vance", "voter", "voters",
})

_HUMAN_INTEREST_WAR_FILLER_WORDS: frozenset[str] = frozenset({
    "academic", "alaska", "alaskan", "alaskans", "appreciation", "assistance",
    "asu", "bags", "bills", "bird", "birds", "broadcasting", "cabin", "cabins",
    "cambodia", "cameroon", "cameroonian", "centcom", "children", "concentration",
    "consortium", "counterpunch",
    "cruise", "cruises", "decider", "declassified", "disabled", "disney", "drama",
    "dreading", "education", "episode", "episodes", "explained", "finale", "forever",
    "french", "fries", "greenland", "hbo", "heating", "hitler", "holocaust", "hulu",
    "journalist", "journalists", "liberators", "memorial", "mosquito", "mosquitoes",
    "mosquitos", "museum", "myanmar", "mystery", "nazi", "nazis", "netflix",
    "nuremberg", "orphan", "orphans", "pack", "packing", "passengers", "podcast",
    "podcasts", "premiere", "recap", "refugee", "refugees", "residents", "retirees",
    "retirement", "review", "rsf", "school", "schools", "seafarer", "seafarers",
    "season", "social", "streets", "students", "sudan", "sudanese", "tourist",
    "tourists", "trailer", "tunnels", "vacation", "vatican", "veteran", "veterans",
    "vulture", "wwi", "wwii",
})

_COMMERCIAL_METAPHOR_WAR_WORDS: frozenset[str] = frozenset({
    "attrition", "bidding", "browser", "buildout", "burger", "burgers",
    "console", "coupon", "coupons", "culture", "discount", "discounts",
    "food", "gallon", "mcdonald", "mcdonalds", "menu", "menus", "pump",
    "streaming", "talent", "turf",
})

_SPORTS_CONTEXT_WORDS: frozenset[str] = frozenset({
    "basketball", "championship", "coach", "cricket", "fifa", "football",
    "goalkeeper", "golf", "hockey", "laliga", "liv", "mlb", "nba", "nfl", "nhl",
    "pga", "playoff", "playoffs", "premier", "rugby", "soccer", "stadium",
    "striker", "tenerife", "tennis", "tournament", "uefa",
})

_KINETIC_OR_MACRO_WAR_CONTEXT_WORDS: frozenset[str] = frozenset({
    "airstrike", "airstrikes", "attack", "attacks", "blockade", "bomb", "bombing",
    "casualties", "ceasefire", "crude", "drone", "drones", "embargo", "escalation",
    "explosion", "explosions", "hormuz", "idf", "invasion", "missile", "missiles",
    "military", "nuclear", "oil", "pentagon", "retaliation", "sanction", "sanctions",
    "strike", "strikes", "tanker", "tehran", "troops", "warhead", "warship",
})

_SINGLE_STOCK_EARNINGS_CONTEXT_WORDS: frozenset[str] = frozenset({
    "apparel", "earnings", "eps", "guidance", "merchandise", "pinterest",
    "quarterly", "retailer", "revenue", "shopify", "subscriber", "subscribers",
})

_BROAD_MARKET_INDEX_CONTEXT_WORDS: frozenset[str] = frozenset({
    "bitcoin", "crypto", "dax", "dow", "equities", "ftse", "futures",
    "index", "indices", "market", "markets", "nasdaq", "nikkei", "sp500", "stocks",
    "treasury",
})

_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset({
    "at_campaign", "at_medium", "mod", "oc", "rss", "traffic_source",
    "utm_campaign", "utm_content", "utm_medium", "utm_source", "utm_term",
})


def canonical_article_url(url: Any) -> str:
    """Normalize an article URL by stripping RSS tracking query parameters and trailing slashes."""
    if not isinstance(url, str) or not url.strip():
        return ""
    raw = url.strip()
    try:
        parsed = urllib.parse.urlsplit(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw.rstrip("/")
        kept_q = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            if k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        clean_path = parsed.path.rstrip("/") or "/"
        return urllib.parse.urlunsplit((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            clean_path,
            urllib.parse.urlencode(kept_q),
            "",
        ))
    except Exception:
        return raw.rstrip("/")


_STEM_EXACT_PREFIX_WHITELIST: Dict[str, frozenset[str]] = {
    "ban": frozenset({"ban", "bans", "banned", "banning"}),
    "freeze": frozenset({"freeze", "freezes", "freezing", "frozen"}),
    "war": frozenset({
        "war", "wars", "warfare", "wartime", "warship", "warships",
        "warhead", "warheads", "warplane", "warplanes", "warzone", "warring",
    }),
    "hack": frozenset({"hack", "hacks", "hacked", "hacker", "hackers", "hacking"}),
    "halt": frozenset({"halt", "halts", "halted", "halting"}),
    "strike": frozenset({"strike", "strikes", "striking"}),
}


_SEED_SETS_CACHE: Dict[str, Tuple[Any, Set[str]]] = {}


def _get_cached_seed_set(cache_key: str, option: str) -> Set[str]:
    raw = _cfg_str("lexicon_seed", option)
    cached = _SEED_SETS_CACHE.get(cache_key)
    if cached is not None and cached[0] == raw:
        return cached[1]
    res = set(split_csv(raw, lower=True))
    _SEED_SETS_CACHE[cache_key] = (raw, res)
    return res


_get_stopwords_set = partial(_get_cached_seed_set, "stopwords", "stopwords")
_get_crisis_stems_set = partial(_get_cached_seed_set, "crisis_stems", "crisis_context_stems")


def _get_seed_terms_set() -> Set[str]:
    raw_h = _cfg_str("lexicon_seed", "high_severity_terms")
    raw_a = _cfg_str("lexicon_seed", "acute_shock_phrases")
    key_sig = (raw_h, raw_a)
    cached = _SEED_SETS_CACHE.get("seed_terms")
    if cached is not None and cached[0] == key_sig:
        return cached[1]
    res = set(split_csv(raw_h, lower=True)) | set(split_csv(raw_a, lower=True))
    _SEED_SETS_CACHE["seed_terms"] = (key_sig, res)
    return res


def _token_matches_crisis_stem(tok: str, crisis_stems: Set[str]) -> bool:
    """Return True if ``tok`` is a genuine derivative of a configured crisis stem (avoiding substring false positives)."""
    w = (tok or "").strip().lower()
    if len(w) < 3:
        return False
    return any(
        (w in allowed if (allowed := _STEM_EXACT_PREFIX_WHITELIST.get(stem)) is not None else w.startswith(stem))
        for stem in crisis_stems
    )


_NON_CRISIS_DYNAMIC_BIGRAM_WORDS: frozenset[str] = frozenset({
    "acknowledge", "acknowledges", "active", "activity", "adds", "admit", "admits",
    "adverse", "affecting", "ahead", "airfares", "alert", "alerts", "allegedly",
    "already", "amid", "answered", "app", "apparently", "appears", "apps",
    "arrested", "article", "articles", "baseball", "bat", "belgium", "below",
    "bernie", "bill", "blame", "blamed", "blames", "blaming", "bondi", "boy", "brake",
    "breaking", "briefing", "brooklyn", "building", "bus", "calls", "car", "carried", "carries",
    "cascade", "caused", "ceasefire", "chip", "commentary", "concede",
    "concedes", "concern", "concerns", "conduct", "conducted", "conducts", "continue", "continued",
    "continues", "contagion", "cost", "costs", "county", "criticize", "criticized", "criticizes",
    "damaged", "deadly", "debunked", "deepening", "defend", "defended", "defends", "defensive", "digested", "discourse",
    "discount", "discounts", "downscale", "efforts", "eight", "elevate", "elevated", "elevates",
    "end", "error", "essay", "essays", "eve", "evident", "exceptionally", "exists", "expert",
    "experts", "expiration", "explained", "exposes", "faces", "facing",
    "fallout", "false", "fare", "features", "five", "fleet", "florida", "follow", "followed", "following", "follows",
    "forced", "four", "freeway", "fresh", "functioning", "funding", "general", "golf", "harward", "headlines", "heighten",
    "highlight", "highlights", "highway", "history", "horrific", "household", "households", "humanitarian", "hurt", "identified", "ignites", "intel",
    "institute", "interchange", "intercepted", "introduces", "investigation", "involvement", "island", "jet", "join",
    "keyword", "kills", "kinetic", "landing", "later", "latest", "leadership", "likely", "limited", "lingering", "links",
    "liquidation", "liquidations", "liv", "localized", "long", "loser",
    "losers", "losses", "macro", "massive", "media", "members", "michigan", "midterm", "midterms",
    "mobile", "moderate", "monroe", "mounting", "mutual", "narrative", "nine", "non", "normal",
    "noting", "nyc", "official", "officials", "old", "one", "ongoing", "orderly", "outlook", "overturned", "overturns",
    "partial", "peacefully", "persistent", "physical", "plane", "plant", "playbook", "played", "plunge",
    "plunged", "plunges", "plunging", "political", "poses", "position", "possible", "post", "posture",
    "potential", "prices", "processed", "progress", "prolongation", "pursues",
    "qeshm", "questions", "rather", "readiness", "recent", "record", "reflect",
    "reflected", "reflects", "related", "remain", "remained", "remaining", "remains", "removal", "renewed", "reported", "reportedly", "represent",
    "researchers", "reshapes", "resign", "resigned", "resigns", "retaining", "rhetoric", "rhetorical", "risk", "risks", "road",
    "role", "rout", "routine", "ryanair", "say", "schedule", "scheduled", "scrutiny", "secondary",
    "selloff", "seven", "short", "showdown", "six", "sizing", "soaring", "somalia",
    "south", "stocks", "story", "strategy", "striker", "study", "sudden", "surging", "surprise", "suspected",
    "sustain", "sustained", "sustaining", "sustains", "sweden", "systemic", "tactical", "targets",
    "tech", "techspot", "ten", "tenerife", "tension", "tensions", "three", "timeline", "trace",
    "traced", "train", "trains", "truck", "trump", "two", "uganda",
    "unabsorbed", "unanticipated", "uncertainty", "underscore", "underscores", "unpriced", "veto",
    "victim", "victims", "vietnam", "volatility", "volunteer", "vow", "vowed", "vows", "wave", "waves", "widespread",
    "withdrawing", "workers", "worse", "wrap",
})


_TOKEN_RUN_RE = re.compile(r"[a-z]+|[^\s\w]+|\d+")
_ALPHA_WORD_2_RE = re.compile(r"[a-zA-Z]{2,}")
_ALPHA_WORD_3_RE = re.compile(r"[a-zA-Z]{3,}")
_ALNUM_WORD_2_RE = re.compile(r"[a-z0-9]{2,}")
_PUBLISHER_SUFFIX_RE = re.compile(r"\s+[-|]\s+((?:(?!\s+[-|]\s+)[^|\u2013\u2014])+)$")


def _collapse_lower_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _alpha_word_set_3(text: str) -> Set[str]:
    return set(_ALPHA_WORD_3_RE.findall(text))


def _extract_contiguous_token_runs(text: str, stopwords: Set[str]) -> List[List[str]]:
    """Split ``text`` into contiguous runs of >=3-char non-stopword/non-noise alphabetic tokens."""
    eq_kws = set(split_csv(_cfg_str("feeds", "equity_entity_keywords"), lower=True))
    runs: List[List[str]] = []
    cur: List[str] = []
    for raw_tok in _TOKEN_RUN_RE.findall((text or "").lower()):
        if (
            raw_tok.isalpha()
            and len(raw_tok) >= 3
            and raw_tok not in stopwords
            and raw_tok not in _NON_CRISIS_DYNAMIC_BIGRAM_WORDS
            and raw_tok not in eq_kws
        ):
            cur.append(raw_tok)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _is_noise_dynamic_keyword(term: Any, stopwords: Optional[Set[str]] = None) -> bool:
    """Return True if ``term`` is a generic stopword/publisher/lifestyle phrase that must not trigger [HIGH-SEV]."""
    if not isinstance(term, str):
        return True
    t = _collapse_lower_ws(term)
    sw = stopwords if stopwords is not None else _get_stopwords_set()
    if len(t) < 4 or t in _NOISE_LEXICON_PHRASES or t in sw:
        return True
    eq_kws = set(split_csv(_cfg_str("feeds", "equity_entity_keywords"), lower=True))
    words = _ALPHA_WORD_2_RE.findall(t)
    return not words or any(
        w in sw or w in _NON_CRISIS_DYNAMIC_BIGRAM_WORDS or w in eq_kws for w in words
    )


def _is_excluded_non_crisis_attack_keyword(
    kw_clean: str,
    text_words: Set[str],
    crisis_stems: Set[str],
) -> bool:
    """Return True if a keyword appears solely in a non-crisis local crime, partisan election, commercial metaphor, sports, or single-stock earnings context."""
    kw_words = _alpha_word_set_3((kw_clean or "").lower())
    combined_words = text_words | kw_words
    kinetic_only = _KINETIC_OR_MACRO_WAR_CONTEXT_WORDS - {
        "crude", "oil", "ceasefire", "escalation", "hormuz", "tehran", "pentagon", "idf", "military", "nuclear",
    }
    if (combined_words & _COMMERCIAL_METAPHOR_WAR_WORDS) and not (text_words & (kinetic_only - kw_words)):
        if kw_words and (kw_words & {"war", "wars"}):
            return True
    if kw_words and kw_words <= {"war", "wars"} and "fog" in text_words and not (text_words & (kinetic_only - kw_words)):
        return True
    if (combined_words & _SPORTS_CONTEXT_WORDS) and not (text_words & (kinetic_only - kw_words)):
        return True
    if (text_words & {"highway", "freeway", "interchange", "motorway"}) and not (
        text_words & {"missile", "missiles", "drone", "drones", "airstrike", "airstrikes", "troops", "nuclear", "hormuz"}
    ):
        return True
    if (combined_words & _NON_CRISIS_STRIKE_CONTEXT_WORDS) and kw_words and kw_words <= {"strike", "strikes"} and not (text_words & (kinetic_only - {"strike", "strikes"})):
        return True
    if kw_words and kw_words <= {"cruise", "naval", "missile", "missiles", "launch", "launches"}:
        if (
            combined_words
            & {
                "scheduled", "schedule", "test", "tests", "testing", "exercise",
                "exercises", "drill", "drills", "fort", "wingate", "environmental",
                "observatory", "geophysical", "nasa",
            }
        ) and not (
            combined_words
            & (
                _MAJOR_GEOPOLITICAL_THEATER_WORDS - {"chinese"}
                if "algeria" in combined_words
                else _MAJOR_GEOPOLITICAL_THEATER_WORDS
            )
        ):
            return True
        if (
            combined_words
            & {
                "construction", "satellite", "order", "orders", "procurement",
                "mbda", "contract", "contracts", "records", "uncover", "secretly",
                "bolstered", "arsenal",
            }
        ) and not (
            combined_words
            & {
                "launch", "launches", "launched", "strike", "strikes", "struck",
                "attack", "attacks", "fire", "fired", "barrage", "intercept", "intercepted",
            }
        ):
            return True
    if kw_words and kw_words <= {"invasion", "war", "wars"}:
        if (
            (combined_words & {"anniversary", "extinguished", "hitler", "holocaust", "kuwait", "memorial", "museum", "nazi", "nazis", "nuremberg", "wwi", "wwii"})
            or ("years" in combined_words and "since" in combined_words)
            or ("crimes" in combined_words and bool(combined_words & {"icc", "judge", "prosecutor", "tribunal", "court"}))
        ) and not (
            combined_words
            & {
                "launch", "launches", "launched", "airstrike", "airstrikes",
                "missile", "missiles", "drone", "drones", "troops", "breaking",
            }
        ):
            return True
    if kw_words and kw_words <= {"gas", "pipeline", "pipelines", "oil"}:
        if (
            combined_words & {"awards", "awarded", "commissioning", "contract", "contracts", "engineering"}
        ) and not (
            combined_words
            & (
                _BROAD_MARKET_INDEX_CONTEXT_WORDS
                | {
                    "cut", "cuts", "halt", "halts", "sabotage", "leak", "explosion",
                    "attack", "attacks", "sanction", "sanctions", "embargo",
                    "disruption", "shortage", "crisis",
                }
            )
        ):
            return True
    if kw_words and kw_words <= {"nuclear"}:
        if (
            combined_words
            & {
                "regulatory", "framework", "inspection", "inspections",
                "inspector", "inspectors", "stakes", "stake", "urenco", "rwe",
            }
        ) and not (
            combined_words
            & {
                "weapon", "weapons", "warhead", "warheads", "missile", "missiles",
                "enrichment", "strike", "strikes", "attack", "attacks",
                "meltdown", "leak", "explosion", "evacuate", "evacuation",
                "emergency", "crisis", "threat", "threatens", "warn", "warns",
                "violation", "breach", "block", "blocks", "blocked", "expel", "expels", "expelled",
            }
        ):
            return True
        if (
            combined_words & {"exercise", "exercises", "drill", "drills", "readiness", "fema"}
        ) and not (
            combined_words
            & (
                _MAJOR_GEOPOLITICAL_THEATER_WORDS
                | {
                    "weapon", "weapons", "warhead", "warheads", "missile", "missiles",
                    "enrichment", "strike", "strikes", "attack", "attacks",
                    "meltdown", "leak", "radiation", "explosion", "evacuate", "evacuation",
                    "crisis", "threat", "threatens", "warn", "warns",
                }
            )
        ):
            return True
        if (
            combined_words
            & {
                "academic", "consortium", "university", "college", "campus",
                "curriculum", "degree", "scholarship", "collaborates", "faculty",
                "error", "mistake", "mistakenly", "false", "drill", "drills",
                "environmental", "county", "michigan", "loan", "loans", "grant",
                "grants", "boost", "boosts", "expand", "expands", "grid",
                "electricity", "utility", "utilities", "clinton", "department",
            }
        ) and not (
            combined_words
            & (
                _MAJOR_GEOPOLITICAL_THEATER_WORDS
                | {
                    "weapon", "weapons", "warhead", "warheads", "missile", "missiles",
                    "enrichment", "strike", "strikes", "attack", "attacks",
                    "meltdown", "leak", "radiation", "explosion", "evacuate", "evacuation",
                    "emergency", "crisis", "threat", "threatens", "warn", "warns",
                }
            )
        ):
            return True
    if kw_words and kw_words <= {"trade", "war", "wars"}:
        if (
            combined_words
            & {
                "budget", "unveils", "unveil", "forecast", "forecasts", "cushion",
                "reshapes", "production", "stellantis", "jeep",
            }
        ) and not (
            combined_words
            & (
                _BROAD_MARKET_INDEX_CONTEXT_WORDS
                | {
                    "tariff", "tariffs", "retaliate", "retaliates", "retaliation",
                    "escalate", "escalates", "escalation", "impose", "imposed", "imposes",
                    "hike", "hikes", "slaps", "ban", "bans", "embargo", "plunge",
                    "plunges", "crash", "selloff", "rout",
                }
            )
        ):
            return True
    if kw_words and kw_words <= {"bank", "banks", "collapse", "collapses", "crisis"}:
        if (
            combined_words
            & {
                "paraguay", "paraguayan", "pena", "ueno", "resigns", "resigned",
                "resignation", "impeach", "impeached", "impeachment", "removal",
            }
        ) and not (
            combined_words & {"fed", "fdic", "ecb", "treasury", "wall", "street", "contagion", "systemic"}
        ):
            return True
    war_cost_context = bool(combined_words & {"cost", "costs", "bill", "household", "households"})
    war_weapons_essay = bool(
        combined_words
        & {"gis", "decide", "decides", "records", "uncover", "secretly", "bolstered", "arsenal", "sand"}
    )
    historical_war_context = bool(
        (combined_words & {"declassified", "greenland", "mystery", "tunnels", "vatican", "wwi", "wwii"})
        and not (combined_words & _MAJOR_GEOPOLITICAL_THEATER_WORDS)
    )
    non_kinetic_war_kws = (
        ({"strike", "strikes"} if war_cost_context else set())
        | ({"missile", "missiles"} if (war_weapons_essay or historical_war_context) else set())
        | ({"bomb", "bombs", "bombing"} if historical_war_context else set())
    )
    if kw_words and kw_words <= (
        {
            "war", "wars", "conflict", "escalation", "iran", "israel", "ukraine",
            "russia", "gaza", "middle", "east", "energy", "crisis", "nuclear",
            "hormuz", "strait", "emergency",
        }
        | non_kinetic_war_kws
    ):
        eff_kinetic = kinetic_only - non_kinetic_war_kws
        if (
            combined_words
            and combined_words <= {"war", "wars", "conflict", "russia", "ukraine", "gaza", "israel", "iran", "middle", "east"}
        ):
            return True
        if (
            "how" in combined_words
            and bool(combined_words & {"forced", "fighters"})
            and not (combined_words & ((eff_kinetic - kw_words) | _BROAD_MARKET_INDEX_CONTEXT_WORDS))
        ):
            return True
        if (
            "trump" in combined_words
            and not (
                combined_words
                & (
                    (eff_kinetic - kw_words)
                    | _BROAD_MARKET_INDEX_CONTEXT_WORDS
                    | {
                        "warn", "warns", "warning", "threat", "threatens", "threatened",
                        "destroy", "ultimatum", "offensive", "security", "crude", "oil", "hormuz",
                    }
                )
            )
        ):
            return True
        if (
            combined_words
            & (
                _PARTISAN_ELECTION_CONTEXT_WORDS
                | _HUMAN_INTEREST_WAR_FILLER_WORDS
                | _SINGLE_STOCK_EARNINGS_CONTEXT_WORDS
                | {
                    "strategy", "playbook", "outlook", "parse", "parsing",
                    "before", "already", "scrutiny", "rumors", "prolongation",
                    "electric", "vehicle", "vehicles", "cost", "costs", "bill",
                    "household", "households", "funding", "schumer", "hegseth",
                    "defend", "defends", "blame", "farcical", "stopping", "exceed",
                    "briefing", "seeks", "seeking", "harward", "recalibrates",
                    "recalibrate", "expectations", "assumptions", "soufan",
                    "multilateral", "approaches", "really", "safe", "gis",
                    "decide", "decides", "airline", "airlines", "profit",
                    "profits", "traffic", "emirates", "dealmaking", "woodside",
                    "louisiana", "complicates", "records", "uncover", "secretly",
                    "bolstered", "outlast", "removed", "commander", "relieved",
                    "awarded", "contract", "contracts", "filmmaker", "newsom",
                    "deportation", "deportations", "restarting", "lieberman",
                    "sand", "cling", "diplomat", "diplomats", "spat",
                    "abolition", "disarmament", "became", "silicon", "judge", "icc", "crimes",
                }
            )
        ) and not (combined_words & ((eff_kinetic - kw_words) | _BROAD_MARKET_INDEX_CONTEXT_WORDS)):
            return True
        if (
            combined_words
            & {
                "diplomatic", "diplomacy", "peace", "resolution", "truce",
                "halt", "halts", "halted", "halting", "deescalation", "deescalate",
                "avoid", "avoids", "ease", "eases", "easing", "end", "ends", "ended", "ending",
                "talks", "negotiation", "negotiations", "proposal", "proposals", "reviewing",
                "humanity", "humanitarian", "melania", "exempt", "exempts",
                "exempted", "exempting", "exemption", "exemptions",
                *(
                    {"pass", "passage"}
                    if "free" in combined_words
                    else set()
                ),
            }
        ) and not (
            combined_words
            & (
                (kinetic_only - kw_words)
                | {
                    "collapse", "collapses", "collapsed", "fail", "fails", "failed",
                    "reject", "rejects", "rejected", "violate", "violates", "violated",
                    "resume", "resumes", "resumed", "abandon", "abandons", "abandoned",
                    "shatter", "shatters", "shattered", "threat", "threatens", "threatened",
                }
            )
        ):
            return True
    if kw_words and kw_words <= {"sanction", "sanctions", "russia", "russian", "iran", "iranian"}:
        if (
            combined_words
            & {
                "jail", "jailed", "jailing", "sailor", "prison", "sentenced",
                "convicted", "trial", "arrest", "arrested", "indicted", "court",
                "judge", "icc", "crimes", "prosecutor",
                "children", "child", "camp", "diplomat", "diplomats",
                "representative", "expels", "expel", "expelled",
            }
        ) and not (
            combined_words
            & (
                _BROAD_MARKET_INDEX_CONTEXT_WORDS
                | {
                    "impose", "imposed", "imposes", "package", "treasury", "embargo",
                    "ban", "bans", "oil", "crude", "bank", "banks",
                    "freeze", "frozen", "tariff", "tariffs", "asset", "assets",
                }
            )
        ):
            return True
    if kw_words and kw_words <= {"default", "risk", "risks", "insolvency"}:
        if (
            combined_words
            & (
                _PARTISAN_ELECTION_CONTEXT_WORDS
                | _SINGLE_STOCK_EARNINGS_CONTEXT_WORDS
                | {
                    "democratic", "sweep", "rout", "spacex", "spcx", "musk", "elon",
                    "tesla", "nvda", "nvidia", "rgnt", "regentis", "student", "mortgage",
                }
            )
        ) and not (combined_words & {"sovereign", "treasury", "government", "ceiling", "bank", "banks", "exchange"}):
            return True
    if kw_words and kw_words <= {"binance", "crypto", "exchange", "hack", "hacks", "hacked", "hacker", "hackers"}:
        if (
            combined_words
            & {"denies", "denied", "probe", "fbi", "indicted", "sentenced", "trial", "provocation", "trite"}
        ) and not (
            combined_words & {"drained", "stolen", "exploited", "halted", "suspended", "withdrawals", "breach"}
        ):
            return True
    if "stock" in kw_words and any(w.startswith("plung") for w in kw_words):
        if (combined_words & _SINGLE_STOCK_EARNINGS_CONTEXT_WORDS) and not (combined_words & _BROAD_MARKET_INDEX_CONTEXT_WORDS):
            return True
    if not (combined_words & _NON_CRISIS_ATTACK_CONTEXT_WORDS):
        return False
    other_stems = crisis_stems - {"attack", "kill"}
    if any(_token_matches_crisis_stem(w, other_stems) for w in kw_words):
        return False
    if text_words and any(_token_matches_crisis_stem(w, other_stems) for w in text_words):
        return False
    return any(w.startswith("attack") for w in kw_words)


_EDITORIAL_CLICKBAIT_SUBSTRINGS: Tuple[str, ...] = (
    "stocks to buy",
    "stocks to watch",
    "best stocks to",
    "top stocks to",
    "value trap",
    "is it a bargain",
    "may be a bargain",
    "is it a buy?",
    "time to buy?",
    "running out of gas",
    "biggest stock losers",
    "biggest stock winners",
    "good bets in",
    "best bets for",
    "millionaire-maker",
    "retire a millionaire",
    "help you retire",
    "in net etf selling",
    "in net etf buying",
    "reasons to be optimistic",
    "better buy",
    "just delivered fantastic news for",
    "investment could be worth",
    "tax-loss harvesting",
    "my adviser wants",
    "my advisor wants",
    "i have a $",
    "are part of zacks",
    "zacks analyst blog",
    "wants to be the nvidia of",
    "should you buy ",
    "names at fire-sale prices",
    "jim cramer says",
    "cramer says",
    "cheapest in a decade",
    "could steal the show",
    "is a great alternative for investors",
    "this software stock is",
    "top money news",
    "buries it in backyard",
    "big stock stories:",
    "likely to move the market in the next trading session",
    ": a guide",
    "shares to gain ",
    "what is your number?",
    "is a bet on ",
    "meet the winners of",
    "early direct deposit",
    "get your paycheck",
    "piece of retirement planning",
    "losing your hair",
    "you might have low iron",
    "your tax bill",
    "over your lifetime",
    "holiday spending plans",
    "for these shoppers",
    "the answer might surprise you",
    "is the stock market open",
    "are stock markets open",
    "are the stock markets open",
    "are banks open",
    "what's open and closed",
    "what is open and closed",
    "here's where they're investing",
    "here's where to invest",
    "says top investor",
    "one stock is overhyped",
    "is oversold, says",
    "holiday plans",
)

_EDITORIAL_CLICKBAIT_OR_ADVICE_RE = re.compile(
    r"^(?:['\u2018\"].*['\u2019\"]:\s*)?(?:i(?:['\u2019]m|['\u2019]ve|\s+have|\s+am)\s+(?:\d{2}\b|worth\b|retired\b|inheriting\b|saving\b)|we(?:['\u2019]re|['\u2019]ve|\s+have|\s+are)\s+(?:\d{2}\b|in\s+our\b|worth\b|retired\b)|my\s+(?:(?:[\d-]+-year-old|elderly|late|aging)\s+)?(?:husband|wife|spouse|partner|parents|mother|father|brother|sister|son|daughter|adviser|advisor|financial\s+adviser|financial\s+advisor))\b|^['\u2018\"]my\s+(?:life|money|savings|retirement|401\(k\)|portfolio|nest\s+egg)\b|^['\u2018\"].*['\u2019\"]:\s*(?:i(?:['\u2019]m|['\u2019]ve|\s+have|\s+am)|we(?:['\u2019]re|['\u2019]ve|\s+have|\s+are))\b|^aptopix\b|^cramer:\s|^prediction:\s|^forget\s+[a-z0-9&-]+\.\s+here['\u2019]?s\b|^why\s+[a-z0-9&-]+\s+stock\s+is\s+(?:up|down|rising|falling|climbing|dropping|soaring|sliding)\s+today\b|^best\s+[a-z0-9-]+\s+dip\s+buys\b|^best\s+(?:[a-z0-9-]+\s+){0,3}(?:personal\s+loans?|credit\s+cards?|savings?\s+accounts?|checking\s+accounts?|cd\s+rates?|mortgage\s+lenders?|auto\s+loans?|student\s+loans?|(?:home|car|life|pet)\s+insurance)\b|^these\s+\d+\s+(?:[a-z0-9&-]+\s+){0,3}stocks\b|^these\s+(?:[a-z0-9&-]+\s+){1,3}stocks\s+(?:are|could|may|might)\s+(?:shining|soaring|crushing|beating|outperforming|poised|ready|set|worth)\b|^not\s+[a-z]+\.\s+not\s+[a-z]+\.|^historically\s+(?:bullish|bearish)\s+signal\s+emerges\s+for\b|^etfs\s+(?:bought|sold)\s+\$[\d.]+\s+(?:million|billion)\s+of\b|\([a-z]{2,5}\)\s+(?:adds|buys|sells|trims|sees)\b.*\bon\s+(?:monday|tuesday|wednesday|thursday|friday|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z.]*\s+\d{1,2})\b|\(hint:\s*only\s+\d+\s+is\s+a\s+(?:buy|sell)\)|\bis\s+it\s+(?:time\s+to\s+buy|a\s+bargain\s+or\s+a\s+value\s+trap)\?|\b(?:can i buy a\s+\$?\d|can we afford\s+a\s+\$?\d|how to buy a\s+(?:new\s+|used\s+)?(?:car|home|house)\b|should i (?:stop going|put|invest|move|roll|buy|sell|keep|hold|withdraw|take|retire)\b|into an annuity\b|pushing roth conversions|we.re in our|annuity sales pitch|what politician speaks for me|worst-performing s&p 500 stock is finally seeing|a massive trade just happened in a leading|most investors are blind to|here is the [a-z0-9-]+(?:\s+strategy|\s+plan|\s+way)\s+to\s+survive|gave\s+[a-z0-9&'-]+\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days|weeks|months|years)\s+to\s+survive|(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:[a-z0-9&-]+\s+){0,3}stocks?\s+to\s+(?:buy|sell|watch|avoid)|(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+reasons?\s+to\s+(?:buy|sell|avoid|hold|own)|crypto\s+bettors\s+(?:weigh|think|bet|see|expect|predict|say|price)|alleged\s+[a-z0-9.\s'-]{1,40}\s+affair|(?:black\s+friday|cyber\s+monday|prime\s+day)\s+(?:[a-z0-9-]+\s+){0,3}deals|deals\s+(?:actually\s+)?worth\s+(?:shopping|buying)|am\s+i\s+(?:wrong|selfish|crazy|a\s+hypocrite)|for\s+my\s+(?:401\(k\)|ira|roth|retirement|portfolio))\b"
)


def _is_editorial_clickbait_or_advice_title(title_low: str) -> bool:
    """Return True if a lowercase headline matches first-person financial advice or stock-pick clickbait."""
    if not title_low:
        return False
    norm_low = title_low.replace("\u2019", "'").replace("\u2018", "'")
    return bool(
        any(p in norm_low for p in _EDITORIAL_CLICKBAIT_SUBSTRINGS)
        or _EDITORIAL_CLICKBAIT_OR_ADVICE_RE.search(norm_low)
    )


_HYPHENATED_NEGATION_RE = re.compile(r"\b(de|non|anti|post|pre|counter)-([a-z]{3,})\b")


def _normalize_hyphenated_crisis_negations(text_low: str) -> str:
    """Collapse hyphenated prefixes like 'de-escalation', 'anti-war', 'post-war' into single tokens so they do not false-match 'escalation' or 'war'."""
    return _HYPHENATED_NEGATION_RE.sub(r"\1\2", text_low) if (text_low and "-" in text_low) else text_low


def _normalize_non_clickbait_headline(title: Any) -> Optional[Tuple[str, Set[str]]]:
    """Return ``(norm_title_low, title_words)`` when ``title`` is non-clickbait, else ``None``."""
    title_low = _strip_headline_publisher_suffix(title).lower() if isinstance(title, str) and title.strip() else ""
    if _is_editorial_clickbait_or_advice_title(title_low):
        return None
    norm_low = _normalize_hyphenated_crisis_negations(title_low)
    return norm_low, (_alpha_word_set_3(norm_low) if norm_low else set())


def filter_valid_severity_keywords(
    raw_keywords: Any,
    *,
    title: Optional[str] = None,
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> Tuple[str, ...]:
    """Filter a headline's matched keywords, stripping generic stopword/publisher noise while keeping seed terms."""
    norm_pair = _normalize_non_clickbait_headline(title)
    if norm_pair is None:
        return ()
    norm_title_low, title_words = norm_pair
    seed_set, crisis_stems, sw = _get_seed_terms_set(), _get_crisis_stems_set(), _get_stopwords_set()
    dyn_acute_set = set(load_dynamic_lexicon(cache_dir=cache_dir, now_ts=now_ts).get("acute_shock_phrases", ()))
    out: List[str] = []
    if isinstance(raw_keywords, (list, tuple)):
        for k in raw_keywords:
            if not isinstance(k, str) or not k.strip():
                continue
            k_clean = _collapse_lower_ws(k)
            if norm_title_low and not re.search(r"\b" + re.escape(k_clean) + r"\b", norm_title_low):
                continue
            if _is_excluded_non_crisis_attack_keyword(k_clean, title_words, crisis_stems):
                continue
            if (
                k_clean in seed_set
                or k_clean in dyn_acute_set
                or (
                    not _is_noise_dynamic_keyword(k_clean, sw)
                    and any(_token_matches_crisis_stem(w, crisis_stems) for w in _ALPHA_WORD_3_RE.findall(k_clean))
                )
            ):
                if k.strip() not in out:
                    out.append(k.strip())
    if not out and isinstance(title, str) and title.strip():
        for kw in match_high_severity_keywords(title, cache_dir=cache_dir, now_ts=now_ts):
            if kw not in out:
                out.append(kw)
    return tuple(out)


def _strip_headline_publisher_suffix(title: str) -> str:
    """Strip trailing ' - Publisher Name' suffix from RSS headline titles before dynamic n-gram discovery."""
    cleaned = (title or "").strip()
    while m := _PUBLISHER_SUFFIX_RE.search(cleaned):
        prefix = cleaned[: m.start()].strip()
        suffix_raw = m.group(1).strip()
        suffix_words = suffix_raw.split()
        if len(prefix) < 12 or not suffix_words:
            break
        suffix_low = suffix_raw.lower()
        is_tagline = len(suffix_words) <= 8 and any(
            t in suffix_low for t in ("breaking news", "latest news", "live updates", ".com", ".org", ".net", ".co.")
        )
        if len(suffix_words) <= 5 or is_tagline:
            cleaned = prefix
        else:
            break
    return cleaned


def _bigram_stem_signature(term: str) -> Tuple[str, ...]:
    """Return a canonical order-independent tuple of normalized stems for a lexicon phrase."""
    tokens = [_normalize_semantic_stem(w) for w in _ALPHA_WORD_3_RE.findall((term or "").lower())]
    return tuple(sorted(dict.fromkeys(t for t in tokens if t)))


def _resolve_dynamic_lexicon_context(
    cache_dir: Optional[str] = None, now_ts: Optional[float] = None
) -> Tuple[float, float, str]:
    fname = _cfg_str("cache_files", "dynamic_lexicon_file") or CACHE_MACRO_LEXICON_FILENAME
    return (
        resolve_now_ts(now_ts),
        _cfg_float("intervals", "dynamic_lexicon_ttl_sec", 259200.0),
        str(resolve_cachedb_filepath(os.path.join(cache_dir, fname) if cache_dir else cache_path(fname))),
    )


def _extract_valid_dynamic_entries(
    raw_entries: Any, now: float, ttl: float, stopwords: Set[str]
) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, ...], str], bool]:
    existing_entries: Dict[str, Dict[str, Any]] = {}
    sig_to_key: Dict[Tuple[str, ...], str] = {}
    if not isinstance(raw_entries, dict):
        return existing_entries, sig_to_key, False
    pruned = False
    raw_valid: List[Tuple[float, int, str, Dict[str, Any]]] = []
    for idx, (k, v) in enumerate(raw_entries.items()):
        if not isinstance(k, str) or not isinstance(v, dict):
            pruned = True
            continue
        k_clean = _collapse_lower_ws(k)
        if _is_noise_dynamic_keyword(k_clean, stopwords):
            pruned = True
            continue
        ts = normalize_epoch_sec(v.get("ts"), default=0.0) or 0.0
        if ts <= 0.0 or not (-60.0 <= (now - ts) <= ttl):
            pruned = True
            continue
        raw_valid.append((ts, idx, k_clean, dict(v, ts=ts)))
    raw_valid.sort(key=lambda r: (-r[0], r[1]))
    for _, _, k_clean, entry_dict in raw_valid:
        sig = _bigram_stem_signature(k_clean) or (k_clean,)
        if sig in sig_to_key:
            pruned = True
            continue
        sig_to_key[sig] = k_clean
        existing_entries[k_clean] = entry_dict
    return existing_entries, sig_to_key, pruned


def _save_and_invalidate_dynamic_lexicon(
    path: str, now: float, entries: Dict[str, Dict[str, Any]]
) -> None:
    try:
        MacroLexiconCollectStore.save_doc(path, {"updated_ts": now, "entries": entries}, indent=2)
    except Exception as exc:
        logger.debug("Could not save dynamic lexicon to %s: %s", path, exc)
    _LEXICON_FILE_CACHE.clear()
    _LEXICON_EVAL_CACHE.clear()


def load_dynamic_lexicon(cache_dir: Optional[str] = None, now_ts: Optional[float] = None) -> Dict[str, Tuple[str, ...]]:
    """Load unexpired dynamically discovered high-severity and acute-shock terms from cachedb."""
    now, ttl, path = _resolve_dynamic_lexicon_context(cache_dir, now_ts)
    empty_res: Dict[str, Tuple[str, ...]] = {
        "high_severity_terms": (),
        "acute_shock_phrases": (),
        "dynamic_severity_keywords": (),
        "dynamic_acute_shock_phrases": (),
    }
    try:
        data = MacroLexiconCollectStore.read_cached_dict(path, _LEXICON_FILE_CACHE)
        entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(entries, dict):
            return empty_res
        resolved_path = str(resolve_cachedb_filepath(path))
        file_sig = (_LEXICON_FILE_CACHE.get(resolved_path) or _LEXICON_FILE_CACHE.get(path) or (None,))[0]
        stopwords = _get_stopwords_set()
        eval_key = (resolved_path, math.trunc(now), ttl)
        cached_eval = _LEXICON_EVAL_CACHE.get(eval_key)
        if (
            cached_eval is not None
            and cached_eval[0][0] == file_sig
            and cached_eval[0][1] is data
            and cached_eval[0][2] is stopwords
        ):
            return cached_eval[1]
        valid_rows: List[Tuple[float, int, str, str]] = []
        for idx, (term, meta) in enumerate(entries.items()):
            if not isinstance(term, str) or not term.strip():
                continue
            t_clean = _collapse_lower_ws(term)
            if _is_noise_dynamic_keyword(t_clean, stopwords):
                continue
            ts = normalize_epoch_sec(meta.get("ts") if isinstance(meta, dict) else meta, default=0.0) or 0.0
            tier = str(meta.get("tier", "high")).lower() if isinstance(meta, dict) else "high"
            if ts > 0.0 and -60.0 <= (now - ts) <= ttl:
                valid_rows.append((ts, idx, t_clean, tier))
        valid_rows.sort(key=lambda r: (-r[0], r[1]))
        high_seen: Dict[str, None] = {}
        acute_seen: Dict[str, None] = {}
        high_sig_seen: Set[Tuple[str, ...]] = set()
        acute_sig_seen: Set[Tuple[str, ...]] = set()
        for _, _, t_clean, tier in valid_rows:
            sig = _bigram_stem_signature(t_clean) or (t_clean,)
            if sig not in high_sig_seen:
                high_sig_seen.add(sig)
                high_seen.setdefault(t_clean, None)
            if tier == "acute" and sig not in acute_sig_seen:
                acute_sig_seen.add(sig)
                acute_seen.setdefault(t_clean, None)
        high_tup, acute_tup = tuple(high_seen), tuple(acute_seen)
        res = {
            "high_severity_terms": high_tup,
            "acute_shock_phrases": acute_tup,
            "dynamic_severity_keywords": high_tup,
            "dynamic_acute_shock_phrases": acute_tup,
        }
        lru_dict_put(_LEXICON_EVAL_CACHE, eval_key, ((file_sig, data, stopwords), res), 32)
        return res
    except Exception as exc:
        logger.debug("Could not load dynamic lexicon from %s: %s", path, exc)
        return empty_res


def update_dynamic_lexicon(
    new_high_terms: Iterable[str],
    new_acute_terms: Iterable[str] = (),
    *,
    cache_dir: Optional[str] = None,
    source: str = "feed_discovery",
    now_ts: Optional[float] = None,
) -> Dict[str, Tuple[str, ...]]:
    """Persist newly discovered crisis terms into ``cachedb/macro_lexicon_collect.json``."""
    now, ttl, path = _resolve_dynamic_lexicon_context(cache_dir, now_ts)
    high_seq = (new_high_terms,) if isinstance(new_high_terms, str) else (new_high_terms or ())
    acute_seq = (new_acute_terms,) if isinstance(new_acute_terms, str) else (new_acute_terms or ())
    stopwords = _get_stopwords_set()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with MacroLexiconCollectStore.generation_lock(path):
        raw = MacroLexiconCollectStore.read_locked_dict(path)
        existing_entries, sig_to_key, changed = _extract_valid_dynamic_entries(
            raw.get("entries") if isinstance(raw, dict) else None, now, ttl, stopwords
        )
        for raw_t, tier_override in (
            *[(t, None) for t in high_seq],
            *[(a, "acute") for a in acute_seq],
        ):
            if isinstance(raw_t, bool) or not isinstance(raw_t, str):
                continue
            t = _collapse_lower_ws(raw_t)
            if _is_noise_dynamic_keyword(t, stopwords):
                continue
            sig = _bigram_stem_signature(t) or (t,)
            prev_key = sig_to_key.get(sig, t)
            prev_entry = existing_entries.get(prev_key, {})
            prev_tier = str(prev_entry.get("tier", "high")).lower()
            prev_ts = normalize_epoch_sec(prev_entry.get("ts"), default=0.0) or 0.0
            if tier_override:
                tier = tier_override
            elif prev_tier == "acute" and prev_ts > 0.0 and -60.0 <= (now - prev_ts) <= 3600.0:
                tier = "acute"
            else:
                tier = "high"
            if prev_key != t and prev_key in existing_entries:
                existing_entries.pop(prev_key, None)
            sig_to_key[sig] = t
            existing_entries[t] = {"ts": now, "tier": tier, "source": source}
            changed = True

        if changed:
            _save_and_invalidate_dynamic_lexicon(path, now, existing_entries)

    return load_dynamic_lexicon(cache_dir=cache_dir, now_ts=now)


def demote_dynamic_acute_terms(
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> bool:
    """Demote dynamically discovered ``acute`` terms to ``high`` once threat is not CRITICAL_SHOCK."""
    now, ttl, path = _resolve_dynamic_lexicon_context(cache_dir, now_ts)
    if not MacroLexiconCollectStore.exists_on_disk(path):
        return False
    with MacroLexiconCollectStore.generation_lock(path):
        raw = MacroLexiconCollectStore.read_locked_dict(path)
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), dict):
            return False

        cleaned_entries, _, changed = _extract_valid_dynamic_entries(
            raw["entries"], now, ttl, _get_stopwords_set()
        )
        for entry in cleaned_entries.values():
            if str(entry.get("tier", "high")).lower() == "acute":
                entry["tier"] = "high"
                changed = True

        if changed:
            _save_and_invalidate_dynamic_lexicon(path, now, cleaned_entries)
        return changed


def _get_active_lexicon_terms(
    option: str, cache_dir: Optional[str] = None, now_ts: Optional[float] = None
) -> Tuple[str, ...]:
    seed = split_csv(_cfg_str("lexicon_seed", option), lower=True)
    dyn = load_dynamic_lexicon(cache_dir=cache_dir, now_ts=now_ts).get(option, ())
    return tuple(dict.fromkeys((*seed, *dyn)))


get_active_severity_keywords = partial(_get_active_lexicon_terms, "high_severity_terms")
get_active_acute_shock_phrases = partial(_get_active_lexicon_terms, "acute_shock_phrases")


def discover_dynamic_terms_from_headlines(
    headlines: Sequence[Any],
    *,
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
    persist: bool = True,
) -> Tuple[str, ...]:
    """Extract emerging crisis bigrams/topics that surge across specialized feeds."""
    crisis_stems, stopwords = _get_crisis_stems_set(), _get_stopwords_set()
    if not crisis_stems or not headlines:
        return ()

    phrase_sources: Dict[str, Set[str]] = {}
    phrase_headlines: Dict[str, Set[str]] = {}
    phrase_counts: Dict[str, int] = {}

    phrase_has_direct_stem: Dict[str, bool] = {}
    seen_norm_titles: Set[str] = set()
    seen_canon_urls: Set[str] = set()

    for h in headlines:
        raw_title = obj_attr(h, "title", "")
        if not isinstance(raw_title, str) or not raw_title.strip():
            continue
        norm_title = _collapse_lower_ws(_strip_headline_publisher_suffix(raw_title))
        if not norm_title:
            continue
        canon_url = canonical_article_url(obj_attr(h, "url", ""))
        if norm_title in seen_norm_titles or (canon_url and canon_url in seen_canon_urls):
            continue
        seen_norm_titles.add(norm_title)
        if canon_url:
            seen_canon_urls.add(canon_url)
        word_set = _alpha_word_set_3(norm_title)
        eff_stems = set(crisis_stems)
        if word_set & _NON_CRISIS_STRIKE_CONTEXT_WORDS:
            eff_stems.discard("strike")
        if word_set & _NON_CRISIS_ATTACK_CONTEXT_WORDS:
            eff_stems.discard("attack")
        if _is_excluded_non_crisis_attack_keyword("war", word_set, crisis_stems):
            eff_stems.difference_update({"war", "escalat"})
        if _is_excluded_non_crisis_attack_keyword("missile", word_set, crisis_stems):
            eff_stems.difference_update({"missile", "launch"})
        if _is_excluded_non_crisis_attack_keyword("liquidation", word_set, crisis_stems):
            eff_stems.difference_update({"war", "strike", "attack", "liquidat", "collaps", "crash"})
        src_key = str(obj_attr(h, "source", "") or "unknown").strip().lower()
        article_key = canon_url or norm_title
        for tokens in _extract_contiguous_token_runs(norm_title, stopwords):
            if len(tokens) < 2:
                continue
            stem_flags = [_token_matches_crisis_stem(tok, eff_stems) for tok in tokens]
            if not any(stem_flags):
                continue
            for i in range(len(tokens) - 1):
                if not any(stem_flags[max(0, i - 1) : min(len(tokens), i + 3)]):
                    continue
                bigram = f"{tokens[i]} {tokens[i + 1]}"
                if _is_noise_dynamic_keyword(bigram, stopwords):
                    continue
                if stem_flags[i] or stem_flags[i + 1]:
                    phrase_has_direct_stem[bigram] = True
                seen_articles = phrase_headlines.setdefault(bigram, set())
                if article_key not in seen_articles:
                    seen_articles.add(article_key)
                    phrase_counts[bigram] = phrase_counts.get(bigram, 0) + 1
                phrase_sources.setdefault(bigram, set()).add(src_key)

    discovered = [
        phrase
        for phrase, count in phrase_counts.items()
        if len(phrase_headlines.get(phrase, set())) >= 2
        and (
            len(phrase_sources.get(phrase, set())) >= 2
            or (count >= 2 and phrase_has_direct_stem.get(phrase, False))
        )
    ]
    if persist:
        update_dynamic_lexicon(discovered, cache_dir=cache_dir, source="specialized_feed_salience", now_ts=now_ts)
    return tuple(discovered)


def record_dynamic_crisis_terms_from_assessment(
    summary: str,
    key_risks: Sequence[str] = (),
    *,
    is_acute_shock: bool = False,
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> Tuple[str, ...]:
    """Extract salient crisis phrases from AI geopolitical/sentiment assessments into dynamic lexicon."""
    crisis_stems, stopwords = _get_crisis_stems_set(), _get_stopwords_set()
    extracted: List[str] = []
    for text in (str(summary or ""), *(str(r or "") for r in (key_risks or ()))):
        for tokens in _extract_contiguous_token_runs(text, stopwords):
            for w1, w2 in zip(tokens, tokens[1:]):
                if any(_token_matches_crisis_stem(w, crisis_stems) for w in (w1, w2)):
                    bg = f"{w1} {w2}"
                    if not _is_noise_dynamic_keyword(bg, stopwords) and bg not in extracted:
                        extracted.append(bg)
    if extracted:
        update_dynamic_lexicon(
            extracted,
            new_acute_terms=extracted if is_acute_shock else (),
            cache_dir=cache_dir,
            source="llm_assessment_feedback",
            now_ts=now_ts,
        )
    return tuple(extracted)


def build_dynamic_rss_url(cache_dir: Optional[str] = None, now_ts: Optional[float] = None) -> str:
    """Dynamically construct the supplementary RSS query URL from active dynamic lexicon + config."""
    template = _cfg_str("feeds", "dynamic_search_rss_template")
    max_terms = max(4, _cfg_int("feeds", "dynamic_search_max_terms", 16))
    dyn = load_dynamic_lexicon(cache_dir=cache_dir, now_ts=now_ts)
    candidates = (*dyn.get("acute_shock_phrases", ()), *dyn.get("high_severity_terms", ()), *get_active_severity_keywords(cache_dir=cache_dir, now_ts=now_ts))
    prioritized: List[str] = []
    seen_sigs: Set[Tuple[str, ...]] = set()
    for t in candidates:
        if not t:
            continue
        sig = _bigram_stem_signature(t) or (t,)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        prioritized.append(t)
        if len(prioritized) >= max_terms:
            break
    encoded_terms = [urllib.parse.quote_plus(f'"{t}"' if " " in t else t) for t in prioritized]
    query_str = "+OR+".join(encoded_terms) if encoded_terms else "macro"
    return template.format(query=query_str) if "{query}" in template else template


def _tracked_equity_base_tickers() -> List[str]:
    """Return deduplicated canonical base tickers for all tracked equity instruments."""
    try:
        tickers = [
            base
            for sym in tracked_price_instruments()[0]
            if is_equity_symbol(sym) and (base := canonical_base_asset(sym))
        ]
    except Exception:
        return []
    return list(dict.fromkeys(tickers))


def build_equity_tickers_rss_url() -> str:
    """Build the Yahoo Finance RSS headline feed URL for all active tracked equity tickers."""
    template = _cfg_str("feeds", "equity_tickers_rss_template")
    if not template:
        return ""
    dedup_tickers = _tracked_equity_base_tickers()
    if not dedup_tickers:
        return ""
    return template.format(tickers=",".join(dedup_tickers)) if "{tickers}" in template else template


def _headline_alnum_words_2(title: str) -> Set[str]:
    return set(_ALNUM_WORD_2_RE.findall(_strip_headline_publisher_suffix(title).lower()))


_MACRO_POLICY_CONTEXT_WORDS: frozenset[str] = frozenset({
    "boj", "central", "cpi", "deflation", "ecb", "fed", "fomc", "gdp",
    "inflation", "jobs", "macro", "opec", "payroll", "payrolls", "pce",
    "powell", "ppi", "rate", "rates", "recession", "tariff", "tariffs",
    "treasuries", "treasury", "unemployment", "yield", "yields",
})


def has_macro_policy_context(title: Any) -> bool:
    """Return True if ``title`` explicitly references broad macro/rates/inflation/tariff policy context."""
    if not isinstance(title, str) or not title.strip() or is_excluded_reference_news_item(title):
        return False
    return bool(_headline_alnum_words_2(title) & _MACRO_POLICY_CONTEXT_WORDS)


def _tracked_tokenized_equity_base_tickers() -> List[str]:
    """Return deduplicated canonical underlying base tickers for tracked 24/7 Kraken tokenized xStocks."""
    try:
        tickers = [
            base
            for sym in tracked_price_instruments()[0]
            if is_kraken_tokenized_asset(sym) and (base := canonical_base_asset(sym))
        ]
    except Exception:
        return []
    return list(dict.fromkeys(tickers))


def has_tracked_equity_entity(title: Any) -> bool:
    """Return True if ``title`` explicitly mentions any tracked equity ticker or company keyword."""
    if not isinstance(title, str) or not title.strip() or not (words := _headline_alnum_words_2(title)):
        return False
    cfg_kws = set(split_csv(_cfg_str("feeds", "equity_entity_keywords"), lower=True))
    cfg_kws.update(base.lower() for base in _tracked_equity_base_tickers())
    return bool(words & {k for k in cfg_kws if k})


def has_tracked_tokenized_equity_entity(title: Any) -> bool:
    """Return True if ``title`` mentions any tracked 24/7 crypto-scope tokenized equity (xStock) entity."""
    if not isinstance(title, str) or not title.strip() or not (words := _headline_alnum_words_2(title)):
        return False
    cfg_kws = set(split_csv(_cfg_str("feeds", "tokenized_equity_entity_keywords"), lower=True))
    cfg_kws.update(base.lower() for base in _tracked_tokenized_equity_base_tickers())
    return bool(words & {k for k in cfg_kws if k})


def has_tracked_equity_corporate_risk(title: Any) -> bool:
    """Return True if ``title`` mentions a tracked equity entity together with a corporate-risk keyword."""
    if not has_tracked_equity_entity(title) or is_excluded_reference_news_item(title):
        return False
    risk_kws = {k for k in split_csv(_cfg_str("feeds", "equity_corporate_risk_keywords"), lower=True) if k}
    return bool(_headline_alnum_words_2(title) & risk_kws)


def has_tracked_tokenized_equity_corporate_risk(title: Any) -> bool:
    """Return True if ``title`` mentions a tracked tokenized equity (xStock) entity with a corporate-risk keyword."""
    if not has_tracked_tokenized_equity_entity(title) or is_excluded_reference_news_item(title):
        return False
    risk_kws = {k for k in split_csv(_cfg_str("feeds", "equity_corporate_risk_keywords"), lower=True) if k}
    return bool(_headline_alnum_words_2(title) & risk_kws)


def get_specialized_rss_urls(cache_dir: Optional[str] = None, now_ts: Optional[float] = None) -> Tuple[str, ...]:
    """Return curated specialized editorial RSS feeds + equity ticker RSS feed + dynamically built crisis query feed."""
    dyn_url = build_dynamic_rss_url(cache_dir=cache_dir, now_ts=now_ts)
    eq_url = build_equity_tickers_rss_url()
    return tuple(
        dict.fromkeys(
            (
                *split_csv(_cfg_str("feeds", "specialized_rss_urls")),
                *([eq_url] if eq_url else []),
                *([dyn_url] if dyn_url else []),
            )
        )
    )


def is_excluded_reference_news_item(title: Any = "", source: Any = "", url: Any = "") -> bool:
    """Return True if a headline originates from a static reference/encyclopedia domain or first-person advice column."""
    title_s = str(title or "").strip()
    title_l = title_s.lower()
    url_l = str(url or "").strip().lower()
    src_l = str(source or "").strip().lower()
    if _is_editorial_clickbait_or_advice_title(title_l):
        return True
    if "stocks making the biggest moves" in title_l and not has_tracked_equity_entity(title_s):
        return True
    if url_l and ("/investingclub/" in url_l or "watch-options-action-live" in url_l or "cnbc.com/select/" in url_l):
        return True
    if ("yahoo! finance" in src_l or "feeds.finance.yahoo.com" in url_l) and title_s:
        if not has_tracked_equity_entity(title_s) and not match_high_severity_keywords(title_s):
            return True
    excluded = split_csv(_cfg_str("feeds", "excluded_reference_sources"), lower=True)
    if not excluded:
        return False
    pub_sfx = ""
    if " - " in title_s:
        pub_sfx = title_s.rsplit(" - ", 1)[-1].strip().lower()
    return any(
        ref in src_l or ref in url_l or (pub_sfx and ref in pub_sfx)
        for ref in excluded
    )


def _normalize_semantic_stem(token: str) -> str:
    """Normalize common plural/verb/inflection suffixes into a canonical stem for story deduplication."""
    t = token.lower().strip()
    for sfx, repl in (
        ("interviews", "interview"),
        ("iranian", "iran"),
        ("russian", "russia"),
        ("ukrainian", "ukraine"),
        ("israeli", "israel"),
        ("hackers", "hack"),
        ("hacked", "hack"),
        ("hacking", "hack"),
        ("attacks", "attack"),
        ("attacked", "attack"),
        ("attacking", "attack"),
        ("strikes", "strike"),
        ("striking", "strike"),
        ("sanctions", "sanction"),
        ("tariffs", "tariff"),
        ("plunges", "plunge"),
        ("plunged", "plunge"),
        ("plunging", "plunge"),
        ("collapses", "collapse"),
        ("collapsed", "collapse"),
        ("collapsing", "collapse"),
    ):
        if t == sfx:
            t = repl
            break
    else:
        if len(t) > 5 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 5 and t.endswith(("ches", "shes", "xes", "zes", "sses")):
            t = t[:-2]
        elif (len(t) > 5 and t.endswith("ing")) or (len(t) > 4 and t.endswith("ed")):
            t = t[:-3] if t.endswith("ing") else t[:-2]
            if len(t) >= 4 and t[-1] == t[-2] and t[-1] not in "lsz":
                t = t[:-1]
        elif len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "is", "us", "as", "os")):
            t = t[:-1]
    if len(t) > 4 and t.endswith("e") and not t.endswith("ee"):
        t = t[:-1]
    return t


_HEADLINE_STEMS_CACHE: Dict[str, Tuple[Any, frozenset[str]]] = {}
_HEADLINE_STEM_TOKEN_RE = re.compile(
    r"\$?(\d[\d,]*(?:\.\d+)?)\s*(?:bn|b|billion|m|mn|million|trillion|pct|%)?\b|\b(?:ai|us|uk|eu|un)\b|[a-z]{3,}"
)
_HEADLINE_DEDUP_RETAINED_STEMS: frozenset[str] = frozenset({
    "ai", "us", "uk", "eu", "un", "trillion", "billion", "million", "market",
})


def headline_content_stems(title: Any) -> Set[str]:
    """Extract normalized content stem tokens (excluding stopwords and publisher suffixes) from a headline."""
    if not isinstance(title, str) or not title.strip():
        return set()
    stopwords = _get_stopwords_set()
    cached = _HEADLINE_STEMS_CACHE.get(title)
    if cached is not None and cached[0] is stopwords:
        return set(cached[1])
    clean = _strip_headline_publisher_suffix(title).strip().lower()
    stems: Set[str] = set()
    for m in _HEADLINE_STEM_TOKEN_RE.finditer(clean):
        num_grp = m.group(1)
        if num_grp:
            stems.add(num_grp.replace(",", ""))
            continue
        tok = m.group(0)
        stem = _normalize_semantic_stem(tok)
        if (tok in stopwords or stem in stopwords) and stem not in _HEADLINE_DEDUP_RETAINED_STEMS:
            continue
        if len(stem) >= 3 or stem in _HEADLINE_DEDUP_RETAINED_STEMS:
            stems.add(stem)
    lru_dict_put(_HEADLINE_STEMS_CACHE, title, (stopwords, frozenset(stems)), 2048)
    return stems


_GENERIC_HEADLINE_OVERLAP_STEMS: frozenset[str] = frozenset({
    "after", "amid", "attack", "billion", "call", "day", "end", "first", "fresh", "global",
    "market", "million", "new", "news", "over", "plan", "price", "report", "said", "say",
    "show", "stock", "strike", "talk", "time", "trillion", "update", "war", "warn", "week",
    "world", "year",
})

_OFF_TOPIC_TABLOID_WORDS: frozenset[str] = (
    _COMMERCIAL_METAPHOR_WAR_WORDS
    | _HUMAN_INTEREST_WAR_FILLER_WORDS
    | frozenset({
        "apology", "blue", "cards", "celebrity", "cereal", "clothes", "clothing",
        "concert", "dylan", "estate", "exemption", "fabric", "fabrics", "farmers",
        "fashion", "festival", "flood", "flooding", "floods", "footage", "gift",
        "governor", "hoax", "hoaxes", "irs", "jailed", "landslide", "mamdani",
        "match", "mayor", "mine", "miners", "movie", "music", "olive", "player",
        "players", "prison", "protest", "protests", "recipe", "recipes", "red",
        "rescue", "shopper", "shoppers", "singer", "song", "storm", "subscriber",
        "subscribers", "weather", "yacht",
    })
)

_FINANCIAL_OR_GEOPOLITICAL_CONTEXT_WORDS: frozenset[str] = (
    _BROAD_MARKET_INDEX_CONTEXT_WORDS
    | _KINETIC_OR_MACRO_WAR_CONTEXT_WORDS
    | frozenset({
        "bank", "banks", "bond", "bonds", "chip", "chips", "cpi",
        "currency", "debt", "dollar", "economy", "economic", "energy", "etf",
        "exports", "fed", "fomc", "gas", "gdp", "gold", "imports", "inflation",
        "interest", "investor", "investors", "jobs", "liquidity", "loan",
        "loans", "macro", "nvda", "nvidia", "opec", "payroll", "payrolls",
        "pce", "policy", "powell", "price", "prices", "rate", "rates",
        "recession", "regentis", "reserve", "retail", "rgnt", "sec",
        "semiconductor", "semiconductors", "shares", "spacex", "spcx",
        "starlink", "stock", "supply", "tariff", "tariffs", "tax", "taxes",
        "tech", "trade", "trading", "treasuries", "unemployment", "yield",
        "yields",
    })
)


_PARTISAN_MARKET_CONTEXT_WHITELIST: frozenset[str] = (
    _BROAD_MARKET_INDEX_CONTEXT_WORDS
    | frozenset({
        "bank", "banks", "bond", "bonds", "central", "cpi", "currency", "debt",
        "dollar", "economy", "economic", "etf", "fed", "fomc", "gdp", "inflation",
        "investor", "investors", "pce", "powell", "rate", "rates", "recession",
        "sec", "shares", "tariff", "tariffs", "tax", "taxes", "treasuries",
        "treasury", "yield", "yields",
    })
)

_CRIMINAL_BAIL_BOND_CONTEXT_WORDS: frozenset[str] = frozenset({
    "arrested", "bail", "bugging", "charged", "convicted", "court", "custody",
    "defendant", "felony", "indicted", "jail", "jailed", "judge", "murder",
    "prison", "prosecutor", "prosecutors", "released", "sentenced", "suspect",
    "trial",
})
_FIXED_INCOME_BOND_CONTEXT_WORDS: frozenset[str] = frozenset({
    "auction", "convertible", "corporate", "coupon", "default", "defaults",
    "fixed", "issuance", "issuer", "junk", "maturity", "municipal", "sovereign",
    "spread", "spreads", "treasury",
})

_MAJOR_GEOPOLITICAL_THEATER_WORDS: frozenset[str] = frozenset({
    "china", "chinese", "europe", "gaza", "hormuz", "houthi", "houthis", "iran", "iranian", "israel",
    "israeli", "korea", "korean", "lebanon", "middle", "nato", "pentagon",
    "riyadh", "russia", "russian", "saudi", "syria", "taiwan", "tehran", "ukraine",
    "ukrainian", "yemen",
})


def has_financial_or_geopolitical_context(title: Any) -> bool:
    """Return True if a headline contains explicit financial, market, macro, or geopolitical context tokens."""
    if not isinstance(title, str) or not title.strip() or is_excluded_reference_news_item(title):
        return False
    clean_low = _strip_headline_publisher_suffix(title).lower()
    words = _alpha_word_set_3(clean_low)
    matched_fin = words & _FINANCIAL_OR_GEOPOLITICAL_CONTEXT_WORDS
    has_eq_entity = has_tracked_equity_entity(title)
    _kinetic_conflict_terms = {"aggressive", "alliance", "conflict", "cooperation", "deal",
                               "defence", "defense", "escalation", "invasion", "pact",
                               "security", "summit", "tensions", "treaty", "war", "wars"}
    has_multi_theater_geo = len(words & _MAJOR_GEOPOLITICAL_THEATER_WORDS) >= 2 and bool(
        words & _kinetic_conflict_terms
    )
    if not matched_fin and not has_multi_theater_geo and not has_eq_entity:
        return False
    if matched_fin and matched_fin <= {"military", "troops", "drone", "drones"} and not (words & _MAJOR_GEOPOLITICAL_THEATER_WORDS):
        return False
    if matched_fin and matched_fin <= {"attack", "attacks"} and (words & _NON_CRISIS_ATTACK_CONTEXT_WORDS) and not (words & _MAJOR_GEOPOLITICAL_THEATER_WORDS):
        return False
    if matched_fin and matched_fin <= {"nuclear", "missile", "missiles", "bank", "banks"}:
        probe_kw = "nuclear" if "nuclear" in matched_fin else ("missile" if (matched_fin & {"missile", "missiles"}) else "bank")
        if _is_excluded_non_crisis_attack_keyword(probe_kw, words, _get_crisis_stems_set()):
            return False
    if matched_fin and matched_fin <= {"sanction", "sanctions", "russia", "russian", "iran", "iranian"}:
        if _is_excluded_non_crisis_attack_keyword("sanctions", words, _get_crisis_stems_set()):
            return False
    if matched_fin and matched_fin <= {"gas", "pipeline", "pipelines", "oil"}:
        if _is_excluded_non_crisis_attack_keyword("gas pipeline", words, _get_crisis_stems_set()):
            return False
    if matched_fin and matched_fin <= {"shares", "stock"} and not has_tracked_equity_entity(title) and not (
        words & {"asian", "european", "japanese", "chinese", "british", "german", "emerging", "sector"}
    ):
        return False
    if matched_fin and matched_fin <= {"price", "prices"} and (words & {"apparel", "clothes", "clothing", "console", "fabric", "fabrics", "fashion", "gift", "gifts", "grocery", "holiday", "holidays", "menu", "nintendo", "playstation", "shoes", "shopper", "shoppers", "sneakers", "switch", "ticket", "tickets", "toy", "toys", "xbox"}):
        return False
    if matched_fin and matched_fin <= {"inflation"} and (words & {"gift", "gifts", "holiday", "holidays", "shopper", "shoppers", "toy", "toys"}) and not (words & (_BROAD_MARKET_INDEX_CONTEXT_WORDS | {"bank", "banks", "bls", "cpi", "fed", "fomc", "pce", "powell", "ppi", "rate", "rates", "treasury", "yield", "yields"})):
        return False
    if (
        matched_fin
        and matched_fin <= {"gold"}
        and (
            words
            & {
                "collapse", "collapsed", "flood", "flooding", "floods", "landslide",
                "medal", "medals", "mine", "miner", "miners", "mining",
                "olympic", "olympics", "rescue", "trapped",
            }
        )
        and not (words & _BROAD_MARKET_INDEX_CONTEXT_WORDS)
        and not has_eq_entity
    ):
        return False
    if (
        matched_fin
        and matched_fin <= {"bond"}
        and (words & _CRIMINAL_BAIL_BOND_CONTEXT_WORDS)
        and not (words & _BROAD_MARKET_INDEX_CONTEXT_WORDS)
        and not (words & _FIXED_INCOME_BOND_CONTEXT_WORDS)
        and not has_eq_entity
    ):
        return False
    if (
        matched_fin
        and matched_fin <= {"tax", "taxes"}
        and (
            words
            & {
                "estate", "gift", "exemption", "deduction", "deductible", "deductibles",
                "refund", "irs", "filing", "retirees", "retirement", "roth",
                "conversion", "conversions", "bracket", "brackets", "hsa", "401k", "medicare",
            }
        )
        and not (words & _BROAD_MARKET_INDEX_CONTEXT_WORDS)
    ):
        return False
    if (words & _HUMAN_INTEREST_WAR_FILLER_WORDS) and not (words & _BROAD_MARKET_INDEX_CONTEXT_WORDS):
        return False
    if (words & {"hoax", "hoaxes", "protest", "protests"}) and not (words & _BROAD_MARKET_INDEX_CONTEXT_WORDS):
        return False
    if _is_editorial_clickbait_or_advice_title(clean_low):
        return False
    if "prediction market" in clean_low and (
        words & (_PARTISAN_ELECTION_CONTEXT_WORDS | {"democratic", "congress", "senate", "ballot", "sweep"})
    ):
        if not (words & (_PARTISAN_MARKET_CONTEXT_WHITELIST - {"market", "markets"})):
            return False
    if (words & _PARTISAN_ELECTION_CONTEXT_WORDS) and not (words & _PARTISAN_MARKET_CONTEXT_WHITELIST) and not has_eq_entity:
        # Allow through only when the headline references a live multi-country kinetic conflict theater
        # (e.g. "Vance on Iran War and Israel" covers >= 2 geo theaters + a kinetic term -> genuine geopolitical).
        # A single theater country + "war" in a partisan opinion piece is NOT sufficient.
        _kinetic_conflict_terms = {"war", "wars", "airstrike", "airstrikes", "ceasefire", "conflict",
                                   "escalation", "invasion", "missile", "missiles", "nuclear",
                                   "retaliation", "sanction", "sanctions", "strike", "strikes"}
        if not (len(words & _MAJOR_GEOPOLITICAL_THEATER_WORDS) >= 2 and words & _kinetic_conflict_terms):
            return False
    if (words & _COMMERCIAL_METAPHOR_WAR_WORDS) and not (words & (_PARTISAN_MARKET_CONTEXT_WHITELIST | {"chip", "chips", "semiconductor", "semiconductors", "trade"})):
        return False
    return True


def is_off_topic_general_news_title(title: Any) -> bool:
    """Return True if a headline is personal-finance advice clickbait or sports/wildlife/entertainment/weather filler."""
    if not isinstance(title, str) or not title.strip():
        return False
    clean_low = _strip_headline_publisher_suffix(title).lower()
    if _is_editorial_clickbait_or_advice_title(clean_low):
        return True
    if has_financial_or_geopolitical_context(title):
        return False
    if not (words := _alpha_word_set_3(clean_low)):
        return False
    return bool(
        words
        & (
            _SPORTS_CONTEXT_WORDS
            | _NON_CRISIS_ATTACK_CONTEXT_WORDS
            | _OFF_TOPIC_TABLOID_WORDS
            | _PARTISAN_ELECTION_CONTEXT_WORDS
        )
    )


def headlines_are_semantic_duplicates(title_a: Any, title_b: Any) -> bool:
    """Return True if two headlines represent syndicated rewrites of the same underlying news story."""
    stems_a = headline_content_stems(title_a)
    if len(stems_a) < 4:
        return False
    stems_b = headline_content_stems(title_b)
    if len(stems_b) < 4:
        return False
    shared = stems_a & stems_b
    if len(shared) < 4:
        return False
    overlap = len(shared) / min(len(stems_a), len(stems_b))
    return overlap >= 0.60 or (overlap >= 0.40 and len(shared - _GENERIC_HEADLINE_OVERLAP_STEMS) >= 3)


def match_high_severity_keywords(
    text: str,
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> Tuple[str, ...]:
    """Return all matched high-severity keywords for ``text`` using the active lexicon."""
    norm_pair = _normalize_non_clickbait_headline(text)
    if norm_pair is None or not norm_pair[0]:
        return ()
    norm_low, text_words = norm_pair
    seed_set, crisis_stems = _get_seed_terms_set(), _get_crisis_stems_set()
    return tuple(
        kw
        for kw in get_active_severity_keywords(cache_dir=cache_dir, now_ts=now_ts)
        if kw in norm_low
        and not _is_excluded_non_crisis_attack_keyword(kw, text_words, crisis_stems)
        and (kw in seed_set or any(_token_matches_crisis_stem(w, crisis_stems) for w in _ALPHA_WORD_3_RE.findall(kw)))
        and re.search(r"\b" + re.escape(kw) + r"\b", norm_low)
    )


def has_acute_shock_keywords(
    texts: Sequence[Any],
    cache_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
) -> bool:
    """Return True if any headline in ``texts`` contains an active acute systemic shock phrase."""
    if not texts:
        return False
    phrases = get_active_acute_shock_phrases(cache_dir=cache_dir, now_ts=now_ts)
    crisis_stems = _get_crisis_stems_set()
    for t in ((texts,) if isinstance(texts, str) else texts):
        raw_t = str(obj_attr(t, "title", None) or (t if isinstance(t, str) else ""))
        norm_pair = _normalize_non_clickbait_headline(raw_t)
        if norm_pair is None or not norm_pair[0]:
            continue
        norm_low, words = norm_pair
        if any(p in norm_low and not _is_excluded_non_crisis_attack_keyword(p, words, crisis_stems) for p in phrases):
            return True
    return False


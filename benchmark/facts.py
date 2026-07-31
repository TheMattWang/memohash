"""Synthetic proposition store — the shared substrate for every condition.

A proposition is entity · attribute · value, rendered as one sentence. Identity is
`sha256(normalized text)`; the occurrence *locations* are an attribute, not part of
the key. That split is what makes deduplication possible at all: if position were in
the key, every occurrence would be unique and Condition C would have nothing to dedup.

Only `Proposition.text` ever enters a model's context. `key` and `locations` are index
infrastructure — see CLAUDE.md.

Entities and values are generated from an index rather than sampled from a fixed list,
for two reasons. Values must be *globally unique tokens* so that scoring can be exact
match with no LLM judge. And the same-attribute distractor pool has to be large enough
for a deduplicating retriever to fill the largest token budget with distinct facts —
otherwise Condition C would run out of material at the top of the sweep and the
conditions would stop covering a common x-range.
"""

import hashlib
import random
import re
from dataclasses import dataclass, field

_ARTICLES = {"a", "an", "the"}


def normalize(text: str) -> str:
    """Canonical form used for hashing.

    Lowercase, drop articles, collapse whitespace, strip terminal punctuation.

    Known limitation, deliberately not papered over: exact hashing does not match
    paraphrases, so semantic duplicates survive deduplication. That's the
    hash-vs-embedding tension; the hybrid fix is deferred, not pretended away.
    """
    text = text.lower().strip()
    text = re.sub(r"[.!?]+$", "", text)
    words = [w for w in re.split(r"\s+", text) if w and w not in _ARTICLES]
    return " ".join(words)


def content_key(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Proposition:
    """One fact.

    text      natural language — THE ONLY FIELD THAT ENTERS CONTEXT
    key       sha256 of normalized text — internal identity, never shown to the model
    id        short slug — the model-facing handle, if a fetch-by-id tool ever exists
    locations ((doc_id, offset), ...) — attribute, NOT part of the key
    """

    text: str
    key: str
    id: str
    entity: str
    attribute: str
    value: str
    locations: tuple = field(default=())


@dataclass(frozen=True)
class Item:
    """One benchmark item: M target propositions plus the query that needs all of them."""

    targets: tuple   # length M
    aliases: tuple   # length M — codename->entity link facts, index-aligned with targets.
                      # The query names targets by these codenames, never by the literal
                      # entity string that appears in the value-bearing sentence. Pure
                      # single-needle NIAH (M=1, no indirection) saturated at recall=1.0
                      # against Qwen2.5-7B-Instruct-AWQ — per RULER/NoLiMa, exact
                      # substring retrieval is near-solved for modern long-context
                      # models, so this forces a real two-hop lookup instead.
    twins: tuple     # same attribute, different entities — high-similarity distractors
    filler: tuple    # other attributes — low-similarity distractors
    attribute: str
    query: str
    seed: int

    @property
    def m(self) -> int:
        return len(self.targets)

    def target_values(self) -> list:
        return [p.value for p in self.targets]

    def twin_values(self) -> list:
        return [p.value for p in self.twins]


NOUNS = [
    "Halberd", "Kestrel", "Wren", "Lodestar", "Basalt", "Meridian", "Thicket",
    "Quarry", "Sable", "Ostrich", "Pallas", "Cinder", "Verdigris", "Tumbler",
    "Larkspur", "Ferrule", "Gannet", "Hollow", "Iridium", "Junco", "Kiln",
    "Lintel", "Marrow", "Nocturne", "Obelisk", "Plinth", "Quill", "Rookery",
    "Spandrel", "Tessera", "Umbra", "Vellum", "Warren", "Xebec", "Yarrow",
    "Zephyr", "Anvil", "Bramble", "Culvert", "Dovetail", "Ember", "Fathom",
    "Grommet", "Harrow", "Inkwell", "Jetty", "Keystone", "Lantern", "Mortise",
    "Nutmeg", "Oxbow", "Purlin", "Quiver", "Ratchet", "Spinnaker", "Trestle",
    "Undertow", "Vestibule", "Windlass", "Yardarm",
]

_GEOS = ["us", "eu", "ap", "sa", "af", "me", "ca", "il", "cn", "au"]
_DIRS = ["west", "east", "north", "south", "central", "northeast", "southeast",
         "northwest", "southwest"]
_FIRSTS = [
    "Rina", "Tomas", "Priya", "Kofi", "Lena", "Yusuf", "Mira", "Diego", "Anya",
    "Sam", "Noor", "Hugo", "Ines", "Kaito", "Zola", "Emil", "Fatima", "Owen",
    "Petra", "Ravi", "Sonia", "Tarek", "Ulla", "Viktor", "Wanda",
]
_LASTS = [
    "Osei", "Vidal", "Raman", "Mensah", "Brandt", "Demir", "Halvorsen", "Sandoval",
    "Petrova", "Okonjo", "Haddad", "Lindqvist", "Moreau", "Tanaka", "Mbeki",
    "Novak", "Aziz", "Gallagher", "Kowalski", "Iyer", "Duarte", "Farouk",
    "Bergstrom", "Ilyin", "Nakamura",
]
_INITIALS = list("ABCDEFGHJKLMNPRSTVWZ")

_CODEWORDS = [
    "Nightjar", "Bellwether", "Tideline", "Foxglove", "Driftwood", "Halcyon",
    "Palisade", "Thornbury", "Wavelet", "Grayling", "Cobalt", "Ashgrove",
    "Marlin", "Vesper", "Coppice", "Windrow", "Sundew", "Ironwood",
    "Loamfield", "Mistport", "Nettlebed", "Pinehollow", "Quickwater", "Reedmere",
    "Stonebrook", "Timberline", "Underglow", "Violetcrest", "Whistledown", "Yewbranch",
]


def _entity(i: int) -> str:
    return f"{NOUNS[i % len(NOUNS)]}-{i // len(NOUNS) + 1:02d}"


def _codename(i: int) -> str:
    return f"{_CODEWORDS[i % len(_CODEWORDS)]}-{i // len(_CODEWORDS) + 1:02d}"


def _region(i: int) -> str:
    geo = _GEOS[i % len(_GEOS)]
    direction = _DIRS[(i // len(_GEOS)) % len(_DIRS)]
    zone = i // (len(_GEOS) * len(_DIRS)) + 1
    return f"{geo}-{direction}-{zone}"


def _owner(i: int) -> str:
    first = _FIRSTS[i % len(_FIRSTS)]
    last = _LASTS[(i // len(_FIRSTS)) % len(_LASTS)]
    initial = _INITIALS[(i // (len(_FIRSTS) * len(_LASTS))) % len(_INITIALS)]
    return f"{first} {initial}. {last}"


def _row_limit(i: int) -> str:
    return str(1024 + 7 * i)


def _expiry(i: int) -> str:
    # Walk forward day by day from a fixed epoch; unique by construction.
    year = 2026 + (i // 365)
    day_of_year = i % 365
    month = day_of_year // 28 + 1
    day = day_of_year % 28 + 1
    return f"{year}-{month:02d}-{day:02d}"


# Each attribute renders as "Project <entity>'s <attribute> is <value>."
# Generators are index-keyed so every value within an attribute is unique — that
# uniqueness is what lets recall and actionability be scored by exact match.
ATTRIBUTES = {
    "deployment region": _region,
    "on-call owner": _owner,
    "row limit": _row_limit,
    "key expiry": _expiry,
}

ATTRIBUTE_NAMES = list(ATTRIBUTES)


def render(entity: str, attribute: str, value: str) -> str:
    return f"Project {entity}'s {attribute} is {value}."


def _slug(entity: str, attribute: str) -> str:
    return f"{entity.lower()}-{attribute.replace(' ', '-')}"


def make_proposition(entity: str, attribute: str, value: str, locations=()) -> Proposition:
    text = render(entity, attribute, value)
    return Proposition(
        text=text,
        key=content_key(text),
        id=_slug(entity, attribute),
        entity=entity,
        attribute=attribute,
        value=value,
        locations=tuple(locations),
    )


def occurrences(props) -> list:
    """Expand propositions into one entry per location — duplicates intact.

    This is the location-level index Condition B retrieves over: the same fact
    appears once per place it was written. Condition C retrieves over the
    deduplicated propositions instead, which is the entire difference between them.
    """
    out = []
    for p in props:
        for loc in (p.locations or ((None, None),)):
            out.append((p, loc))
    return out


class Store:
    """Keyed collection of propositions with merge-on-insert semantics.

    Inserting the same content twice merges locations rather than creating a second
    node — that is deduplication, and it happens entirely in Python against the hash.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.rng = random.Random(seed)
        self.propositions: list = []
        self._by_key: dict = {}

    def add(self, prop: Proposition) -> Proposition:
        existing = self._by_key.get(prop.key)
        if existing is None:
            self._by_key[prop.key] = prop
            self.propositions.append(prop)
            return prop
        merged = Proposition(
            text=existing.text,
            key=existing.key,
            id=existing.id,
            entity=existing.entity,
            attribute=existing.attribute,
            value=existing.value,
            locations=existing.locations + prop.locations,
        )
        self._by_key[merged.key] = merged
        self.propositions[self.propositions.index(existing)] = merged
        return merged

    def get(self, key: str):
        return self._by_key.get(key)

    def by_attribute(self, attribute: str) -> list:
        return [p for p in self.propositions if p.attribute == attribute]

    def dedup_removed(self) -> int:
        """How many redundant copies deduplication removes from this store."""
        return len(occurrences(self.propositions)) - len(self.propositions)


def _populate(store: Store, attribute: str, indices, rng, max_duplicates: int) -> list:
    generator = ATTRIBUTES[attribute]
    out = []
    doc = 0
    for i in indices:
        n_locations = rng.randint(1, max_duplicates)
        locations = tuple(
            (f"doc-{attribute[:3]}-{doc + k:05d}", rng.randint(0, 4_000))
            for k in range(n_locations)
        )
        doc += n_locations
        out.append(store.add(make_proposition(_entity(i), attribute, generator(i), locations)))
    return out


def make_item(seed: int, m: int = 3, n_distractors: int = 4_000,
              max_duplicates: int = 4) -> Item:
    """Build one benchmark item.

    Targets share an attribute so a single natural query can ask for all M. Twins
    share that attribute but name different projects — they carry the query's
    predicate structure without being the answer, so retrieving one is a plausible
    failure rather than an obvious miss. Deliberately not same-entity-different-value,
    which would read as a contradiction rather than a near neighbour.

    Twin ordering is biased toward the target's own noun (`Meridian-09` vs
    `Meridian-03`, not `Meridian-09` vs `Halberd-02`) — same key *shape*, different
    exact key, the same surface-similarity lever RULER's multi-key NIAH uses. Backends
    draw distractors in list order, so this puts the most confusable twins in front.

    `n_distractors` defaults high enough that the deduplicated twin pool alone exceeds
    the largest token budget in the sweep; otherwise Condition C would hit the end of
    the store before the top of the x-axis.
    """
    rng = random.Random(seed)
    store = Store(seed=seed)
    attribute = rng.choice(ATTRIBUTE_NAMES)

    pool = list(range(n_distractors + m))
    rng.shuffle(pool)
    target_idx, twin_idx = pool[:m], pool[m:]

    target_nouns = {i % len(NOUNS) for i in target_idx}
    twin_idx.sort(key=lambda i: (i % len(NOUNS) not in target_nouns, i))

    targets = tuple(_populate(store, attribute, target_idx, rng, max_duplicates))
    twins = tuple(_populate(store, attribute, twin_idx, rng, max_duplicates))
    aliases = tuple(
        make_proposition(t.entity, "codename", _codename(idx))
        for t, idx in zip(targets, target_idx)
    )

    others = [a for a in ATTRIBUTE_NAMES if a != attribute]
    filler = []
    per = n_distractors // len(others) + 1
    for j, other in enumerate(others):
        idx = list(range(j * per, j * per + per))
        filler.extend(_populate(store, other, idx, rng, max_duplicates))
    filler = tuple(filler[:n_distractors])

    codenames = [f"'{a.value}'" for a in aliases]
    subject = codenames[0] if len(codenames) == 1 else ", ".join(codenames[:-1]) + f", and {codenames[-1]}"
    query = (
        f"What is the {attribute} for the project(s) codenamed {subject}? Each codename "
        "refers to exactly one project — find which project it names, then answer for "
        "that project. Give an answer for every codename listed."
    )

    return Item(
        targets=targets,
        aliases=aliases,
        twins=twins,
        filler=filler,
        attribute=attribute,
        query=query,
        seed=seed,
    )

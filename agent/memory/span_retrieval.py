"""Condition C — retrieval injection over deduplicated proposition spans.

Identical to Condition B except the distractor pool is deduplicated by content hash
first: a fact written in ten places is one entry, not ten. Same retriever, same shuffle
seed, same guaranteed targets — the only difference is that no slot is spent on a copy
of something already retrieved, so at the same token budget C's context holds strictly
more *distinct* distractors than B's.

That comparison is the direct answer to "does deduplication buy accuracy?" If density
alone governs accuracy, it buys nothing at a fixed budget and the two conditions land on
top of each other. If varied noise costs more than redundant noise, C is *worse* at
equal density — which would be a genuinely useful and slightly counterintuitive result
for anyone about to build a deduplicating store.

This is the whole of what content-addressing buys, and note what it does *not*
require: the model never sees a hash. Deduplication happens in Python, against
`Proposition.key`, before anything is injected. What reaches the context is the same
natural-language text either way — there are simply fewer redundant copies of it, so
more of the budget goes to distinct facts and more targets land.

It is also the baseline that could make graph traversal unnecessary (H3). If flat
deduplicated span retrieval matches a traversal-based store on both 1-hop and 2-hop
queries, the edges never need building.
"""

from .retrieval import RetrievalBackend


class SpanRetrievalBackend(RetrievalBackend):
    condition = "span_retrieval"
    dedup = True

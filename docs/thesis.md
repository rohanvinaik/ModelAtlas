# What a Model Is

*The information-theoretic thesis of ModelAtlas.*

## Abstract

What must a search engine know before it can tell you which model you want? We propose that it must know
what a *model* is: not a document to be matched against your words, but a thing with a **position** in a
signed space of capabilities, known or merely guessed at along each dimension, made significant by how it is
woven into the rest of the field, and coherent or informatively at odds with itself across that space. A
system with that concept does not retrieve the models nearest your query. It works out what it would *mean*
for a model to fit what you asked, decides which distinctions your request leaves open, and resolves them
from facts it can actually stand behind.

The thesis begins, as Shannon's did, with a measure of information, and then parts from it on purpose where
meaning begins. One idea runs under the whole design: **a corpus's structure carries information into any
single query from outside it.** The laws that tie models to one another — shared lineage, shared anchors,
shared position — make each model informative about the others, so a question about one place is answered, in
part, from everywhere else.

We develop the idea as three operations on a reading. The first takes a model's facts before their
interpretation and writes them as a position, keeping what is *known* strictly apart from what is only
*inferred*. The second brings the rest of the corpus to bear: how significant a model is, how surprising, how
coherent across its banks. The third decides what may be asserted — ranking by self-information, choosing the
next question by information gain, and abstaining, by name, where it lacks warrant. The third operation, made
conversational, is the "ask" system, and it is the clearest statement of the epistemology: a search that asks
*what you actually mean.*

The useful artifact — a better way to find a model than sorting by popularity — falls out as a consequence.
It is fortunate, but it is not the point. The point is what a model is.

---

## 1. A Fact and What It Means

A model card says `pipeline_tag: image-to-text`. That is a fact. Whether it warrants returning the model to
someone who asked for "a model that captions images," or whether a newer vision-language model with no such
tag would serve them far better, depends on what else we know — about the task, about the field, about what
the person meant. A reading is a fact. What it can tell us is a further question.

The same question arises for every field a model publishes. `config.json` names an architecture; the
safetensors index gives a parameter count; the tags carry `gguf` or `mlx`; the card states a base model.
A search engine receives these as measurements. A theory of *search* has to explain how those measurements
become information about which model you want.

Shannon gave information its measure and set meaning aside on purpose: "These semantic aspects of
communication are irrelevant to the engineering problem. The significant aspect is that the actual message is
one selected from a set of possible messages" (Shannon, 1948). Weaver separated three problems — how
accurately symbols transmit, how precisely they convey intended meaning, how effectively meaning affects
conduct — and warned that in Shannon's theory "information must not be confused with meaning" (Weaver, 1949).
We borrow the distinction by analogy. A model's published fields answer a question of the first kind. The
corpus's structure answers the second.

We use Shannon's measure whenever we count what a model's facts can say — how rare an anchor is, how
surprising a configuration. To answer *which model you want*, the system must also know what a field means,
what about the model is still unknown and why, and when it may say that it knows. That is why our question
about search is a question about **what a model is.** To know what a model is, is to know the relations that
constrain what it can be: that a 480B-parameter model is not small however popular it is, that a fine-tune
inherits from its base, that a model silent on a capability has not thereby denied it. A field supplies a
fact. Structure determines what follows. Memory — here, the frozen record of the whole corpus — keeps what
was observed and keeps the inferences it was never entitled to treat as observed.

## 2. Meaning Is Position

HuggingFace can sort by likes, and it does. Ask it for "a small code model" and it returns the biggest, most
liked code models, because `small` is a word to match and a 480B model matches it in a filename as readily as
a 1B one does. The word names nothing the index can place one model nearer to than another. This is the floor
every keyword engine stands on and cannot climb past: it has no coordinate for *small*, so it cannot express
it as a *direction*.

ModelAtlas's first move is to give meaning a coordinate. Every model is written as a **position in eight
signed banks** — ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY, LINEAGE, DOMAIN, QUALITY, TRAINING —
and each bank has a **zero state**, the thing most queries assume by default, with signed travel away from it:

```
EFFICIENCY    zero = ~7B parameters        → +larger  / −smaller
CAPABILITY    zero = general language model → +rich (code, tools, reasoning)
LINEAGE       zero = base/foundational      → +derived (fine-tune, quant)
```

`efficiency = −1` is not a word. It is a direction in a coordinate system, and the engine can travel it
without ever knowing what the string "small" looks like. A position is written `(sign, depth, path)`: which
side of the zero state, how far along it, and by what route. This is the shape the significance-weighting
work calls a reading against a static middle — below it, at it, or above it — the three values of a
balanced-ternary digit, −1, 0, +1, the most a single symmetric digit can carry (§1.6 of the companion essay
on what an object is; Shannon, 1950). A model is a bundle of such digits, one per bank, and similarity
between two models is not a distance between opaque vectors but the structure they share: the anchors they
hold in common, each weighted by its rarity (`idf`). Nothing is an embedding; every score traces to specific,
named facts.

Reading a model as a position is an instance of **the squint**: a view's fidelity reduced on purpose so that
the dimension a question reads stands clear of the variation it does not. A categorical query — *smaller or
larger?* — needs at most the one digit that answers it, not the model's full parameter count, its exact
tensor shapes, its training corpus. Rate–distortion theory makes the economy exact: a question with three
answers needs at most `log₂ 3 ≈ 1.585` bits, which is one balanced-ternary digit (Shannon, 1959; Cover and
Thomas, 2006). The squint is lossless for what it measures — a model's EFFICIENCY sign is exactly that — and
lossy only against the full record, which the system keeps whole for every other question. `small` becomes a
direction, and the engine answers a question keywords cannot even phrase.

## 3. The Knowable and the Inferred

When the atlas first gained columns for *how sure are we?*, every one of its ~51,000 models defaulted to
"known." But their positions had come from the old machinery — name-pattern guesses, cheap inference — the
rebuild exists to replace. For a moment the database quietly asserted all of that guesswork as confirmed
fact: the exact sin the project is built to avoid.

The repair is the thesis's spine. A fact counts as **evidence** only if it is *knowable* — observed in a
structural field or stated in the card — never if it was merely inferred. The gate is one function,
`db_queries.is_trusted(reader_version, status)`: a position is evidence only when a reader stamped it *and*
its status is `known`. An inferred position is still written, still stamped, still retractable — but
`is_trusted` returns false for it, so it cannot stand as evidence about the model. This is the discipline the
companion essay states as *a consequence is never new evidence for its premises* (Shannon's identity: given
what fixes `X`, having `X` tells nothing new); here, a guess is never evidence for itself.

The fence cuts cleanly in two places, and the cut is deliberate. The **match** factors — which models carry
which anchors, which sit in which direction — are *not* trust-gated: an inferred anchor still helps you
*find* a model, because finding is a question of presence, not of warrant. The **evidence** factors —
significance, surprise, coherence, QUALITY — *are* trust-gated: they speak to what the model *is*, and so
they may read only the knowable. A pattern-guessed `Llama-family` label can lead you to a model; it cannot
testify that the model is good.

And where the record does not say, the system **abstains** rather than invent. A model with no warranted
anchors is given surprise `0.0` — "missing evidence is not a 'no'" — not a low score. A model with no basis
is given no QUALITY position at all, not a default zero. Coherence is neutral until a reading exists. This is
the four-region accounting of the significance-weighting paper made operational: what the record splits, what
learning could reach, what the record holds but cannot yet expose, and what the record simply does not
contain. The engine never fabricates across that last boundary. It distinguishes *the record says no* from
*the record cannot tell* — and it says which.

A consequence of the fence is that the whole evidence layer is correct but **dormant** on today's legacy
corpus, and lights up only once a trusted reader has re-read the models. This is not a defect. It is the
thesis refusing to let the old guesswork count, and waiting — as the design says — to be *built last, on real
standing*.

## 4. What the Rest of the Corpus Tells Us

An empty square of a Sudoku could hold any of nine digits. It never holds nine: every digit in its row,
column and box is one it cannot hold, and when those fix eight, the square holds the ninth — its answer
arriving entirely from outside it, carried by the rules that tie the squares together (Mackworth, 1977;
Winston, 2010). A model is read the same way. What a model *is* depends on the company it keeps.

This is the one idea under the whole design: **a corpus's structure carries information into any local
question from outside it.** Formally, writing `S` for what the rest of the corpus says about a model `X`
through its laws, conditioning never raises uncertainty on average, `H(X | S) ≤ H(X)`, with equality only
when no law ties them (Cover and Thomas, 2006). The gap `I(X; S)` is information reaching the model from
outside — and it exists only because lineage, shared anchors and shared position tie models together. Take
the structure away and it is zero.

So the corpus's connectivity is not decoration; it is evidence, and it is computable. The system measures
each model's **significance** — the density of the mesh of relations running through it — in
`significance.measure_significance`: its forward reach (how much of the field it can touch), its lineage reach
(read both ways, so a base that only *receives* fine-tunes still counts the structure that arrives at it),
its proximity to the live core (a decayed spread from the field's highest-degree nodes), its PageRank, and
whether it is an articulation point of the lineage graph — a model whose removal would disconnect part of the
field. The verdict is a pure decision (`significance.band_of`) with the care the companion calculus demands:
a lineage bridge forces the top band; a model's own activation never raises its own band (no self-count); and
PageRank raises a band only with lineage behind it, so a publisher's hub-centrality, which is popularity
wearing structure's clothes, does not inflate significance. A sparse, dead-branch model is low. A model woven
into the heartbeat of the field through a few degrees of separation is high. Quality, which looked
hand-wavy, is a graph measurement.

The Monty Hall problem shows how far structure can carry (Selvin, 1975). Two closed doors look identical;
their *lineages* differ — one chosen from three, one the survivor of two — and the difference, about 0.082
bits, is the whole gap between winning one time in three and two in three. A keyword engine treats two
identically-tagged models as alike. The atlas keeps their lineages, because what a model is includes how it
came to be.

## 5. Surprise, and What Is Worth Surfacing

Ask HuggingFace for a code model in GGUF and the top of the list is one person's merge recipe three times
over, and some general-purpose models that happen to survive the filter. The engine returned what is popular
among things that matched. It has no way to ask which of them is *worth* returning — which carries
information the others do not.

The measure of that is **surprise**: a model's self-information, `−log P`, over the facts it can stand behind.
The companion calculus states it exactly — the surprise of a realized trace is `−Σ log P(aₜ | hₜ₋₁)` under a
conditional path law (SIGNIFICANCE_WEIGHTING §1) — and the atlas computes its anchor instance in
`significance.surprise`: `Σ idf(a)` over a model's *warranted* anchors, where `idf(a) = log(N/df) = −log P(a)`.
A model whose knowable facts are individually common is unsurprising; a model carrying a rare, specific bundle
— writes SQL, predicts your next edit, runs a quantization nobody else ships — is surprising, and surprise
**ranks** it up. The lift is bounded and saturating (`surprise_factor`): a near-zero-probability model lifts
without erasing the other factors, so improbability is a voice, not a veto.

Two disciplines keep this honest. First, surprise is summed over *warranted* anchors only — the knowable ones
— so an inferred label cannot make a model look rare that is not. Second, the companion paper is emphatic that
a graph statistic is not a probability law (its star example: a mean out-degree below one "says nothing by
itself"), and the atlas obeys the warning — surprise reads the model's own observed anchors, never its graph
reach. The one place the atlas trades the exact quantity for a tractable one is the independence assumption
behind `Σ idf`: anchors are not independent, so this is a computable *estimate* of `−log P`, not `−log P`
itself. Naming that is the discipline the thesis demands of itself.

## 6. Coherence: Disagreement as Information

A model with high quality, no lineage, and a strange set of tags is either mislabeled or genuinely
interesting. A ranking system that averages its signals loses the second reading entirely. The thesis keeps
it, because **a disagreement between correct readings is information.** Each reading is right about what it
measures, so their disagreement says something about what they measured.

`cross_bank_coherence` reads a model's eight banks together against its known neighbourhood and returns, per
bank, one of four relations (`coherence_relation`): *agree* — the neighbourhood's sign matches, corroboration;
*additive* — the known neighbourhood is **silent** here while this model asserts, the valuable standout;
*overruled* — a merely-interpolated claim that the known neighbourhood defeats; *unsettled* — a real
contradiction among knowns, or a neighbourhood split both ways. The navigate factor then lifts an additive
relation and penalises an overruled or unsettled one (`coherence_factor`). This is precisely the ruling the
design rests on: where a channel speaks to something the others do not overrule, it is *valuable*; where its
implications violate what the others know, it is *overruled*; the nature of the disagreement is itself the
information. The high-quality, no-lineage, odd-tag model is *additive*, and the engine lifts it.

The care is in the independence. A model must not be allowed to corroborate itself. The neighbourhood
consensus (`spread_expected`) is computed by a source-tracking spread in which each activation carries the
seed it came from, and a model's expected value excludes every activation that originated at the model itself
— its own signal, and every reflection of its own signal, is barred from vouching for its own position. This
is the significance-weighting paper's §14 made into a graph operation: *confirmation whose provenance is
independent of the proposed conclusion*. The same requirement appears three times in the system — in the
certifier (an inference cannot overturn the structural fact it was derived under), in the fence (an inferred
row is not evidence), and here (a model cannot confirm itself). The thesis refuses, everywhere, to let a
conclusion launder itself into a premise.

## 7. The Residual, and the Question Worth Asking

There is always a technically-valid set and a much smaller actually-useful one. "A model that captions
images" admits thousands; the one you want is a handful. Hand-curation would resolve the gap and would drop
the weird, small, precisely-correct model in the process. The thesis resolves it differently, and the move is
the deepest one in the system: it treats search as **certificate selection over the distinctions your query
leaves open.**

The significance-weighting paper separates two questions a reader must never conflate: *what is covered?* and
*what work is saved?* Its six-obligation example is the whole lesson — the test with the greatest immediate
coverage is not in the minimum certificate, because "a last rare distinction can be decisive for the cheapest
certificate while contributing little total coverage" (§5). Translated: the feature most models share is
rarely the one worth asking about; the question worth asking is the one that most cheaply resolves what you
have *not* yet pinned down.

That quantity is **information gain**, and the atlas computes it directly. `kappa_sem(present, total)` is the
binary entropy `H(p)` of the significance-weighted proportion of the current window that carries a candidate
anchor — maximal (one bit) at a balanced 50/50 split, and zero for an anchor the whole window carries or none
does, because an answer everyone shares, or no one does, settles nothing. Over the unspecified *banks* it is
the multi-way entropy of the direction buckets the question would name (`kappa_sem_buckets`, `_axis_hints`).
This is the semantic marginal gain of §13.5 of the companion paper — `κ_sem(e | S) = Σ_{p ∈ D(e)∩R(S)} w_p`,
the weighted obligations a question splits *over the residual* — in its binary-entropy instance, with each
model's significance as its weight.

So the two information quantities do two different jobs, and the system keeps them rigorously apart.
**Surprise (`−log P`) ranks** the models — how improbable each one's knowable bundle is. **Gain (`κ_sem`)
chooses** the next question — which distinction, if you answered it, would most collapse the residual. The
code is scrupulous that `idf` — surprise's quantity — never leaks into question-ranking (`_anchor_hints`:
"idf is reported only — NOT in the ranking"). Rank by improbability; choose by expected gain; never confuse
the two. That separation is the thesis, stated in two functions.

## 8. The Ask: Authorizing Made Conversational

Because a query is a point in a known coordinate system, the engine can see the coordinates you *did not*
give — and that is the one thing a keyword index can never do, because it has no coordinates to be missing.
The "ask" (or "Jeeves") system is the authorizing operation turned into a conversation, and it exists only
because meaning is position.

`build_refinement_guidance` reports what the query left unsaid, and asks the single highest-gain question —
the unspecified axis or the splitting anchor with the greatest `κ_sem`. Three disciplines make it an honest
butler and not a wizard. First, the options come from the **observed window**, never a fixed ±1
(`_axis_options`): it will not offer you a direction that would return an empty set. Second, it is honest
about its own failure modes, and in order (`_phrase_question`): an *unfiltered* scope is reported first,
because no amount of ordering repairs a candidate set that was never narrowed (only a required anchor filters;
one typically cuts the field by three orders of magnitude); then a *degraded* ranking, because with no stated
preference the anchor-relevance factor goes flat and the window is filtered but not meaningfully ordered — and
it *says so*; only then the gain-ranked question. Third, it **names the tie it will not break**
(`_mark_tie_clusters`, `_discriminating_axis`): when your constraints do not separate a band of models, it
reports the band and the axis that *would* separate it — "these range from −2 to +3 on EFFICIENCY; smaller, or
larger?" — rather than dress an arbitrary tail as a ranking, which is what every ranked list you have ever
used has done.

This is the epistemology made audible. The caller answers one word, merges the returned `apply` patch into
the query it already sent, and re-calls; the band resolves. The companion essay's abstention — *name the next
observation to seek, the next call a teacher must make* — is here a question put to the user, and the loop
closes back to acquisition. A search that asks what you actually want to know is not a nicety bolted onto a
ranker. It is the only honest thing a system can do once it admits that a query under-determines its answer.

## 9. What a Model Is

Put the operations back together and the answer stands clear. **A model is a position** in a signed space of
capabilities — a bundle of balanced-ternary digits, each a direction away from a default, not a bag of words.
It is a position held with a **standing**: each coordinate known, inferred, or absent, and only the known
admitted as evidence. It is a position made **significant** by how the model is woven into the field, a graph
measurement and not a popularity count. It is a position that is **surprising** or ordinary, by the
self-information of the facts it can stand behind. And it is a position **coherent** or informatively at odds
with its neighbourhood across its banks, where the disagreement is not noise to be averaged away but a
reading to be kept.

And **search**, on this account, is not retrieval. It is the act of recovering, from what you asked, which
distinctions must be settled for a model to count as fitting — then resolving them from knowable facts,
ranking what survives by improbability, choosing the next question by information gain, and abstaining, by
name, where the record cannot tell. It is a reader wearing a search engine's clothes: it does the job of
search by considering what it would *mean* to say a model fits your query.

This is why the project is a thesis first and a tool second. Everything a user sees — that `small` is a
direction, that a specialist no keyword reaches can surface, that the engine asks a clarifying question, that
it admits when it cannot rank — is a *consequence* of the one commitment, that a model's meaning is its
knowable structure, and that a corpus's structure carries information into every query from outside it. The
tool is what the thesis looks like when it runs. That it also, fortunately, finds you a better model than
sorting by likes is the thesis doing a useful thing on its way to being true.

---

## Sources

- C. E. Shannon, *A Mathematical Theory of Communication* (1948); W. Weaver (1949). The measure of
  information, and the warning not to confuse it with meaning.
- C. E. Shannon, *A Symmetrical Notation for Numbers* (1950); *Coding Theorems for a Discrete Source with a
  Fidelity Criterion* (1959). Balanced ternary; rate–distortion.
- T. M. Cover and J. A. Thomas, *Elements of Information Theory* (2006). Conditioning, the chain rule, the
  data-processing inequality.
- R. Vinaik, *Significance Weighting* (SIGNIFICANCE_WEIGHTING.md) — surprise as `−log P` over a path law; the
  coverage-vs-saved-work distinction; `κ_sem` as semantic marginal gain; the four-region accounting; the
  independence requirement on confirmation. The companion mathematics this thesis instantiates.
- R. Vinaik, *What an `<Object>` Is*, §1 — the information/structure/meaning frame (acquire, derive,
  authorize) whose shape this document follows, with `<object>` here specialised to *a model*.
- R. Vinaik, *sparse-wiki* — significance as computable interconnectedness.
- Selvin (1975); Mackworth (1977); Winston (2010) — structure carrying information into a local question.

*Code referents (trace with Serena): `significance.surprise`, `significance.measure_significance`,
`significance.band_of`; `db_queries.is_trusted`; `cross_bank_coherence.coherence_relation`,
`spread_expected`; `query_navigate.navigate`, `kappa_sem`, `build_refinement_guidance`. The architecture
document maps these; this one says what they mean.*

# ModelAtlas: Information Theory and the Thesis of a Deterministic Search

This document states the idea underneath ModelAtlas's search, in the language of information theory, and then
maps that idea to the code. Section 1 is a primer and needs no prior knowledge. Section 2 is the thesis.
Section 3 maps the thesis to the system, and says plainly which parts are live today and which are dormant until
the corpus is re-read.

Related documents: `docs/DESIGN.md` (theory and design), `docs/navigation.md` (the navigate engine),
`docs/coherence.md` (the coherence audit).

---

## 1. A Primer: Information, Surprise, Entropy and Gain

### 1.1 A fact and what it can tell us

A thermometer reads 39 degrees. The reading is a fact. Whether it means "fever" depends on what else we know
about the body. Information theory measures how much a fact narrows what could have been the case. It does not,
by itself, say what the fact means. Shannon set meaning aside on purpose: "The significant aspect is that the
actual message is one selected from a set of possible messages" (Shannon, 1948). Meaning has to come from the
structure of the problem. That split is the starting point of ModelAtlas: the measure comes from information
theory, the meaning comes from structure (Section 2.1).

### 1.2 Information is surprise: −log P

An event that was nearly certain tells us almost nothing when it happens. An event that was very unlikely tells
us a great deal. The measure that captures this is

```
I(x) = −log P(x)        (self-information, or "surprise")
```

with the logarithm usually taken base 2, so the unit is the bit.

- P(x) = 1 gives I = 0. A certain event carries no information.
- P(x) = 1/2 gives I = 1 bit. One fair coin flip.
- P(x) = 1/1024 gives I = 10 bits. Rarer means more informative.

Two facts follow. Information is a property of an outcome relative to what was expected, not of the outcome
alone. And independent events add: the surprise of two independent events is the sum of their surprises,
because probabilities multiply and the logarithm turns a product into a sum.

### 1.3 Entropy: the expected surprise

Before an outcome is known, we can ask how surprised we expect to be. That is the **entropy** of the distribution
over outcomes:

```
H = Σ  p_i · (−log p_i)
```

Entropy is the average self-information, and it measures how much we still do not know. It is largest when the
outcomes are equally likely, and it is zero when one outcome is certain. For a yes/no question with the answer
"yes" at proportion p, the binary entropy is

```
H(p) = −p·log p − (1−p)·log(1−p)
```

It peaks at p = 1/2. A question whose answer is already nearly known (p near 0 or 1) is worth almost nothing to
ask. A question that splits the possibilities evenly is worth the most.

### 1.4 Information gain, and compression

**Information gain** is the reduction in entropy that an observation buys: what we did not know before, minus
what we still do not know after. A question has a gain, and the best question is the one with the largest gain.
Asking it is the shortest route from "tangled" to "resolved".

The same quantity can be read as **compression**. If learning one thing resolves a whole cluster of other things,
the description of the situation got shorter. We call this marginal coverage, written **κ**: how much of what is
still open a single move covers. Two properties make κ useful:

- It is **marginal**. κ is measured against what is already resolved, not in a vacuum. After the first useful
  move, the next move's κ is measured against what remains.
- It **diminishes**. Overlapping coverage saturates, so each further move gains less. That saturation is why a
  greedy choice (take the biggest gain, then the next) works well.

Surprise and gain are the same quantity (information) used in two roles. Surprise is the information carried by
an *object*: how far it stands from expectation. Gain is the information that an *action* would buy: how far it
shrinks the remaining uncertainty. The thesis in Section 2 depends on keeping those two roles apart.

---

## 2. The ModelAtlas Thesis

ModelAtlas is a **deterministic, not statistical, meaning-seeking search**. It is a navigable network of roughly
51,000 HuggingFace models (the ingested corpus; HuggingFace's full universe is far larger). Its claim is that the question "which model do I want" can be answered by
information-theoretic computation over structure that was read from the models, with no learned embedding, no
gradient, and no sampled ranking.

### 2.1 Meaning is structure

A model is located, not embedded. Its position is a set of **signed coordinates across eight banks**
(ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY, LINEAGE, DOMAIN, QUALITY, TRAINING), each a signed
hierarchy with a zero state, plus a set of **anchors**, which are discrete, named facts about the model
("Java-code", "GGUF", "instruction-tuned"). Both are observed or stated facts.

- A signed position `(sign, depth)` expresses proximity. A 3B model is *close* to a 7B model, which a flat
  category cannot say. The zero state of each bank is the mode of what people ask for, so most queries resolve
  near the origin.
- Anchors share a dictionary. Similarity between two models arises from overlap of anchors, not from a trained
  vector space.
- Everything that places a model is an inspectable fact with a source. Nothing is fit.

This is the sense in which structure supplies meaning. The measure of how informative a fact is comes from
information theory (Section 1). What the fact means comes from where it sits in the bank hierarchies and which
anchors it carries. The instrument reports; the structure interprets.

### 2.2 Surprise ranks, gain chooses

The search computes one thing, information (−log P), in two roles.

**Surprise ranks.** A model's **surprise** is its self-information: the −log P of the anchors it warrantedly
carries, relative to how common those anchors are across the corpus. A model that carries rare, warranted
anchors stands far from expectation. It is notable. A model that carries only common ones is merely popular. Surprise
is a property of the *object*, and it orders what is worth showing. This replaces popularity-style signals
(download counts, PageRank boosts, rare-anchor bonuses), which were crude proxies for the same thing.

**κ_sem chooses.** The **κ_sem** of a question is its information gain over the live residual: how much asking
it collapses the remaining uncertainty about *which model the person actually wants*. It is a property of the
*action*. The principled form is the reduction in the residual's significance-weighted entropy. For a binary
question that is `H(W_yes / W)`, maximal at the balanced *weighted* split, where the weights are significance
rather than raw counts. "Semantic" means the residual is the space of distinctions that separate the
actually-useful models. κ_sem is **marginal and re-flowing**: each answer collapses part of the space, and the
next question's gain is measured against what is left. It is therefore submodular, apart from a **bridge**
question that severs two previously tangled clusters, which is the largest single jump.

The two roles never swap. Surprise orders the objects. κ_sem selects the move. The refinement loop maximizes
κ_sem. It does not maximize surprise, and ranking does not use κ_sem.

### 2.3 The "ask": what do you actually want to know?

A query is often under-specified. A statistical system hides that: it returns a confident-looking ranking whose
tail it cannot justify. ModelAtlas does the opposite.

A deterministic engine knows exactly which dimensions its own answer is silent on. When the query is ambiguous,
the system **does not fake a ranking**. It computes the question whose answer would most collapse the residual
uncertainty, the max-κ_sem question, and asks it. This is the Jeeves epistemology: the right response to
ambiguity is the one question that most reduces it, and "what do you actually *want* to know?" is not a
rhetorical flourish but a computation, namely information gain. It is deterministic (the same residual always
yields the same question) and not sampled.

The same honesty applies when no question can help. A query that supplies nothing to order by is reported as
`ranking_degraded` rather than letting the caller trust an arbitrary first result.

### 2.4 The knowable/inferable fence

All of this is only as good as its evidence. The governing line (R5) separates the **knowable** (stated,
source-anchored, warranted) from the **inferable** (what follows, held as a proposal with its warrant, never
written as fact).

- Only **observed** or **stated** facts count as evidence. Observed means read directly from `config.json` or
  safetensors metadata. Stated means set by the author: tags, `pipeline_tag` as capability, card front matter and
  the card facts the encoder admits.
- **Inferred** facts (a parameter count parsed from a model name, a task read as an architecture, name and tag
  patterns, popularity guesses) are held as proposals. They may still help *match* a query. They are never
  promoted to evidence for surprise or coherence.
- **Trust is exactly this:** a fact is trusted when it carries a `reader_version` (a trusted reader stamped it)
  **and** has not been superseded (R34, R36). A re-read that replaces a fact retracts the old one so it stops
  counting.

The fence is what makes the answer *known* rather than *approximated*. Surprise computed over a guessed anchor
would be a confident number about something nobody observed. With the fence, every unit of information in the
ranking traces to a stated or observed fact. QUALITY is derive-only for the same reason: it is computed from
significance, never written from a popularity guess (R35).

---

## 3. How the Thesis Maps to the System

### 3.1 The five-factor navigate

`navigate_models` scores each candidate as a product of five named, bounded, neutral-valued factors (R26):

```
final = bank_alignment · anchor_relevance · seed_similarity · coherence · surprise_factor
```

| Factor | Role in the thesis | Evidence class |
|---|---|---|
| `bank_alignment` | Does the model's signed position match the direction asked for on each bank. Presence-based: an absent position is penalized, a warranted zero is neutral. | Query match, not trust-gated |
| `anchor_relevance` | IDF-weighted overlap with the anchors the query prefers or requires. | Query match, not trust-gated |
| `seed_similarity` | Anchor-set overlap with a model the query names as similar. | Query match, not trust-gated |
| `coherence` | A stored per-model reading of cross-bank coherence. A query-relevant *additive* relation lifts, an *overruled* or *unsettled* one lowers, clamped to [0.5, 1.5]. Mere disagreement is neutral. | Evidence, trust-fenced |
| `surprise_factor` | Bounded saturating lift of surprise: `1 + K·s/(s + C)`, neutral at 0, so no single near-zero-probability model erases the others. | Evidence, trust-fenced |

The first three *surface* candidates that fit the query on whatever positions exist, so they keep working on the
current corpus. The last two *claim* significance and quality, so they ride the trust fence. Surprise is the
ranking role of Section 2.2. Coherence reads a precomputed, stored reading (R27); there is no per-query graph
spread.

### 3.2 The κ_sem refine loop

`navigate_models` also returns a `refine` block (DESIGN §4.5, R30). Its priority is deliberate. The two
pre-cases come first because they are cheaper truths: `scope_unfiltered` (no filter, so the window is a slice of
the whole corpus) and `ranking_degraded` (nothing to order by). After them the system surfaces the **max-κ_sem
question** across unconstrained bank axes and splitting anchors.

- An **axis** question scores `kappa_sem_buckets` (Σ −p·log2 p) over the buckets its options name.
- An **anchor** question scores the binary `kappa_sem(c, n) = H(c/n)` of a splitting anchor.
- The higher of the two is asked, with an exact tie going to the axis. A bank whose κ_sem is 0 (every counted
  result in one bucket, so the answer gains nothing) is dropped. Options are derived from the window's observed
  range, never offered in a direction no result occupies.

The caller merges the chosen option into the arguments already sent and re-calls until the question is empty.
That is the marginal, re-flowing loop of Section 2.2: each pass measures gain against the residual that remains.

### 3.3 The trust fence in code

The gate is composite: `reader_version is not None AND status != 'superseded'` (R36). The extraction layer tags
each emitted fact with its basis (observed, stated, inferred), and the write path (`ingest_model`) stamps
`reader_version` only on the knowable ones. Re-ingest retracts superseded rows by marking them rather than
deleting. The evidence consumers (quality, graph lineage and anchors, cross-bank coherence) exclude superseded
rows. This is the R5 line made exact.

### 3.4 What is live and what is dormant

This must be stated plainly. The thesis is fully specified and the structure is built, but its evidence factors
are **dormant on today's corpus**.

- The live corpus is legacy: it carries no trusted anchors and no stored coherence readings. Until the
  re-read, `surprise_factor` and `coherence` are neutral (1.0) for every model, so the effective score is
  `bank_alignment · anchor_relevance · seed_similarity`.
- The five-factor refactor removed the old popularity-style soft layer. On the legacy corpus that layer was a
  crude stand-in for significance and diversity, so removing it cost some ranking quality there. That cost was
  accepted as transitional dormancy (R29): the eval moved from 139 to 135 of 143 and is to be re-checked after
  the re-read.
- The **re-read** is what activates the evidence. A trusted reader re-ingests the corpus, stamps the knowable
  facts, and the derive pass computes significance, QUALITY and the coherence readings. Only then does surprise
  rank the notable above the merely popular, and does coherence lift the weird-but-right model. Until that
  re-read, `ranking_degraded` is the honest report for queries with no preferred anchors.
- The κ_sem refine loop is **live now**: it reads the returned window's own bucket structure and does not depend
  on the trusted evidence. What is dormant is the *significance weighting* of its mass, which the principled form
  of κ_sem calls for. Until significance exists, the weighting is the crude count-based approximation.

---

## References

- C. E. Shannon, "A Mathematical Theory of Communication", 1948.
- W. Weaver, "Recent Contributions to the Mathematical Theory of Communication", 1949. Information must not be
  confused with meaning.
- Project rulings: R5 (knowable vs inferable), R25 (surprise ranks, κ_sem chooses), R26 to R28 (five-factor
  navigate, coherence), R29 (accepted dormancy), R30 (refine chooses max-κ_sem), R34 to R36 (the trust fence).
  Recorded in `docs/internal/rulings.md`.

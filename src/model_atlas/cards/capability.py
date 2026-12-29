r"""Capability: what the card says the model can do and is for (topology §3 CAPABILITY, INTENDED_USE).

`read_capability(context, *, roster, observations)` is the capability / intended-use channel reader, the card's
analogue of the Story Engine's `profile_reading` / `intervention_reading` family. It reads *within one contextual
object* of the card (`units.Context`), and returns the card analogue of `empty_read()`:

    {"statements": [Statement, ...], "relations": [Relation, ...], "residuals": [Residual, ...]}

It reads two artifact relationships, each with the independent dimensions of `statement.Literal`:

- `supports`: a capability. Polarity, modality, attribution and condition are separate: "does not support video"
  (negative), "video support is planned" (positive, planned), "supports vision only when the projector is loaded"
  (positive, condition "only when the projector is loaded"), "may support" (possible). A capability the card says
  nothing definite about is no `supports` statement at all: "video has not been tested" is read as the
  evaluation-status claim `evaluated_on` (negative), which leaves the capability unknown.
- `intended_for`: an application. Intended ("designed for"), recommended ("ideal for"), discouraged ("should not be
  used for": negative, recommended) and excluded ("out of scope": negative, asserted) are distinct readings;
  "must not be used for" is negative and necessary.

Operands stay OPEN: the value of a statement is the exact literal the source gives ("automatic chord transcription"),
never mapped to a vocabulary. What a source says but this reader cannot settle becomes a typed `Residual`, never a
guess.

Meaning is read from grammar and structure, not from a word list. The mechanism is the Story Engine's:

- a *governing predicate* (`governed_relationships`): a heading ("Supported inputs", "Unsupported inputs",
  "Out-of-Scope Use"), a lead-in ("Supports:") or an introducing sentence ("The model supports the following:")
  supplies the predicate, polarity and modality to its members, and the list supplies extent and operands. A
  member that is itself a clause keeps its own grammar. A fragment ("Documents") takes the governing predicate;
- *role-first open operands* (`typed_operand`): the verb group says what the clause establishes, the operand is
  whatever the source supplies in that slot;
- a *condition* attaches to the capability it governs (`CONDITION` relation and `Literal.condition`), never as an
  independent fact, and a *contrast* ("Unlike the base model, ...") is a `CONTRAST` relation.

Subject binding. Every statement's subject is bound by `binding.bind_subject` over the `roster`; nothing here
assumes `this_model`. A clause with no subject of its own ("Supports multilingual chat", a list item) is spoken in the
voice of the card, so it is bound as the deictic "this model" (the `frame`, when given, sets that voice to the
artifact a copied section describes). "The base model supports vision" binds to the parent and stays on the parent;
"the model supports vision" in a card that establishes a parent and the model binds to neither, and is an
UNRESOLVED_REFERENCE residual with both candidates. Derivation licenses no inheritance: nothing here reads lineage to
move a claim. A *stated* inheritance ("inherits the base model's vision support") is itself evidence and is read as a
claim of the card on the model it is stated about, rule `capability:stated-inheritance`.

The reader reads only contexts that can disclose a capability or an intended use: those whose candidate functions
include CAPABILITY or INTENDED_USE. A clause that grammar does not warrant is left to the other readers; it is a
residual only when it carries a capability cue ("supports", "capable of") and the context is resolved to this reader's
functions.

Optional arguments (all keyword-only) refine the reading when the orchestrator holds them:
`units` the `units.Unit`s the context governs (`ContextReading.units_in`); without them the reader cuts the context's
blocks into sentences itself. `frame` is `binding.frame_of(...)` for the context. `parent` is the context the
governing predicate may be inherited from (a list's introducing sentence names no function; its section's heading
does).

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules
`binding`, `observations`, `participants`, `relations`, `statement` and `units`, with `contract` and `standing`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject, stated_inheritance
from .observations import Observation
from .participants import ARTIFACT_KINDS, Roster
from .relations import Operand, Relation, Residual
from .statement import Literal, Rule, Statement
from .units import LOCAL_KIND, Context, Unit, sentence_cuts

FAMILY = "capability"
RULE_VERSION = "1"
READ_FUNCTIONS: frozenset[str] = frozenset({"CAPABILITY", "INTENDED_USE"})
"""The topology functions this reader reads. A context that cannot disclose either is not read."""

_Span = tuple[int, int]
_PLACEHOLDER = "\ufffc"
"""Stands for the operands of a governing sentence, so that the clause grammar can read the predicate alone."""

_EDGE_LEAD = " \t\r\n*_`\"\u201c\u201d\u2018:;,"
_EDGE_TRAIL = " \t\r\n*_`\"\u201c\u201d\u2018.,;:!?"

_ADV = (
    r"(?:(?:natively|fully|officially|currently|yet|also|still|really|directly|generally|typically|explicitly|"
    r"simply|even|already|now|presently|additionally|actually|primarily|mainly|mostly|both|just|further)\s+)*"
)

# Auxiliary groups: (name, polarity, modality, pattern). A match names the polarity and modality the clause is put in.
_AUX_TABLE: tuple[tuple[str, str, str, str], ...] = (
    (
        "neg",
        "negative",
        "asserted",
        r"(?:does|do|did)\s+not|doesn['\u2019]t|don['\u2019]t|didn['\u2019]t|cannot|can\s+not|can['\u2019]t|"
        r"(?:is|are)\s+(?:not|never)\s+(?:able|capable)\s+(?:of|to)|never|could\s+not|couldn['\u2019]t",
    ),
    (
        "nplan",
        "negative",
        "planned",
        r"(?:will|shall)\s+not|won['\u2019]t|(?:is|are)\s+not\s+(?:planned|expected|going)\s+to|"
        r"(?:does|do)\s+not\s+plan\s+to|(?:has|have)\s+no\s+plans?\s+to",
    ),
    (
        "plan",
        "positive",
        "planned",
        r"will|shall|(?:is|are)\s+(?:planned|expected|scheduled|set|going|slated)\s+to|(?:plans?|planning|planned)\s+to|"
        r"(?:is|are)\s+(?:currently\s+)?(?:working\s+on|about\s+to)",
    ),
    ("pnot", "negative", "possible", r"(?:may|might)\s+not"),
    ("poss", "positive", "possible", r"may|might|could"),
    ("abil", "positive", "asserted", r"can|(?:is|are)\s+(?:able|capable)\s+(?:of|to)"),
)
_AUX_DIMENSIONS = {name: (polarity, modality) for name, polarity, modality, _ in _AUX_TABLE}
_AUX = "|".join(f"(?P<{name}>{pattern})" for name, _, _, pattern in _AUX_TABLE)

_SUPPORT_ADJECTIVES = frozenset(
    {
        "native",
        "built-in",
        "builtin",
        "official",
        "full",
        "first-class",
        "limited",
        "experimental",
        "basic",
        "better",
        "improved",
        "additional",
        "extended",
        "enhanced",
        "new",
        "future",
        "any",
        "more",
        "great",
        "good",
        "strong",
    }
)
_NOT_A_CAPABILITY_NOUNS = frozenset(
    {"community", "technical", "customer", "commercial", "vendor", "enterprise", "professional", "user", "tech", "hardware"}
)

_AUTHORIAL = frozenset(
    {"we", "i", "us", "our team", "the authors", "the author", "the developers", "the maintainers", "the team", "the creators"}
)
_GENERIC = frozenset(
    {"you", "users", "user", "one", "anyone", "everyone", "people", "developers", "developer", "researchers", "researcher"}
)
_COPULAR_THIS = re.compile(r"^(?:this|it)\s+(?:is|was)\s+(?:an?|the)\s+[\w\s/.-]{1,80}?\s+(?:that|which)$")
_FUTURE_VERSION = re.compile(
    r"^(?:(?:a\s+)?future|later|upcoming|next|newer|subsequent)\s+(?:versions?|releases?|updates?|iterations?|checkpoints?)$"
)
_ARTIFACT_NOUN = (
    r"(?:model|version|release|checkpoint|quant|quantization|quantisation|merge|repo|repository|adapter|variant|build|"
    r"fine-?tune|finetune|conversion|port|weights?)s?"
)
_DEMONSTRATIVE = re.compile(rf"^(?:this|these|our|the\s+present)\s+(?:[\w-]+\s+){{0,3}}?{_ARTIFACT_NOUN}$")
_PARENT_ROLE = re.compile(rf"^the\s+(?:[\w-]+\s+)?(?:base|original|parent|source|upstream)\s+(?:[\w-]+\s+)?{_ARTIFACT_NOUN}$")
_DISCOURSE = re.compile(
    r"^(?:(?:however|also|additionally|note\s+that|note|currently|importantly|but|and|so|thus|therefore|moreover|"
    r"furthermore|finally|in\s+addition|that\s+said|unfortunately|notably|nevertheless|still|yet|overall)\b[,:]?\s*)+",
    re.IGNORECASE,
)
_TRAILING_ADVERBS = re.compile(
    r"(?:\s+(?:natively|fully|officially|currently|also|still|really|directly|generally|typically|explicitly|simply|"
    r"even|already|now|presently|actually|primarily|mainly|mostly|just))+$",
    re.IGNORECASE,
)
_OWN_VOICE = re.compile(
    r"^(?:we|i|the\s+authors?|the\s+developers?|the\s+maintainers?|the\s+team|our\s+team|this\s+(?:model\s+)?card|"
    r"the\s+(?:model\s+)?card|the\s+creators?)$",
    re.IGNORECASE,
)

_FOLLOWING = re.compile(r"^(?:the\s+)?following\b|^these\b|^as\s+follows\b|^below\b|^the\s+items?\s+below\b", re.IGNORECASE)
_SUBORDINATE = re.compile(r"\b(?:that|which|who|whose|how|where)\b", re.IGNORECASE)
_CUE = re.compile(r"\b(?:supports?|supported|supporting|unsupported|capable\s+of|able\s+to)\b", re.IGNORECASE)

# Condition: a clause tail that says what must hold ("only when ...", "if ...", "unless ..."). `only for/in/on` is a
# restriction of the operand, not a condition, and is not cut.
_CONDITION_TAIL = re.compile(
    r"(?:(?P<paren>\(\s*)|[,\u2014\u2013]\s*|-\s+|\s+)(?:(?:but|and)\s+)?"
    r"(?P<cond>(?:only\s+(?:when|if|with|after|once|using|through|via|under|during|on\s+condition)\b|"
    r"(?:when|if|once|unless|provided(?:\s+that)?|as\s+long\s+as|so\s+long\s+as|assuming|whenever)\b).*)$",
    re.IGNORECASE | re.DOTALL,
)
_CONDITION_LEAD = re.compile(
    r"^(?P<cond>(?:only\s+(?:when|if)|when|if|once|unless|provided(?:\s+that)?|assuming|whenever)\b[^,]*),\s*(?P<rest>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_CONDITION_FRAGMENT = re.compile(
    r"^(?:only\s+(?:when|if|with|after|once|using|through|via|under|during)\b|(?:when|if|once|unless|provided)\b)",
    re.IGNORECASE,
)
_CONTRAST_LEAD = re.compile(
    r"^(?:unlike|in\s+contrast\s+(?:to|with)|as\s+opposed\s+to|compared\s+(?:to|with)|different\s+from)\s+"
    r"(?P<ref>[^,]+?),\s*(?P<rest>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_CONTRAST_TAIL = re.compile(
    r",\s*(?:unlike|in\s+contrast\s+(?:to|with)|as\s+opposed\s+to)\s+(?P<ref>[^,.]+?)\s*$", re.IGNORECASE
)
_ATTRIBUTION_LEAD = re.compile(r"^(?:according\s+to|per)\s+(?P<who>[^,]+?),\s*(?P<rest>.+)$", re.IGNORECASE | re.DOTALL)
_ATTRIBUTION_SAYS = re.compile(
    r"^(?P<who>[^,]{1,60}?)\s+(?:claims?|states?|says?|reports?|notes?|mentions?|advertises?|asserts?)\s+that\s+"
    r"(?P<rest>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_ATTRIBUTION_ADVERB = re.compile(
    r"^(?P<adv>reportedly|allegedly|purportedly|supposedly|reputedly)\s*,?\s+(?P<rest>.+)$", re.IGNORECASE | re.DOTALL
)

# Operand separators: a comma list always cuts; a bare "and"/"or" cuts only between two single-word operands.
_SEPARATOR = re.compile(
    r"\s*[,;]\s*(?:(?P<w1>and|or|as\s+well\s+as)\s+)?|\s+(?P<w2>and|or|as\s+well\s+as)\s+|\s*\b(?P<w3>and/or)\b\s*|\s+&\s+",
    re.IGNORECASE,
)

_SUPPORT = re.compile(
    rf"\b(?:(?P<aux>{_AUX})\s+{_ADV}(?P<v1>support(?:ing)?|handl(?:e|ing))|{_ADV}(?P<v2>supports|handles))\b\s*(?P<obj>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_HAVE_SUPPORT = re.compile(
    r"\b(?:(?P<neg>(?:has|have|had)\s+no|lacks?|(?:does|do)\s+not\s+(?:have|offer|provide|include)|(?:is|are)\s+without)|"
    r"(?P<pos>(?:has|have|offers?|provides?|includes?|adds?|ships\s+with|comes\s+with|features?)))\s+"
    r"(?:(?:native|built-in|builtin|official|full|limited|experimental|basic|any|first-class|great|good|strong)\s+)*"
    r"(?:support\s+(?:for|of)\s+(?P<o1>.+)|(?P<o2>.+?)\s+support)\s*[.!]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_PLAN_ADD = re.compile(
    r"\b(?:(?:plans?|planning)\s+to|(?:am|are|is)\s+(?:currently\s+)?(?:working\s+on|planning\s+to)|will|intends?\s+to|"
    r"hopes?\s+to|aims?\s+to)\s+(?:be\s+)?(?:add(?:ing)?|includ(?:e|ing)|introduc(?:e|ing)|enabl(?:e|ing)|"
    r"releas(?:e|ing)|bring(?:ing)?|ship(?:ping)?)\s+(?:(?:native|official|full)\s+)?"
    r"(?:support\s+(?:for|of)\s+(?P<o1>.+)|(?P<o2>.+?)\s+support)\s*[.!]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_BE_STATE = (
    r"is|are|was|were|will\s+be|will\s+not\s+be|won['\u2019]t\s+be|has\s+been|have\s+been|remains?|isn['\u2019]t|"
    r"aren['\u2019]t|wasn['\u2019]t|weren['\u2019]t|is\s+not|are\s+not"
)
_NOMINAL = re.compile(
    rf"(?:support\s+(?:for|of)\s+(?P<o1>.+?)|(?P<o2>.+?)\s+support)\s+(?P<be>{_BE_STATE})\s+{_ADV}(?P<state>.+?)\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_PASSIVE = re.compile(
    rf"(?P<pre>.+?)\s+(?P<be>{_BE_STATE})\s+{_ADV}(?P<neg>not\s+|never\s+)?{_ADV}(?P<un>un)?supported\b"
    r"(?:\s+(?:by|in|on|with)\s+(?P<agent>.+?))?\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_PLANNED_STATE = re.compile(
    r"^(?:planned|coming(?:\s+soon)?|upcoming|forthcoming|expected|on\s+the\s+roadmap|in\s+development|under\s+development|"
    r"being\s+(?:worked\s+on|developed|added)|a\s+work\s+in\s+progress|in\s+the\s+works|scheduled)\b",
    re.IGNORECASE,
)
_POSITIVE_STATE = re.compile(
    r"^(?:available|included|enabled|provided|implemented|built[- ]in|native|supported|present)\b", re.IGNORECASE
)
_NEGATIVE_STATE = re.compile(
    r"^(?:not\s+(?:yet\s+)?(?:available|supported|implemented|included|enabled|provided|possible|present)|unavailable|"
    r"missing|absent|lacking|disabled|unsupported)\b",
    re.IGNORECASE,
)
_STATUS_PASSIVE = re.compile(
    r"(?P<pre>.+?)\s+(?:(?:has|have|had|is|are|was|were)\s+(?:not|never)|(?:hasn|haven|isn|aren|wasn)['\u2019]t|"
    r"(?:is|are|has|have)\s+yet\s+to)\s+(?:yet\s+)?(?:been\s+|be\s+)?"
    r"(?:tested|evaluated|validated|verified|benchmarked|assessed)\b"
    r"(?:\s+(?:on|with|for|against|in|using)\s+(?P<obj>.+?))?\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_STATUS_ACTIVE = re.compile(
    r"\b(?:we|i)\s+(?:have|has|did|do)\s*(?:not|n['\u2019]t)\s+(?:yet\s+)?(?:tested|evaluated|validated|verified|benchmarked)\s+"
    r"(?P<obj>.+?)\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_STATUS_ADJECTIVE = re.compile(
    r"(?P<pre>.+?)\s+(?:is|are|remains?)\s+(?:currently\s+)?(?:untested|unverified|unevaluated)\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_INTENT_VERB = (
    r"(?:intended|designed|meant|built|made|created|aimed|optimi[sz]ed|tailored|geared|specialized|specialised|purpose-built)"
)
_FIT_VERB = r"(?:(?:well[- ])?suited|suitable|appropriate|ideal|perfect|great|good|recommended|best(?:\s+suited)?|useful|fit)"
_INTENDED = re.compile(
    rf"\b(?:(?:is|are|was|were)\s+)?(?:(?P<neg>not|never)\s+)?{_ADV}(?P<v>{_INTENT_VERB})\s+"
    r"(?P<prep>for|to\s+be\s+used\s+(?:for|as|in)|to|toward|towards)\s+(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_FITTING = re.compile(
    rf"\b(?:(?:is|are|was|were)\s+)?(?:(?P<neg>not|never)\s+)?{_ADV}(?:(?P<un>unsuitable|inappropriate)|(?P<v>{_FIT_VERB}))\s+"
    r"(?:for|as)\s+(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_USED = re.compile(
    r"\b(?P<m>cannot|can['\u2019]t|can\s+not|can|may\s+not|may|might|could|should\s+not|shouldn['\u2019]t|should|must\s+not|"
    r"mustn['\u2019]t|must|shall\s+not|will\s+not|won['\u2019]t)\s+"
    rf"{_ADV}be\s+(?:used|utili[sz]ed|deployed|applied)\s+(?:for|as|in|to)\s+(?P<obj>.+)$|"
    rf"\b(?:is|are)\s+(?P<neg2>not\s+)?{_ADV}(?:to\s+be\s+)?used\s+(?:for|as|in)\s+(?P<obj2>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_USE_DIRECTIVE = re.compile(
    r"^(?:(?P<who>you|users?|one|developers?|everyone|people)\s+)?(?:(?P<m>do\s+not|don['\u2019]t|should\s+not|"
    r"shouldn['\u2019]t|must\s+not|mustn['\u2019]t|never|should|must|may\s+not|may|cannot|can\s+not|can['\u2019]t|can|could|"
    r"might)\s+)?use\s+(?P<tgt>this\s+model|the\s+model|it|this|these\s+weights|this\s+checkpoint)\s+(?:for|to|as|in)\s+"
    r"(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_USE_ENUMERATION = re.compile(
    r"^(?P<head>(?:[\w&-]+\s+){0,3}?(?:use[- ]cases?|uses?|applications?))\s*(?:include|includes|are|is|:)\s*:?\s*(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_OUT_OF_SCOPE = re.compile(
    r"^(?P<obj>.+?)\s+(?:is|are)\s+(?:considered\s+)?(?:out[- ]of[- ]scope|outside\s+(?:of\s+)?(?:the\s+)?(?:intended|scope))\b.*$",
    re.IGNORECASE | re.DOTALL,
)
_NOT_RECOMMENDED = re.compile(
    r"^(?P<pre>.+?)\s+(?:is|are)\s+(?P<neg>not|never)\s+(?P<v>recommended|advised|intended|suitable|appropriate)\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_INHERITED_NOUN = re.compile(r"\b(?:support|capabilit(?:y|ies)|abilit(?:y|ies)|features?|skills?|modalit(?:y|ies))\b", re.IGNORECASE)
_INHERITS = re.compile(
    r"\b(?:inherit(?:s|ed|ing)?|retain(?:s|ed|ing)?|keeps?|preserve[sd]?|carr(?:y|ies|ied)\s+over)\s+(?:all\s+of\s+)?"
    r"(?:the\s+)?(?:base|original|parent|source|upstream)(?:\s+model)?(?:['\u2019]s)?\s+(?P<obj>.+?)\s*[.!]?$",
    re.IGNORECASE | re.DOTALL,
)
_ABILITY_AUX = (
    r"(?P<anm>cannot|can\s+not|can['\u2019]t|(?:is|are)\s+(?:not|never)\s+(?:able|capable)\s+(?:of|to)|could\s+not|"
    r"couldn['\u2019]t)|(?P<apos>can|(?:is|are)\s+(?:able|capable)\s+(?:of|to))"
)
_ABILITY_DIMENSIONS = {
    "anm": ("negative", "asserted"),
    "apos": ("positive", "asserted"),
}
_ABILITY = re.compile(
    rf"\b(?:{_ABILITY_AUX})\s+{_ADV}(?!be\b)(?P<vp>[a-z][\w-]*(?:\s+.+)?)$", re.IGNORECASE | re.DOTALL
)
_HEADER_PIPELINE = re.compile(r"(?m)^pipeline_tag\s*:\s*(?P<v>\S.*?)\s*$")


# ---------------------------------------------------------------------------------------------------
# Governing predicates
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Governor:
    """The predicate a heading, lead-in or introducing sentence supplies to its members.

    `predicate` is `supports`, `intended_for` or `evaluated_on`; `polarity`, `modality` are as `Literal`. `rule` names
    the construction that supplied it. `subject` is the mention the introducing sentence names ("the base model"), or
    "" when it names none and the members are spoken in the card's voice.
    """

    predicate: str
    polarity: str
    modality: str
    rule: str
    subject: str = ""


_HEADING_NOISE = re.compile(r"[^\w\s&/'\u2019-]")
_NUMBERING = re.compile(r"^\d+[.)]\s*")


def _phrase(text: str) -> str:
    plain = _HEADING_NOISE.sub(" ", text.casefold())
    return " ".join(_NUMBERING.sub("", plain.strip()).split())


_PLANNED_NOUNS = r"(?:support|capabilit(?:y|ies)|features?|modalit(?:y|ies)|inputs?|outputs?|tasks?|languages?|formats?|enhancements?)"
_HEADING_RULES: tuple[tuple[re.Pattern[str], Governor], ...] = tuple(
    (re.compile(pattern), governor)
    for pattern, governor in (
        (
            r"^(?:untested|not\s+(?:yet\s+)?(?:tested|evaluated|validated|verified))\b",
            Governor("evaluated_on", "negative", "asserted", "heading-untested"),
        ),
        (
            rf"^(?:planned|upcoming|future|forthcoming)\s+(?:[\w-]+\s+)?{_PLANNED_NOUNS}$|^coming\s+soon$",
            Governor("supports", "positive", "planned", "heading-planned"),
        ),
        (
            r"^(?:unsupported|not\s+(?:yet\s+|currently\s+)?supported|non-supported)\b"
            r"|^(?:what|things)\s+(?:this\s+model|the\s+model|it)\s+(?:does\s+not|doesn't|cannot|can't|can\s+not)\s+(?:support|do|handle)\b",
            Governor("supports", "negative", "asserted", "heading-unsupported"),
        ),
        (
            r"^supported\b|^supports?$|^(?:what|things)\s+(?:this\s+model|the\s+model|it)\s+(?:supports|can\s+do|handles)\b"
            r"|^(?:(?:key|core|main|model|supported|input|output)\s+)*(?:capabilit(?:y|ies)|abilit(?:y|ies)|modalit(?:y|ies)|skills)$",
            Governor("supports", "positive", "asserted", "heading-supported"),
        ),
        (
            r"\bout[- ]of[- ]scope\b|\bnot\s+intended\b|\bnot\s+designed\b|\bnot\s+meant\b",
            Governor("intended_for", "negative", "asserted", "heading-out-of-scope"),
        ),
        (
            r"\b(?:misuse|malicious\s+use|prohibited|forbidden|disallowed)\b",
            Governor("intended_for", "negative", "necessary", "heading-prohibited"),
        ),
        (
            r"\b(?:discouraged|not\s+recommended|unsuitable|inappropriate|uses?\s+to\s+avoid|should\s+not\s+be\s+used)\b",
            Governor("intended_for", "negative", "recommended", "heading-discouraged"),
        ),
        (
            r"^(?:recommended|best|ideal|suitable|good)\s+(?:for|uses?|use[- ]cases?|applications?)$",
            Governor("intended_for", "positive", "recommended", "heading-recommended"),
        ),
        (
            r"^(?:(?:intended|direct|downstream|primary|main|typical|target|common|potential|example|suggested|key|supported)\s+)*"
            r"(?:uses?|use[- ]cases?|applications?)$|^(?:intended|designed|built)\s+for$",
            Governor("intended_for", "positive", "asserted", "heading-intended"),
        ),
    )
)


def heading_governor(text: str) -> Governor | None:
    """The governing predicate a heading or lead-in label supplies, or None.

    A heading that also names limitations ("Intended Uses & Limitations") is mixed and supplies none: its members'
    functions are not settled by the heading alone.
    """
    phrase = _phrase(text)
    if not phrase or "limitation" in phrase:
        return None
    for pattern, governor in _HEADING_RULES:
        if pattern.search(phrase):
            return governor
    return None


# ---------------------------------------------------------------------------------------------------
# Clause grammar: one clause, cut into a predicate, a subject, operands and the dimensions
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Core:
    """What a construction established in a clause, as spans of the clause text.

    `subject` is the text before the construction's verb group (None when the clause has none). `object_first` marks
    a construction whose `subject` span may in fact be its operand ("Video is not supported"); the reader decides
    from the roster. `strong` marks a construction that names a capability or an application outright.
    """

    predicate: str
    polarity: str
    modality: str
    obj: _Span | None
    rule: str
    subject: _Span | None = None
    object_first: bool = False
    strong: bool = True
    subject_text: str = ""
    inheritance: bool = False


@dataclass(frozen=True)
class _Parsed:
    """A clause read: the construction plus the condition, contrast and attribution the clause wraps around it."""

    core: _Core
    condition: _Span | None = None
    contrast: _Span | None = None
    attribution: str = ""
    attribution_span: _Span | None = None


def _tidy(text: str, lo: int, hi: int) -> _Span:
    """Tighten `[lo, hi)` past whitespace, markup and edge punctuation."""
    while lo < hi and text[lo] in _EDGE_LEAD:
        lo += 1
    while hi > lo and text[hi - 1] in _EDGE_TRAIL:
        hi -= 1
    return lo, hi


def _span_of(text: str, match: re.Match[str], group: str, lo: int = 0) -> _Span | None:
    start, end = match.span(group)
    if start < 0:
        return None
    start, end = _tidy(text, start + lo, end + lo)
    return (start, end) if start < end else None


def _word_count(text: str, span: _Span) -> int:
    return len(text[span[0] : span[1]].split())


def _strip_support_noun(text: str, span: _Span) -> _Span:
    """Drop a trailing head noun "support" and leading qualifiers from a compound ("native vision support")."""
    lo, hi = span
    body = text[lo:hi]
    if body.casefold().endswith(" support"):
        hi = lo + len(body) - len(" support")
    while True:
        first = text[lo:hi].split(None, 1)
        if len(first) == 2 and first[0].casefold() in _SUPPORT_ADJECTIVES:
            lo = text.index(first[1], lo + len(first[0]))
        else:
            break
    return _tidy(text, lo, hi)


def _aux_dimensions(match: re.Match[str]) -> tuple[str, str]:
    for name, dimensions in _AUX_DIMENSIONS.items():
        if match.group(name) is not None:
            return dimensions
    return "positive", "asserted"


def _core_status(text: str) -> _Core | None:
    found = _STATUS_PASSIVE.fullmatch(text)
    if found is not None:
        obj = _span_of(text, found, "obj")
        pre = _span_of(text, found, "pre")
        if obj is not None:
            return _Core("evaluated_on", "negative", "asserted", obj, "evaluation-status", pre)
        return _Core("evaluated_on", "negative", "asserted", None, "evaluation-status", pre, object_first=True)
    found = _STATUS_ADJECTIVE.fullmatch(text)
    if found is not None:
        return _Core("evaluated_on", "negative", "asserted", None, "evaluation-status", _span_of(text, found, "pre"), True)
    found = _STATUS_ACTIVE.search(text)
    if found is not None:
        return _Core("evaluated_on", "negative", "asserted", _span_of(text, found, "obj"), "evaluation-status", None)
    return None


_LABEL = re.compile(r"(?P<label>[^:\n]{1,60}?)\s*:\s*(?P<obj>\S.*)", re.DOTALL)


def _core_label(text: str) -> _Core | None:
    """A label that is itself a governing predicate, with its operands after the colon ("**Not supported:** x")."""
    found = _LABEL.fullmatch(text)
    if found is None:
        return None
    label = found.group("label")
    governor = heading_governor(label) or sentence_governor(label)
    obj = _span_of(text, found, "obj")
    if governor is None or obj is None:
        return None
    return _Core(
        governor.predicate,
        governor.polarity,
        governor.modality,
        obj,
        f"label-{governor.rule}",
        subject_text=governor.subject,
    )


def _core_inherits(text: str) -> _Core | None:
    if stated_inheritance(text) is None:
        return None
    found = _INHERITS.search(text)
    if found is None:
        return None
    obj = _span_of(text, found, "obj")
    if obj is None or _INHERITED_NOUN.search(text[obj[0] : obj[1]]) is None:
        return None
    subject = _tidy(text, 0, found.start())
    return _Core(
        "supports",
        "positive",
        "asserted",
        _strip_support_noun(text, obj),
        "stated-inheritance",
        subject if subject[0] < subject[1] else None,
        inheritance=True,
    )


def _core_nominal(text: str) -> _Core | None:
    found = _NOMINAL.fullmatch(text)
    if found is None:
        return None
    obj = _span_of(text, found, "o1") or _span_of(text, found, "o2")
    if obj is None:
        return None
    obj = _strip_support_noun(text, obj)
    last = text[obj[0] : obj[1]].rsplit(None, 1)[-1].casefold() if obj[0] < obj[1] else ""
    if last in _NOT_A_CAPABILITY_NOUNS:
        return None
    be = " ".join(found.group("be").casefold().split())
    negated = "not" in be or "n't" in be or "n\u2019t" in be
    state = found.group("state")
    if be.startswith(("will", "won")):
        return _Core("supports", "negative" if negated else "positive", "planned", obj, "nominal-state")
    if _PLANNED_STATE.match(state):
        return _Core("supports", "negative" if negated else "positive", "planned", obj, "nominal-state")
    if _NEGATIVE_STATE.match(state):
        return _Core("supports", "positive" if negated else "negative", "asserted", obj, "nominal-state")
    if _POSITIVE_STATE.match(state):
        return _Core("supports", "negative" if negated else "positive", "asserted", obj, "nominal-state")
    return None


def _core_passive(text: str) -> _Core | None:
    found = _PASSIVE.fullmatch(text)
    if found is None:
        return None
    be = " ".join(found.group("be").casefold().split())
    negated = "not" in be or "n't" in be or "n\u2019t" in be
    if found.group("neg") is not None:
        negated = not negated
    if found.group("un") is not None:
        negated = not negated
    modality = "planned" if be.startswith("will") else "asserted"
    pre = _span_of(text, found, "pre")
    agent = _span_of(text, found, "agent")
    polarity = "negative" if negated else "positive"
    if agent is not None:
        return _Core("supports", polarity, modality, pre, "passive-supported", agent)
    return _Core("supports", polarity, modality, None, "passive-supported", pre, object_first=True)


def _core_have_support(text: str) -> _Core | None:
    found = _HAVE_SUPPORT.search(text)
    if found is None:
        return None
    obj = _span_of(text, found, "o1") or _span_of(text, found, "o2")
    if obj is None:
        return None
    subject = _tidy(text, 0, found.start())
    polarity = "negative" if found.group("neg") is not None else "positive"
    return _Core(
        "supports", polarity, "asserted", _strip_support_noun(text, obj), "have-support", subject if subject[0] < subject[1] else None
    )


def _core_plan(text: str) -> _Core | None:
    found = _PLAN_ADD.search(text)
    if found is None:
        return None
    obj = _span_of(text, found, "o1") or _span_of(text, found, "o2")
    if obj is None:
        return None
    subject = _tidy(text, 0, found.start())
    return _Core(
        "supports", "positive", "planned", _strip_support_noun(text, obj), "planned-addition", subject if subject[0] < subject[1] else None
    )


def _core_support(text: str) -> _Core | None:
    found = _SUPPORT.search(text)
    if found is None:
        return None
    polarity, modality = ("positive", "asserted") if found.group("aux") is None else _aux_dimensions(found)
    subject = _tidy(text, 0, found.start())
    subject_span = subject if subject[0] < subject[1] else None
    obj = _span_of(text, found, "obj")
    if obj is not None and _FOLLOWING.match(text[obj[0] : obj[1]]):
        obj = None
    return _Core("supports", polarity, modality, obj, "support-verb", subject_span)


def _core_ability(text: str) -> _Core | None:
    found = _ABILITY.search(text)
    if found is None:
        return None
    vp = _span_of(text, found, "vp")
    if vp is None or re.match(r"(?:support|handle)\b", text[vp[0] : vp[1]], re.IGNORECASE):
        return None
    polarity, modality = next(dims for name, dims in _ABILITY_DIMENSIONS.items() if found.group(name) is not None)
    subject = _tidy(text, 0, found.start())
    return _Core(
        "supports", polarity, modality, vp, "ability", subject if subject[0] < subject[1] else None, strong=False
    )


def _used_dimensions(modal: str) -> tuple[str, str]:
    key = " ".join(modal.casefold().replace("\u2019", "'").split())
    table = {
        "cannot": ("negative", "asserted"),
        "can't": ("negative", "asserted"),
        "can not": ("negative", "asserted"),
        "can": ("positive", "asserted"),
        "may not": ("negative", "necessary"),
        "may": ("positive", "possible"),
        "might": ("positive", "possible"),
        "could": ("positive", "possible"),
        "should not": ("negative", "recommended"),
        "shouldn't": ("negative", "recommended"),
        "should": ("positive", "recommended"),
        "must not": ("negative", "necessary"),
        "mustn't": ("negative", "necessary"),
        "must": ("positive", "necessary"),
        "shall not": ("negative", "necessary"),
        "will not": ("negative", "asserted"),
        "won't": ("negative", "asserted"),
        "do not": ("negative", "necessary"),
        "don't": ("negative", "necessary"),
        "never": ("negative", "necessary"),
    }
    return table.get(key, ("positive", "asserted"))


def _core_used(text: str) -> _Core | None:
    found = _USED.search(text)
    if found is None:
        return None
    if found.group("m") is not None:
        polarity, modality = _used_dimensions(found.group("m"))
        obj = _span_of(text, found, "obj")
    else:
        polarity = "negative" if found.group("neg2") is not None else "positive"
        modality = "asserted"
        obj = _span_of(text, found, "obj2")
    subject = _tidy(text, 0, found.start())
    return _Core("intended_for", polarity, modality, obj, "used-for", subject if subject[0] < subject[1] else None)


def _core_directive(text: str) -> _Core | None:
    found = _USE_DIRECTIVE.fullmatch(text)
    if found is None:
        return None
    modal = found.group("m")
    polarity, modality = _used_dimensions(modal) if modal is not None else ("positive", "recommended")
    return _Core(
        "intended_for",
        polarity,
        modality,
        _span_of(text, found, "obj"),
        "use-directive",
        None,
        subject_text=found.group("tgt"),
    )


def _core_intended(text: str) -> _Core | None:
    found = _INTENDED.search(text)
    if found is not None:
        polarity = "negative" if found.group("neg") is not None else "positive"
        subject = _tidy(text, 0, found.start())
        return _Core(
            "intended_for",
            polarity,
            "asserted",
            _span_of(text, found, "obj"),
            "intended-for",
            subject if subject[0] < subject[1] else None,
        )
    found = _FITTING.search(text)
    if found is not None:
        negative = found.group("neg") is not None or found.group("un") is not None
        subject = _tidy(text, 0, found.start())
        return _Core(
            "intended_for",
            "negative" if negative else "positive",
            "recommended",
            _span_of(text, found, "obj"),
            "fit-for",
            subject if subject[0] < subject[1] else None,
        )
    return None


def _core_enumeration(text: str) -> _Core | None:
    found = _USE_ENUMERATION.fullmatch(text)
    if found is None:
        return None
    governor = heading_governor(found.group("head"))
    if governor is None or governor.predicate != "intended_for":
        return None
    return _Core(
        "intended_for",
        governor.polarity,
        governor.modality,
        _span_of(text, found, "obj"),
        "use-enumeration",
        None,
    )


_CONSEQUENCE = re.compile(r"\b(?:therefore|thus|hence|consequently|so)\b,?\s+", re.IGNORECASE)
_FINITE = re.compile(r"\b(?:is|are|was|were|has|have|had|does|do|did|can|will|would|should|must)\b", re.IGNORECASE)


def _core_out_of_scope(text: str) -> _Core | None:
    """"X is out of scope": X is the operand when it is a noun phrase, not a clause that merely ends in one.

    A consequence ("..., and therefore using the model to generate such content is out-of-scope") is cut at its
    connective; what remains must carry no finite verb of its own, or the clause is left unread.
    """
    found = _OUT_OF_SCOPE.fullmatch(text)
    if found is None:
        return None
    lo, hi = found.span("obj")
    for cut in _CONSEQUENCE.finditer(text, lo, hi):
        lo = cut.end()
    lo, hi = _tidy(text, lo, hi)
    if lo >= hi or _FINITE.search(text, lo, hi) is not None:
        return None
    return _Core("intended_for", "negative", "asserted", (lo, hi), "out-of-scope", None)


def _core_scope(text: str) -> _Core | None:
    scope = _core_out_of_scope(text)
    if scope is not None:
        return scope
    found = _NOT_RECOMMENDED.fullmatch(text)
    if found is not None:
        pre = _span_of(text, found, "pre")
        verb = found.group("v").casefold()
        modality = "recommended" if verb in {"recommended", "advised"} else "asserted"
        return _Core("intended_for", "negative", modality, None, "not-recommended", pre, object_first=True)
    return None


_CONSTRUCTIONS = (
    _core_label,
    _core_status,
    _core_inherits,
    _core_enumeration,
    _core_scope,
    _core_directive,
    _core_intended,
    _core_used,
    _core_nominal,
    _core_plan,
    _core_have_support,
    _core_passive,
    _core_support,
    _core_ability,
)


def _construction(text: str) -> _Core | None:
    """The first construction (in the order of `_CONSTRUCTIONS`) that reads `text`, or None."""
    for read in _CONSTRUCTIONS:
        core = read(text)
        if core is not None:
            return core
    return None


@dataclass(frozen=True)
class _Wrapper:
    """The clause with its condition, contrast and attribution cut away: the text left, where it starts, what was cut."""

    text: str
    offset: int
    condition: _Span | None = None
    contrast: _Span | None = None
    attribution: str = ""
    attribution_span: _Span | None = None


def _unwrap(text: str) -> _Wrapper:
    """Cut the wrapping a clause may carry, outermost first: attribution, contrast, leading and trailing condition."""
    offset = 0
    attribution = ""
    attribution_span: _Span | None = None
    contrast: _Span | None = None
    condition: _Span | None = None

    def cut(lo: int, hi: int) -> None:
        nonlocal text, offset
        text = text[lo:hi]
        offset += lo

    cut(len(text) - len(text.lstrip()), len(text.rstrip()))
    found = _ATTRIBUTION_LEAD.match(text)
    if found is not None:
        if not _OWN_VOICE.match(found.group("who").strip()):
            attribution = found.group("who").strip()
            attribution_span = (offset + found.start("who"), offset + found.end("who"))
        cut(*found.span("rest"))
    else:
        found = _ATTRIBUTION_ADVERB.match(text)
        if found is not None:
            attribution = found.group("adv").casefold()
            attribution_span = (offset + found.start("adv"), offset + found.end("adv"))
            cut(*found.span("rest"))
        else:
            found = _ATTRIBUTION_SAYS.match(text)
            if found is not None and not _OWN_VOICE.match(found.group("who").strip()):
                attribution = found.group("who").strip()
                attribution_span = (offset + found.start("who"), offset + found.end("who"))
                cut(*found.span("rest"))
    found = _CONTRAST_LEAD.match(text)
    if found is not None:
        contrast = (offset + found.start("ref"), offset + found.end("ref"))
        cut(*found.span("rest"))
    else:
        found = _CONTRAST_TAIL.search(text)
        if found is not None:
            contrast = (offset + found.start("ref"), offset + found.end("ref"))
            cut(0, found.start())
    found = _CONDITION_LEAD.match(text)
    if found is not None:
        condition = (offset + found.start("cond"), offset + found.end("cond"))
        cut(*found.span("rest"))
    else:
        found = _CONDITION_TAIL.search(text)
        if found is not None:
            end = found.end("cond")
            if found.group("paren") is not None:
                close = text.find(")", found.start("cond"))
                end = close if close >= 0 else end
            lo, hi = _tidy(text, found.start("cond"), end)
            condition = (offset + lo, offset + hi)
            cut(0, found.start())
    return _Wrapper(text, offset, condition, contrast, attribution, attribution_span)


def _shift(span: _Span | None, offset: int) -> _Span | None:
    return None if span is None else (span[0] + offset, span[1] + offset)


def parse_clause(text: str) -> tuple[_Parsed, str] | None:
    """Read one clause. Returns the reading and the text its spans index, or None when no construction reads it.

    Every span in the reading is a range of `text`. A clause may be wrapped in an attribution ("according to ..."),
    a contrast ("Unlike the base model, ..."), a leading condition ("When the projector is loaded, ...") or a
    trailing one ("..., only with the projector"); those are cut away first and the construction is read from what
    remains.
    """
    wrapper = _unwrap(text)
    core = _construction(wrapper.text)
    if core is None:
        return None
    shifted = _Core(
        core.predicate,
        core.polarity,
        core.modality,
        _shift(core.obj, wrapper.offset),
        core.rule,
        _shift(core.subject, wrapper.offset),
        core.object_first,
        core.strong,
        core.subject_text,
        core.inheritance,
    )
    return _Parsed(shifted, wrapper.condition, wrapper.contrast, wrapper.attribution, wrapper.attribution_span), text


# ---------------------------------------------------------------------------------------------------
# Governors from sentences
# ---------------------------------------------------------------------------------------------------

_INTRO_TAIL = re.compile(
    r"\s*(?:(?:the\s+)?following(?:\s+\w+(?:\s+\w+)?)?|as\s+follows|these|below|include|including|such\s+as|e\.g\.)?\s*:?\s*$",
    re.IGNORECASE,
)


def sentence_governor(text: str) -> Governor | None:
    """The governing predicate an introducing sentence or lead-in supplies ("The base model supports:"), or None.

    The sentence is read with its operands left open: a placeholder takes their place and the clause grammar reads
    the predicate, polarity, modality and subject around it.
    """
    stripped = _INTRO_TAIL.sub("", text.strip()).strip()
    if not stripped:
        return None
    probe = f"{stripped} {_PLACEHOLDER}"
    found = parse_clause(probe)
    if found is None:
        return None
    parsed, _ = found
    core = parsed.core
    if core.predicate == "evaluated_on" or core.obj is None or probe[core.obj[0] : core.obj[1]] != _PLACEHOLDER:
        return None
    if parsed.condition is not None or parsed.contrast is not None:
        return None
    subject = "" if core.subject is None else probe[core.subject[0] : core.subject[1]]
    return Governor(core.predicate, core.polarity, core.modality, f"sentence-{core.rule}", subject)


# ---------------------------------------------------------------------------------------------------
# Subjects and operands
# ---------------------------------------------------------------------------------------------------


def _mention(raw: str) -> tuple[str, str]:
    """The mention to bind for a clause's subject text, and its kind: implicit, authorial, generic or named."""
    text = _DISCOURSE.sub("", raw.strip()).strip()
    text = _TRAILING_ADVERBS.sub("", text).strip()
    key = " ".join(text.strip(_EDGE_TRAIL).casefold().split())
    if not key:
        return "this model", "implicit"
    if key in _AUTHORIAL:
        return "this model", "authorial"
    if key in _GENERIC:
        return "", "generic"
    if _FUTURE_VERSION.match(key) or _COPULAR_THIS.match(key):
        return "this model", "implicit"
    if _DEMONSTRATIVE.match(key):
        return "this model", "named"
    if _PARENT_ROLE.match(key):
        return "the base model", "named"
    return text.strip(_EDGE_TRAIL), "named"


def split_operands(text: str, span: _Span) -> tuple[tuple[_Span, ...], str]:
    """The operands in `span` of `text`, each a tightened span, and the connective that joins them.

    A comma or semicolon list is cut at depth zero ("text, images, and audio"). A bare "and" or "or" cuts only
    between two single-word operands ("text and images"); anything longer is one literal ("question answering and
    summarization" is not guessed apart). The connective is CONJUNCTION, or ALTERNATIVE when only "or" joins them;
    "" for a single operand.
    """
    lo, hi = span
    depth = 0
    levels: list[int] = []
    for char in text[lo:hi]:
        depth += char in "([{"
        levels.append(depth)
        depth -= char in ")]}"
    cuts = [m for m in _SEPARATOR.finditer(text, lo, hi) if levels[m.start() - lo] == 0]
    segments: list[_Span] = []
    start = lo
    for m in cuts:
        segments.append((start, m.start()))
        start = m.end()
    segments.append((start, hi))
    groups: list[_Span] = [segments[0]]
    words: list[str] = []
    for index, m in enumerate(cuts, start=1):
        listed = m.group(0).strip() in {",", ";"} or m.group("w1") is not None
        single = (
            _word_count(text, _tidy(text, *segments[index - 1])) == 1 and _word_count(text, _tidy(text, *segments[index])) == 1
        )
        if listed or single:
            groups.append(segments[index])
            words.append((m.group("w1") or m.group("w2") or m.group("w3") or "").casefold())
        else:
            groups[-1] = (groups[-1][0], segments[index][1])
    tight = tuple(item for item in (_tidy(text, *g) for g in groups) if item[0] < item[1])
    if len(tight) < 2:
        return tight, ""
    joined_by_and = any(word in {"and", "and/or", "as well as"} for word in words)
    return tight, "ALTERNATIVE" if "or" in words and not joined_by_and else "CONJUNCTION"


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Clause:
    """One clause to read: a range of one observation's visible text, and whether it is a list item."""

    block: int
    span: _Span
    text: str
    item: bool = False


class _Reader:
    def __init__(
        self,
        context: Context,
        roster: Roster,
        observations: Sequence[Observation],
        frame: Frame | None,
        parent: Context | None,
    ) -> None:
        self.context = context
        self.roster = roster
        self.observations = observations
        self.frame = frame
        self.parent = parent
        self.statements: dict[str, Statement] = {}
        self.relations: dict[str, Relation] = {}
        self.residuals: dict[str, Residual] = {}
        self.resolved = bool(context.functions) and set(context.functions) <= READ_FUNCTIONS

    # -- anchors and provenance ------------------------------------------------------------------------

    def absolute(self, block: int, span: _Span) -> _Span:
        found = self.observations[block].source_span(*span)
        return (found[0], found[1])

    def evidence(self, ref: str, kind: EvidenceType = EvidenceType.MODEL_CARD) -> tuple[Provenance, ...]:
        return (Provenance(source_type=kind, source_ref=ref, extractor="read_capability"),)

    # -- governing predicate -----------------------------------------------------------------------------

    def governor(self) -> tuple[Governor | None, str]:
        """The governing predicate and where it came from: own, parent, default or none."""
        if self.context.kind != LOCAL_KIND:
            for origin, context in (("own", self.context), ("parent", self.parent)):
                found = None if context is None else self._introduced(context)
                if found is not None:
                    return found, origin
            if len(self.context.functions) == 1 and self.resolved:
                only = self.context.functions[0]
                predicate = "supports" if only == "CAPABILITY" else "intended_for"
                return Governor(predicate, "positive", "asserted", f"function-{only.casefold()}"), "default"
        return None, "none"

    def _introduced(self, context: Context) -> Governor | None:
        for anchor in context.introducer:
            observation = self.observations[anchor.block]
            text = observation.text[anchor.span[0] : anchor.span[1]]
            found = sentence_governor(text) or heading_governor(text)
            if found is not None:
                return found
        return None

    # -- binding -----------------------------------------------------------------------------------------

    def bind(self, mention: str) -> Binding:
        return bind_subject(mention, self.roster, self.frame)

    def subject_of(self, clause: _Clause, parsed: _Parsed, governor: Governor | None) -> Binding | None:
        """The bound subject of a clause, or None when it is not a subject this reader states.

        An unbound subject is a residual when the clause carries a capability cue and the mention is ambiguous (or
        the cue is explicit); it is dropped silently when it names something the card never established and the
        construction is only an ability.
        """
        core = parsed.core
        raw = core.subject_text
        if not raw and core.subject is not None:
            raw = clause.text[core.subject[0] : core.subject[1]]
        if not raw and governor is not None and governor.subject:
            raw = governor.subject
        mention, kind = _mention(raw)
        if kind == "generic":
            return None
        binding = self.bind(mention)
        if binding.standing != "UNRESOLVED":
            participant = self.roster.get(binding.participant)
            return binding if participant is not None and participant.kind in ARTIFACT_KINDS else None
        if binding.reason == "UNRESOLVED_REFERENCE" or (core.strong and self.resolved):
            self.residual(clause, binding.reason, (0, len(clause.text)), binding.candidates)
        return None

    # -- emission ----------------------------------------------------------------------------------------

    def residual(
        self, clause: _Clause, reason: str, span: _Span, candidates: tuple[str, ...] = (), relation: str = ""
    ) -> None:
        absolute = self.absolute(clause.block, (clause.span[0] + span[0], clause.span[0] + span[1]))
        ident = f"residual:{FAMILY}:{reason}:{absolute[0]}:{absolute[1]}"
        ref = f"#body[{absolute[0]}:{absolute[1]}]"
        self.residuals.setdefault(
            ident,
            Residual(
                id=ident,
                source_ref=ref,
                family=FAMILY,
                reason=reason,
                span=absolute,
                source=clause.text[span[0] : span[1]],
                context=self.context.id,
                relation=relation,
                candidates=candidates,
                evidence=self.evidence(ref),
            ),
        )

    def statement(
        self,
        clause: _Clause,
        binding: Binding,
        operand: _Span,
        dimensions: tuple[str, str, str],
        rule_name: str,
        condition: str,
        attribution: str,
    ) -> Statement:
        polarity, modality, predicate = dimensions
        absolute = self.absolute(clause.block, (clause.span[0] + operand[0], clause.span[0] + operand[1]))
        ref = f"#body[{absolute[0]}:{absolute[1]}]"
        evidence = self.evidence(ref)
        interpolated = binding.standing != "EXPLICIT" or (
            rule_name.startswith("function-") and self.context.standing != "EXPLICIT"
        )
        status = Status.INTERPOLATED if interpolated else Status.KNOWN
        made = Statement(
            id=f"stmt:{FAMILY}:{predicate}:{polarity}:{modality}:{absolute[0]}:{absolute[1]}",
            source_ref=ref,
            body=Literal(
                subject=binding.participant,
                predicate=predicate,
                value=clause.text[operand[0] : operand[1]],
                polarity=polarity,
                evidence=evidence,
                modality=modality,
                attribution=attribution or "source",
                condition=condition,
            ),
            rule=Rule(
                f"{FAMILY}:{rule_name}", RULE_VERSION, premises=(self.context.id,), warrants=(f"binding:{binding.rule}",)
            ),
            span=absolute,
            standing=Standing(status, Resolution.RESOLVED, evidence),
            scope=binding.scope,
        )
        return self.statements.setdefault(made.id, made)

    def relation(
        self, clause: _Clause, kind: str, operands: tuple[Operand, ...], rule_name: str, key: str
    ) -> None:
        absolute = self.absolute(clause.block, clause.span)
        ref = f"#body[{absolute[0]}:{absolute[1]}]"
        ident = f"rel:{FAMILY}:{kind}:{key}"
        self.relations.setdefault(
            ident,
            Relation(
                id=ident,
                source_ref=ref,
                kind=kind,
                operands=operands,
                status="READ",
                rule=Rule(f"{FAMILY}:{rule_name}", RULE_VERSION, premises=(self.context.id,)),
                span=absolute,
                context=self.context.id,
                evidence=self.evidence(ref),
            ),
        )

    def term(self, clause: _Clause, span: _Span, ref: str = "") -> Operand:
        absolute = self.absolute(clause.block, (clause.span[0] + span[0], clause.span[0] + span[1]))
        return Operand("TERM", ref=ref, text=clause.text[span[0] : span[1]], span=absolute)

    def emit(
        self,
        clause: _Clause,
        parsed: _Parsed,
        operands: tuple[_Span, ...],
        connective: str,
        governor: Governor | None,
        governed: bool,
    ) -> None:
        core = parsed.core
        binding = self.subject_of(clause, parsed, governor)
        if binding is None:
            return
        condition = ""
        if parsed.condition is not None:
            condition = clause.text[parsed.condition[0] : parsed.condition[1]]
        made: list[Statement] = []
        for operand in operands:
            if _SUBORDINATE.search(clause.text[operand[0] : operand[1]]):
                self.residual(clause, "UNRESOLVED_ATTACHMENT", operand)
            rule_name = core.rule
            made.append(
                self.statement(
                    clause,
                    binding,
                    operand,
                    (core.polarity, core.modality, core.predicate),
                    rule_name,
                    condition,
                    parsed.attribution,
                )
            )
        self.relate(clause, parsed, made, operands, connective, governed)

    def relate(
        self,
        clause: _Clause,
        parsed: _Parsed,
        made: list[Statement],
        operands: tuple[_Span, ...],
        connective: str,
        governed: bool,
    ) -> None:
        ids = tuple(item.id for item in made)
        if len(made) > 1 and connective:
            self.relation(
                clause, connective, tuple(Operand("STATEMENT", ref=i) for i in ids), "coordination", "+".join(ids)
            )
        for item in made:
            if parsed.condition is not None:
                self.relation(
                    clause,
                    "CONDITION",
                    (Operand("STATEMENT", ref=item.id), self.term(clause, parsed.condition)),
                    "condition",
                    item.id,
                )
            if parsed.contrast is not None:
                mention, _ = _mention(clause.text[parsed.contrast[0] : parsed.contrast[1]])
                other = self.bind(mention)
                self.relation(
                    clause,
                    "CONTRAST",
                    (Operand("STATEMENT", ref=item.id), self.term(clause, parsed.contrast, other.participant)),
                    "contrast",
                    item.id,
                )
            if parsed.attribution_span is not None and parsed.attribution:
                self.relation(
                    clause,
                    "ATTRIBUTION",
                    (Operand("STATEMENT", ref=item.id), self.term(clause, parsed.attribution_span)),
                    "attribution",
                    item.id,
                )
            if governed:
                self.relation(
                    clause,
                    "ELABORATION",
                    (Operand("CONTEXT", ref=self.context.id), Operand("STATEMENT", ref=item.id)),
                    "governed-member",
                    item.id,
                )

    # -- clauses -----------------------------------------------------------------------------------------

    def read_clause(self, clause: _Clause, governor: Governor | None) -> None:
        found = parse_clause(clause.text)
        if found is not None:
            self.read_parsed(clause, found[0], governor)
            return
        if clause.item and governor is not None:
            self.read_fragment(clause, governor, governed=True)
            return
        if self.resolved and _CUE.search(clause.text) is not None:
            self.residual(clause, "UNREAD_LITERAL", (0, len(clause.text)))

    def read_parsed(self, clause: _Clause, parsed: _Parsed, governor: Governor | None) -> None:
        settled = self.settle_object_first(clause, parsed)
        if settled is None:
            return
        core = settled.core
        if core.obj is None:
            if core.strong and self.resolved and not clause.text.rstrip().endswith(":"):
                self.residual(clause, "UNREAD_LITERAL", (0, len(clause.text)))
            return
        operands, connective = split_operands(clause.text, core.obj)
        if operands:
            self.emit(clause, settled, operands, connective, governor, clause.item and governor is not None)

    def settle_object_first(self, clause: _Clause, parsed: _Parsed) -> _Parsed | None:
        """Resolve a construction whose subject span may be its operand ("Video is not supported").

        The span is the operand when it is no mention of a participant (the card never established "Video" as a
        participant); it is a subject, and the clause says nothing about a capability, when it is one.
        """
        core = parsed.core
        if not core.object_first:
            return parsed
        span = core.subject
        if span is None:
            return None
        mention, kind = _mention(clause.text[span[0] : span[1]])
        if kind != "named" or self.bind(mention).reason != "UNRESOLVED_SUBJECT":
            return None
        settled = _Core(
            core.predicate, core.polarity, core.modality, span, core.rule, None, False, core.strong, "", core.inheritance
        )
        return _Parsed(settled, parsed.condition, parsed.contrast, parsed.attribution, parsed.attribution_span)

    def read_fragment(self, clause: _Clause, governor: Governor, governed: bool) -> None:
        """A member with no grammar of its own: the governing predicate, with the member as the literal operand."""
        wrapper = _unwrap(clause.text)
        span = _tidy(wrapper.text, 0, len(wrapper.text))
        if span[0] >= span[1]:
            return
        obj = (span[0] + wrapper.offset, span[1] + wrapper.offset)
        core = _Core(governor.predicate, governor.polarity, governor.modality, obj, governor.rule, None, strong=False)
        parsed = _Parsed(core, wrapper.condition, wrapper.contrast, wrapper.attribution, wrapper.attribution_span)
        operands, connective = split_operands(clause.text, obj)
        self.emit(clause, parsed, operands, connective, governor, governed)

    def read_label(self, label: _Clause, rest: Sequence[_Clause], governor: Governor) -> None:
        """A lead-in that names a thing ("**Images:** only with the projector") under a governing predicate.

        The label is the operand. A following fragment that only states a condition attaches to it; any other text
        is read as clauses of its own.
        """
        remaining: list[_Clause] = []
        condition: _Clause | None = None
        for clause in rest:
            if condition is None and _CONDITION_FRAGMENT.match(clause.text):
                condition = clause
            else:
                remaining.append(clause)
        text = label.text
        obj = _tidy(text, 0, len(text))
        if obj[0] < obj[1]:
            core = _Core(governor.predicate, governor.polarity, governor.modality, obj, governor.rule, None, strong=False)
            if condition is None:
                parsed = _Parsed(core)
                self.emit(label, parsed, (obj,), "", governor, True)
            else:
                self.emit_conditioned(label, core, obj, condition, governor)
        for clause in remaining:
            self.read_clause(clause, governor)

    def emit_conditioned(self, label: _Clause, core: _Core, obj: _Span, condition: _Clause, governor: Governor) -> None:
        """Read a label and the fragment after it as one clause, so that the condition and the operand share a text."""
        text = self.observations[label.block].text[label.span[0] : condition.span[1]]
        combined = _Clause(label.block, (label.span[0], condition.span[1]), text, True)
        gap = condition.span[0] - label.span[0]
        self.emit(combined, _Parsed(core, (gap, gap + len(condition.text))), (obj,), "", governor, True)

    # -- front matter ------------------------------------------------------------------------------------

    def read_front_matter(self, clause: _Clause) -> None:
        found = _HEADER_PIPELINE.search(clause.text)
        if found is None:
            return
        value = found.group("v").strip().strip("'\"")
        if not value or value.casefold() in {"null", "none", "~"}:
            return
        start = clause.text.find(value, found.start("v"))
        span = (start, start + len(value))
        binding = self.bind("this model")
        if binding.standing == "UNRESOLVED":
            return
        absolute = self.absolute(clause.block, (clause.span[0] + span[0], clause.span[0] + span[1]))
        ref = f"#header[{absolute[0]}:{absolute[1]}]"
        evidence = self.evidence(value, EvidenceType.PIPELINE_TAG)
        made = Statement(
            id=f"stmt:{FAMILY}:supports:positive:asserted:{absolute[0]}:{absolute[1]}",
            source_ref=ref,
            body=Literal(
                subject=binding.participant,
                predicate="supports",
                value=value,
                polarity="positive",
                evidence=evidence,
                modality="asserted",
            ),
            rule=Rule(f"{FAMILY}:pipeline-tag", RULE_VERSION, premises=(self.context.id,), warrants=(f"binding:{binding.rule}",)),
            span=absolute,
            standing=Standing(Status.KNOWN, Resolution.RESOLVED, evidence),
            scope=binding.scope,
        )
        self.statements.setdefault(made.id, made)

    # -- blocks ------------------------------------------------------------------------------------------

    def read_block(self, kinds: Sequence[str], clauses: Sequence[_Clause], governor: Governor | None, origin: str) -> None:
        if not clauses:
            return
        if "FRONT_MATTER" in kinds:
            for clause in clauses:
                self.read_front_matter(clause)
            return
        lead = next((c for c, k in zip(clauses, kinds, strict=True) if k == "ITEM_INTRODUCTION"), None)
        bodies = [c for c, k in zip(clauses, kinds, strict=True) if k == "BODY"]
        if lead is not None:
            if governor is not None and origin == "own":
                for clause in bodies:
                    self.read_clause(_Clause(clause.block, clause.span, clause.text, True), governor)
            elif governor is not None:
                self.read_label(lead, bodies, governor)
            else:
                for clause in bodies:
                    self.read_clause(clause, None)
            return
        for clause in bodies:
            self.read_clause(clause, governor)


# ---------------------------------------------------------------------------------------------------
# Clauses from units, or from the context's own blocks
# ---------------------------------------------------------------------------------------------------

_SKIPPED_KINDS = frozenset({"HEADING", "CODE", "TABLE", "COMMENT", "GROUP_INTRODUCTION"})


def _from_units(units: Sequence[Unit]) -> list[tuple[int, list[str], list[_Clause]]]:
    blocks: dict[int, tuple[list[str], list[_Clause]]] = {}
    for unit in units:
        if unit.kind in _SKIPPED_KINDS:
            continue
        kinds, clauses = blocks.setdefault(unit.block, ([], []))
        kinds.append(unit.kind)
        clauses.append(_Clause(unit.block, unit.span, unit.text, unit.item is not None))
    return [(block, kinds, clauses) for block, (kinds, clauses) in sorted(blocks.items())]


def _sentences(block: int, observation: Observation, item: bool, lo: int = 0, hi: int | None = None) -> list[_Clause]:
    text = observation.text
    end = len(text) if hi is None else hi
    points = sorted({lo, end, *(c for c in sentence_cuts(observation) if lo < c < end)})
    made = []
    for a, b in zip(points, points[1:], strict=False):
        start, stop = a, b
        while start < stop and text[start].isspace():
            start += 1
        while stop > start and text[stop - 1].isspace():
            stop -= 1
        if start < stop:
            made.append(_Clause(block, (start, stop), text[start:stop], item))
    return made


def _from_blocks(context: Context, observations: Sequence[Observation]) -> list[tuple[int, list[str], list[_Clause]]]:
    """Cut the blocks a context governs into clauses when the orchestrator gave no units.

    A section governs its own prose (its items belong to the list contexts inside it, and its sub-sections to
    theirs); a list governs its items; an item introduction the item; a local context its one sentence.
    """
    made: list[tuple[int, list[str], list[_Clause]]] = []
    first, last = context.extent
    last = min(last, len(observations))
    if context.kind == LOCAL_KIND and context.local_span is not None:
        anchor = context.local_span
        clauses = _sentences(anchor.block, observations[anchor.block], False, *anchor.span)
        return [(anchor.block, ["BODY"] * len(clauses), clauses)]
    if context.kind == "FRONT_MATTER":
        header = observations[first]
        return [(first, ["FRONT_MATTER"], [_Clause(first, (0, len(header.text)), header.text)])]
    if context.kind == "ITEM_INTRODUCTION":
        return _fallback_item_introduction(context, observations)
    for block in range(first, last):
        observation = observations[block]
        if context.kind in {"LIST", "LIST_RUN"}:
            if observation.kind == "ITEM":
                clauses = _sentences(block, observation, True)
                made.append((block, ["BODY"] * len(clauses), clauses))
        elif context.kind in {"NATIVE_SECTION", "STYLED_SECTION"}:
            if block > first and observation.kind == "HEADING":
                break
            if observation.kind in {"PROSE", "QUOTE"}:
                clauses = _sentences(block, observation, False)
                made.append((block, ["BODY"] * len(clauses), clauses))
    return made


def _fallback_item_introduction(
    context: Context, observations: Sequence[Observation]
) -> list[tuple[int, list[str], list[_Clause]]]:
    block = context.extent[0]
    observation = observations[block]
    if not context.introducer:
        return []
    label = context.introducer[0].span
    clauses = [_Clause(block, (label[0], label[1]), observation.text[label[0] : label[1]], True)]
    kinds = ["ITEM_INTRODUCTION"]
    rest = _sentences(block, observation, True, label[1])
    clauses.extend(rest)
    kinds.extend("BODY" for _ in rest)
    return [(block, kinds, clauses)]


# ---------------------------------------------------------------------------------------------------
# The entry
# ---------------------------------------------------------------------------------------------------


def read_capability(
    context: Context,
    *,
    roster: Roster,
    observations: Sequence[Observation],
    units: Sequence[Unit] | None = None,
    frame: Frame | None = None,
    parent: Context | None = None,
) -> dict[str, Any]:
    """Read what `context` says the model supports and is for. See the module docstring for the contract.

    Returns `{"statements": [...], "relations": [...], "residuals": [...]}` in the order the source gives them. A
    context that cannot disclose a capability or an intended use (its candidate functions name neither) is not read.
    """
    empty: dict[str, Any] = {"statements": [], "relations": [], "residuals": []}
    if not READ_FUNCTIONS & set(context.functions):
        return empty
    reader = _Reader(context, roster, observations, frame, parent)
    governor, origin = reader.governor()
    blocks = _from_units(units) if units is not None else _from_blocks(context, observations)
    for _, kinds, clauses in blocks:
        reader.read_block(kinds, clauses, governor, origin)
    return {
        "statements": list(reader.statements.values()),
        "relations": list(reader.relations.values()),
        "residuals": list(reader.residuals.values()),
    }


__all__ = [
    "FAMILY",
    "READ_FUNCTIONS",
    "RULE_VERSION",
    "Governor",
    "heading_governor",
    "parse_clause",
    "read_capability",
    "sentence_governor",
    "split_operands",
]

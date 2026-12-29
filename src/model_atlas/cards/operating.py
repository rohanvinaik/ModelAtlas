r"""Operating: the operating conditions a card discloses (topology §3 OPERATING_CONDITIONS, §5, §9).

`read_operating(context, *, roster, observations)` reads, within one contextual object (`units.Context`) of a card,
what the source says the artifact needs and runs with: `requires` (a necessity: a runtime, a branch, a dependency,
a piece of hardware, a format, a setting) and `runs_with` (a compatibility, a recommendation, a configuration shown).
It is the card's counterpart of the Story Engine's governed readers: the *mechanism* (a governing predicate supplied
by a heading or lead-in, an operand left open for the source, a typed residual for what is not settled) over a
card grammar. It reads no word list: a cue ("requires", "must use", "only supported on", "runs with") is a
construction, the operand is whatever the source puts in its slot, and the role of that operand is named by the
construction first (a "Hardware" heading, a "Runtime:" lead-in, `pip install`), by the operand's own shape second, and
by the verb's default last.

The contract (uniform across the channel readers). The result is `{"statements": [...], "relations": [...],
"residuals": [...]}`, the card's `empty_read()`:

- `statements` are `statement.Statement`s whose body is a `Literal`: `subject` is the id of a roster participant,
  `predicate` is `requires` or `runs_with`, `value` is the exact literal operand, and the dimensions are separate:
  `polarity` ("does not require"), `modality` (`necessary` for a must / requires / only-with, `recommended`,
  `possible`, else `asserted`), `attribution` (the card itself) and `condition` (the source's own words of what must
  hold: "only on main branches", "when the projector is loaded"). The operand's role (`format`, `runtime`,
  `hardware`, `dependency`, `configuration`, or "" when the source does not settle it) is carried in the statement's
  `Rule` (`warrants` hold `role=<role>`, `binding=<rule>`; `operand_role(statement)` reads it back), because a
  `Literal` has no role field. The rule's id names the construction (`operating:requirement-sentence`,
  `operating:heading-governed`, `operating:table-column`, `operating:pip-install`, ...).
- `relations` are the compositional relations between the statements of one disclosure: `ALTERNATIVE` for operands
  joined by "or" or a slash ("vLLM/SGLang"), `CONJUNCTION` for operands joined by "and" or a comma, `REFERENCE` for
  a deictic operand ("that branch") and the earlier mention it points at. A disclosure whose subject could not be
  bound is a `PARTIAL` relation of the verb's kind (the subject is an open `REFERENCE` operand, the operand a `TERM`
  with its role) beside a residual: the requirement is recovered, its holder is not guessed.
- `residuals` are `relations.Residual`s with family `operating`: `UNRESOLVED_REFERENCE` (candidates survive: a bare "it"
  over a model and its parent, a "that branch" with two earlier branches), `UNRESOLVED_SUBJECT` (the card names a
  holder it never established), `UNREAD_LITERAL` (a cue with no operand after it) and `UNRESOLVED_ATTACHMENT` (a list
  item under a heading that sets the context's function but names no predicate this reader knows).

What is read.
1. A requirement or compatibility sentence, in prose, a list item, a quote or a bold lead-in: "X requires Y", "You must
   use that branch to run it", "The projector must be loaded", "Works with vLLM and SGLang", "This model is only
   supported on the main branch of vLLM", "We recommend 24 GB of VRAM", "A GPU with 24 GB VRAM is recommended", and
   their negations ("does not require", "is not compatible with", "requires no GPU"). A leading adjunct ("If ...,",
   "On Windows,", "When ...") or trailing "only when ..." is the statement's condition; "To run it, ..." names the
   subject. Under a heading or lead-in that governs (`Hardware requirements`, `Supported runtimes:`, `Recommended
   settings`), a list item or short fragment with no cue of its own takes the heading's predicate, so
   `- 24 GB VRAM` under `## Hardware requirements` is a hardware requirement.
2. A lead-in item ("Runtime: vLLM >= 0.6", "Hardware: 24 GB VRAM") with the lead-in's predicate; an item led by a
   name ("Q4_K_M: needs 24 GB VRAM", "model-Q8_0.gguf: 48 GB") with that name as the subject, so two quantizations
   keep their own hardware.
3. A table whose columns name what they hold (`VRAM`, `Runtime`, `Format`, `Requirements`, `Settings`): the first
   column is the subject of each row ("Q4_K_M", a file name, a model), each cell an operand with the column's role.
   A `Parameter | Value` table is configuration pairs.
4. A code fence, in any context that leaves OPERATING_CONDITIONS open (a usage section): `pip install` lines are
   dependencies, `git clone -b` / `git checkout` a branch, a launch command (`vllm serve ...`, `llama-server ...`,
   `python -m sglang.launch_server ...`) a runtime with its configuration flags and environment assignments, a
   python `import` of a non-stdlib package a dependency and `trust_remote_code=True` a configuration requirement.

A deictic operand ("that branch", "the same version") is kept as written and linked, by a `REFERENCE` relation,
to the one earlier mention of that kind in the same context; two earlier mentions leave it an unresolved reference
carrying both.

Subjects. Every subject goes through `binding.bind_subject`; nothing here assumes `this_model`. A clause names its
subject ("The Q8_0 quantization requires ...", "It needs ...", "Base-7B needs ..."); a card's own voice ("You must
...", "We recommend ...", "To run it, ...", a fragment under a heading, a command in a fence) is the card speaking of
its artifact, so it is bound as the mention "this model" (deixis, or the frame's participant when the optional `frame`
is given: a section a card sets aside for another artifact). A named purpose or "for" target ("To run Base-7B, ...",
"For the mmproj, ...") is the subject when it names a participant. A name that is not a designation of the roster but
is part of a variant's ("Q4_K_M" in `model-Q4_K_M.gguf`, every word of it) binds that variant (`variant-label`); more
than one variant leaves it an unresolved reference. A pronoun subject over a model and its parent is an unresolved
reference with both candidates. Nothing is inherited along a derivation.

Reading within the context. The context is read over the blocks of `context.extent` (`observations` is the card's
observation tuple): the introducer's own block and a nested heading end a section context (the nested section has
its own context), a context that does not leave OPERATING_CONDITIONS among its functions reads nothing, and a context
that leaves several open reads only the constructions above that carry their own cue (a table is read only where it
cannot be a benchmark table: the context is resolved, or does not leave REPORTED_BEHAVIOR open). A label another
function's lead-in table claims ("Format:", "Parameters:") is not read here. Identifiers are derived from
the source anchors alone, so a statement read through a section and through the list inside it has one id.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules `binding`,
`lines`, `observations`, `participants`, `relations`, `sections`, `statement` and `units`, with `contract` and
`standing`.
"""

from __future__ import annotations

import re
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject
from .lines import is_delimiter_row, row_cells, split_lines
from .observations import Observation
from .participants import Roster, designation_key
from .relations import Operand, Relation, Residual
from .sections import FUNCTION_HEADINGS, LEAD_IN_FUNCTIONS, UNRESOLVED
from .statement import DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .units import LOCAL_KIND, Context, sentence_cuts

FAMILY = "operating"
FUNCTION = "OPERATING_CONDITIONS"
VERBS: frozenset[str] = frozenset({"requires", "runs_with"})
"""The artifact relationships this reader reads."""
ROLES: frozenset[str] = frozenset({"format", "runtime", "hardware", "dependency", "configuration"})
"""The operand roles. A statement whose operand the source does not settle has the role ""."""

_EXTRACTOR = "cards.operating.read_operating"
_IMPLICIT = "this model"
_SECTION_KINDS = frozenset({"NATIVE_SECTION", "STYLED_SECTION"})
_SKIPPED_KINDS = frozenset({"HEADING", "HEADER", "COMMENT"})


# ---------------------------------------------------------------------------------------------------
# The closed grammar tables
# ---------------------------------------------------------------------------------------------------

_AGENTS = frozenset(
    {
        "you",
        "you'll",
        "you will",
        "you'd",
        "you would",
        "users",
        "user",
        "the user",
        "the users",
        "one",
        "we",
        "i",
        "anyone",
        "everyone",
        "people",
        "developers",
        "the authors",
        "the author",
        "the developers",
    }
)
_FILLERS = frozenset(
    {"only", "also", "currently", "still", "now", "just", "fully", "officially", "natively", "mainly", "primarily"}
    | {"ideally", "best", "always", "typically", "generally", "usually"}
)
_BARE_TARGETS = frozenset(
    {"it", "this", "them", "these", "that", "the model", "this model", "the checkpoint", "the quant", "this quant"}
    | {"this repo", "the repo", "the weights", "the release", "this release"}
)
_DISCOURSE = re.compile(
    r"(?:note(?:\s+that)?|please\s+note(?:\s+that)?|important|warning|also|additionally|however|but|and|so|finally|"
    r"furthermore|moreover|currently|for\s+now)\b[:,]?\s+",
    re.IGNORECASE,
)
_PURPOSE_LEAD = re.compile(
    r"(?:to|in\s+order\s+to)\s+(?:run|use|load|serve|deploy|launch|start|execute|operate|get)\s+"
    r"(?P<tgt>[^,]+?)\s*,\s*(?P<main>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
_PURPOSE_TRAIL = re.compile(
    r"\s+(?:in\s+order\s+)?to\s+(?:run|use|load|serve|deploy|launch|start|execute|operate)\s+"
    r"(?P<ref>it|this|them|these|the\s+model|this\s+model|the\s+checkpoint|the\s+quant|this\s+quant|this\s+repo)"
    r"(?:\s+out\s+of\s+the\s+box)?\s*$",
    re.IGNORECASE,
)
_COND_LEAD = re.compile(
    r"(?P<cond>(?:if|when|unless|on|for|with|using|in|under)\b[^,]{2,80}?)\s*,\s*(?P<main>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
_FOR_TARGET = re.compile(r"for\s+(?P<tgt>.+)$", re.IGNORECASE)
_COND_TRAIL = re.compile(r"\s+(?P<cond>(?:only\s+)?(?:when|if|unless|once)\b.+)$", re.IGNORECASE | re.DOTALL)

_SUBJ = r"(?:(?P<subj>.+?)\s+)??"
_NEG = (
    r"(?:do(?:es)?\s+not|don'?t|doesn'?t|cannot|can'?t|can\s+not|won'?t|will\s+not|(?:is|are)\s+not|isn'?t|aren'?t)"
)

_NEGATED_REQUIRE = re.compile(
    _SUBJ + r"(?:do(?:es)?\s+not|don'?t|doesn'?t|will\s+not|won'?t|never)\s+(?:require|need)s?\s*(?P<obj>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_MUST_BE_RUN = re.compile(
    _SUBJ + r"(?P<aux>must|have\s+to|has\s+to|needs?\s+to|should|ought\s+to|(?:is|are)\s+required\s+to)\s+be\s+"
    r"(?:run|served|loaded|launched|deployed|used|executed|started|built|compiled)\s+"
    r"(?:with|on|in|using|via|under)\s+(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_MUST = re.compile(
    _SUBJ + r"(?P<aux>must|have\s+to|has\s+to|need\s+to|needs\s+to|needed\s+to|should|ought\s+to|"
    r"(?:is|are)\s+required\s+to|will\s+need\s+to)\s+"
    r"(?P<verb>use|install|build|compile|run|load|enable|disable|set|download|update|upgrade|apply|have|pull|clone|"
    r"check\s?out|switch\s+to|add|pass|specify|keep|ensure|be)\b\s*(?P<obj>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_REQUIRES = re.compile(
    _SUBJ + r"(?P<mods>(?:(?:may|might|will|also|still|currently|now|only|all)\s+)*)"
    r"(?P<cue>requires?|needs?|depends?\s+on|relies\s+on|expects?)(?:\s+(?:that\s+)?|$)(?P<obj>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_COMPAT = re.compile(
    _SUBJ + r"(?P<neg>" + _NEG + r"\s+)?(?:(?:is|are|can\s+be|should\s+be|must\s+be)\s+)?"
    r"(?P<mods>(?:(?:currently|also|only|fully|officially|natively|best|ideally|mainly|primarily)\s+)*)"
    r"(?P<cue>compatible\s+with|works?\s+(?:only\s+)?(?:with|on|in|under)|"
    r"runs?\s+(?:only\s+)?(?:with|on|in|under|using|via)|"
    r"(?:run|served|used|deployed|loaded|launched|executed)\s+(?:with|on|in|using|via|under)|"
    r"supported\s+(?:only\s+)?(?:on|in|by|with)|tested\s+(?:with|on)|loadable\s+(?:with|in|by))\s+(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_ONLY_QUAL = re.compile(
    r"(?P<obj>[^.]{1,60}?)\s+(?:(?:is|are)\s+)?(?:currently\s+)?only\s+(?:supported\s+)?"
    r"(?P<qprep>on|in|with|from|under)\s+(?P<qual>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SUPPORTS = re.compile(
    r"(?P<obj>.+?)\s+(?P<only>only\s+)?supports?\s+(?P<tgt>.+?)"
    r"(?:\s+(?P<qprep>on|in|with|from|under)\s+(?P<qual>.+))?$",
    re.IGNORECASE | re.DOTALL,
)
_REQUIRED_ADJ = re.compile(
    r"(?P<obj>.+?)\s+(?:is|are)\s+(?:(?:also|strongly|highly|generally)\s+)?"
    r"(?P<kind>required|needed|necessary|recommended|sufficient|enough|suggested|advised|ideal|preferred)"
    r"(?:\s+(?:to|for)\s+.+)?$",
    re.IGNORECASE | re.DOTALL,
)
_PREFER = re.compile(
    r"(?:(?:you\s+)?(?:should\s+)?try\s+(?:to\s+use|using)|prefer(?:\s+(?:to\s+use|using))?|"
    r"(?:it\s+is|it'?s)\s+best\s+to\s+use|best\s+to\s+use)\s+(?P<obj>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_IMPERATIVE = re.compile(
    r"(?P<verb>download|install|update|upgrade|build|compile|get|use)\s+(?P<obj>.+)$", re.IGNORECASE | re.DOTALL
)
_RECOMMEND = re.compile(
    r"(?P<subj>we|i|the\s+authors?|the\s+developers?)\s+(?:strongly\s+|highly\s+)?recommend(?:s|ed)?\s+"
    r"(?:(?:using|running|serving|to\s+use|use|that\s+you\s+use|that\s+you\s+run)\s+)?(?P<obj>.+)$"
    r"|(?:it\s+is|it'?s)\s+recommended\s+(?:to\s+)?(?:(?:use|using|run|running|have|serve|serving)\s+)?(?P<obj2>.+)$",
    re.IGNORECASE | re.DOTALL,
)

_PREPOSITION = re.compile(r"(?:with|on|in|using|via|under|from|by)\s+", re.IGNORECASE)
_SEPARATOR = re.compile(r",\s+(?:and\s+|or\s+)?|;\s*|\s+(?:and/or|as\s+well\s+as|and|or)\s+", re.IGNORECASE)
_COMMENTARY = re.compile(
    r",\s+(?:which|that|who|whom|where|whose|as|so|because|since|while|but|although|though|including|such\s+as|"
    r"for\s+(?:which|whom)|especially|e\.g\.|i\.e\.)\b"
    r"|\s+(?:as|because|since)\s+(?:it|this|they|these)\b",
    re.IGNORECASE,
)
_ABSENCE = re.compile(r"\b(?:found|available|provided|specified|applicable|given)\b", re.IGNORECASE)
_SLASH = re.compile(r"(?<=[A-Za-z0-9])/(?=[A-Za-z])")
_OR = re.compile(r"\s+(?:or|and/or)\s+", re.IGNORECASE)
_NEGATED_OBJECT = re.compile(r"(?:no|without|zero)\s+(?P<rest>\S.*)$", re.IGNORECASE | re.DOTALL)
_PLACEHOLDER = frozenset({"", "none", "n/a", "na", "tbd", "-", "--", "\u2014", "\u2013", "unknown", "null", "~"})
_DEICTIC = re.compile(
    r"(?:that|this|the\s+same|the\s+above|the\s+aforementioned|the\s+mentioned|said)\s+"
    r"(?P<noun>branch|pr|pull\s+request|fork|commit|version|release|build)\b",
    re.IGNORECASE,
)
_CLAUSAL = re.compile(
    r"\b(?:is|are|was|were|can|could|will|would|has|have|had|do|does|must|should|may|might|needs?|requires?|runs?|"
    r"works?|uses?)\b",
    re.IGNORECASE,
)
_GENERIC_TAILS = frozenset(
    {"model", "models", "quant", "quants", "quantization", "quantisation", "version", "variant", "build", "checkpoint"}
    | {"release", "file", "weights", "repo", "repository"}
)
_DETERMINERS = frozenset({"the", "this", "that", "our", "a", "an", "these", "those"})
_STOP_NAMES = frozenset(
    {"the", "this", "that", "a", "an", "same", "which", "new", "following", "correct", "right", "specific"}
    | {"particular", "separate", "dedicated", "special", "above", "mentioned", "aforementioned", "another"}
    | {"other", "their", "its", "our", "your", "of", "to", "for", "is", "are", "in", "on", "and", "or", "with"}
    | {"when", "if", "named", "called"}
)

# The predicate a heading or lead-in governs, by family of words. Searched in order against the normalised label.
_FAMILIES: tuple[tuple[re.Pattern[str], str, str, str], ...] = (
    (
        re.compile(r"\b(?:hardware|gpus?|vram|v?ram|memory|cpus?|compute|devices?)\b"),
        "requires",
        "hardware",
        "necessary",
    ),
    (
        re.compile(
            r"\b(?:settings?|sampling|configuration|config|hyperparameters?|temperature|top[-_ ]?[pk]|"
            r"chat template|inference parameters|generation parameters|recommended parameters)\b"
        ),
        "runs_with",
        "configuration",
        "asserted",
    ),
    (re.compile(r"\bformats?\b"), "runs_with", "format", "asserted"),
    (
        re.compile(
            r"\b(?:runtimes?|frameworks?|backends?|inference engines?|engines?|libraries|library|platforms?|serving|"
            r"deployment|compatibility|compatible|runs (?:on|with)|works with|how to (?:run|serve)|inference)\b"
        ),
        "runs_with",
        "runtime",
        "asserted",
    ),
    (
        re.compile(
            r"\b(?:requirements?|prerequisites?|dependenc(?:y|ies)|installation|requires|needs?)\b"
            r"|\byou(?:'ll| will)? need\b"
        ),
        "requires",
        "",
        "necessary",
    ),
)
_KEY_LABEL = re.compile(r"(?:temperature|top[-_ ]?[pk]|chat template)\Z")
_CATAPHORA = frozenset({"the following", "following", "the below", "as follows", "these", "the items below"})
_NOTHING = frozenset({"nothing", "none", "no one", "nothing special", "nothing else"})
_SUPPORTED_WORDS = re.compile(r"\b(?:supported|compatible|works|runs)\b")
_RECOMMEND_WORDS = re.compile(r"\b(?:recommend(?:ed)?|suggested|ideal|best)\b")
_NORMALISE_NOISE = str.maketrans("", "", "`*\"'<>[]()#|")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")

_HARDWARE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s?(?:gb|gib|mb|tb)\b|v?ram\b|gpus?\b|cpus?\b|tpus?\b|npus?\b|apple silicon|unified memory|"
    r"[hbl]\d{2,3}\b|a\d{2,3}\b|rtx\s?\d{3,4}|l4\b|t4\b|v100\b|mi\d{3}x?\b|gaudi|nvidia|intel arc)",
    re.IGNORECASE,
)
_FORMAT = re.compile(
    r"\b(?:gguf|ggml|safetensors|onnx|mxfp4|nvfp4|fp8|fp16|bf16|fp32|f16|f32|int4|int8|awq|gptq|exl2|"
    r"q\d(?:_[a-z0-9]+)+|iq\d(?:_[a-z0-9]+)*)\b",
    re.IGNORECASE,
)
_RUNTIME_SHAPE = re.compile(r"\b(?:branch(?:es)?|pull request|pr\s?#?\d+|nightly|fork|commit)\b", re.IGNORECASE)
_VERB_ROLE: dict[str, str] = {
    "install": "dependency",
    "update": "dependency",
    "upgrade": "dependency",
    "add": "dependency",
    "download": "dependency",
    "build": "runtime",
    "compile": "runtime",
    "clone": "runtime",
    "pull": "runtime",
    "checkout": "runtime",
    "check out": "runtime",
    "switch to": "runtime",
    "set": "configuration",
    "enable": "configuration",
    "disable": "configuration",
    "pass": "configuration",
    "specify": "configuration",
}
_PRESENCE = frozenset(
    {"loaded", "installed", "enabled", "present", "available", "downloaded", "set", "used", "included", "provided"}
    | {"supplied", "specified"}
)

# Code fences.
_PROMPT = re.compile(r"^(?:\$|>>>|%)\s+")
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PY_IMPORT = re.compile(
    r"^\s*(?:from\s+(?P<mod>[A-Za-z_][\w.]*)\s+import\b.*|import\s+(?P<mods>[A-Za-z_][\w., ]*?)\s*(?:#.*)?)$"
)
_KEYWORD = re.compile(r"\btrust_remote_code\s*=\s*True\b")
_INSTALL_FLAGS_WITH_ARGUMENT = frozenset(
    {"-r", "-c", "-i", "-f", "-t", "-p", "-n", "--index-url", "--extra-index-url", "--find-links", "--constraint"}
    | {"--requirement", "--prefix", "--target", "--channel", "--name"}
)
_STRUCTURAL_FLAGS = frozenset(
    {"-m", "--model", "--model-path", "--host", "--port", "-o", "--output", "--output-dir", "--local-dir"}
    | {"--local-dir-use-symlinks", "-f", "--file", "--api-key", "--hf-token", "--token", "--name"}
    | {"--served-model-name", "-hf", "--hf-repo", "--hf-file", "-hff"}
)
_NOT_RUNTIME = frozenset(
    {"cd", "ls", "mkdir", "rm", "cp", "mv", "cat", "echo", "export", "source", "set", "unset", "git", "gh", "pip"}
    | {"pip3", "uv", "conda", "mamba", "micromamba", "poetry", "pipx", "apt", "apt-get", "apk", "dnf", "yum", "brew"}
    | {"curl", "wget", "huggingface-cli", "hf", "python", "python3", "py", "sudo", "chmod", "chown", "make", "cmake"}
    | {"ninja", "tar", "unzip", "zip", "gzip", "bash", "sh", "zsh", "docker", "nvidia-smi", "pwd", "touch", "head"}
    | {"tail", "grep", "sed", "awk", "find", "which", "env", "time", "nohup", "clear", "tree", "pushd", "popd"}
    | {"kill", "ps", "open", "code", "vim", "nano", "npm", "npx", "yarn", "pnpm", "node", "cargo", "rustc", "gcc"}
    | {"g++", "clang", "tmux", "screen", "ssh", "scp", "rsync", "ln", "df", "du", "free", "uname", "date", "sleep"}
    | {"true", "false", "test", "read", "exit", "return", "if", "for", "while", "then", "fi", "do", "done", "else"}
    | {"elif", "try", "except", "finally", "with", "def", "class", "print", "import", "from", "assert", "raise"}
    | {"pass", "lambda", "async", "await", "yield", "del", "global", "case", "esac", "select", "function"}
)
_COMMAND_NAME = re.compile(r"[A-Za-z][\w.+\-]*\Z")
_SYSTEM_INSTALLERS = frozenset({"conda", "mamba", "micromamba", "apt", "apt-get", "apk", "dnf", "yum", "brew"})
_NOT_RUNTIME_MODULES = frozenset({"pip", "venv", "http", "ensurepip", "json", "site"})
_CHAIN = frozenset({"&&", ";", "||", "|"})
_PREFIX_COMMANDS = frozenset({"sudo", "time", "nohup", "exec"})
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ())) | {"__future__"}


# ---------------------------------------------------------------------------------------------------
# Intermediate shapes
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Governing:
    """A predicate a heading, lead-in or introducing sentence supplies to the members it governs."""

    verb: str
    role: str
    modality: str
    subject: str | None = None

    def known(self) -> _Governing | None:
        """This predicate, or None for the one that stands for "introduced by something that names no predicate"."""
        return self if self.verb else None


_UNKNOWN = _Governing("", "", "")


@dataclass(frozen=True)
class _Item:
    """One literal operand and its range in the observation's text."""

    text: str
    span: tuple[int, int]


@dataclass(frozen=True)
class _Prep:
    """What a sentence's adjuncts and the caller leave for the clause: its span, condition, purpose and default subject."""

    anchor: tuple[int, int]
    condition: str
    purpose: tuple[str, tuple[int, int]] | None
    default: tuple[str, tuple[int, int]] | None
    purposeful: bool = False


@dataclass
class _Disclosure:
    """One construction's reading: who, which relationship, with which operands and dimensions."""

    mention: str
    mention_span: tuple[int, int]
    verb: str
    polarity: str
    modality: str
    items: list[_Item]
    construction: str
    anchor: tuple[int, int]
    role: str = ""
    condition: str = ""
    joiner: str = ""
    header: str = ""
    firm: bool = True
    own_voice: bool = False


@dataclass
class _Output:
    statements: list[Statement] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    residuals: list[Residual] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)

    def result(self) -> dict[str, list[Any]]:
        return {"statements": self.statements, "relations": self.relations, "residuals": self.residuals}


def operand_role(statement: Statement) -> str:
    """The role of the operand of an operating statement ("" when the source left it open).

    The role rides in the statement's rule (a `Literal` has no field for it): the warrant `role=<role>`."""
    for warrant in statement.rule.warrants:
        if warrant.startswith("role="):
            return warrant[len("role=") :]
    return ""


# ---------------------------------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------------------------------


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _unpunctuated(text: str, start: int, end: int) -> tuple[int, int]:
    """The range without surrounding whitespace and the closing stops of a sentence."""
    start, end = _trim(text, start, end)
    while end > start and text[end - 1] in ".;,!:":
        end -= 1
    return _trim(text, start, end)


def _norm(label: str) -> str:
    """A heading or lead-in as a lookup key: markup and edge punctuation removed, lower case, spaces collapsed."""
    text = _LINK.sub(r"\1", label).translate(_NORMALISE_NOISE).casefold()
    return " ".join(text.strip().rstrip(":").split())


def _plain(cell: str) -> str:
    """A table cell's text without its inline markup."""
    return " ".join(_LINK.sub(r"\1", cell).replace("`", "").replace("**", "").split()).strip()


def _source(observation: Observation, start: int, end: int) -> tuple[int, int]:
    """The card range of the visible range, or the observation's whole content when the offsets do not map."""
    try:
        return observation.source_span(start, end)
    except IndexError:
        return observation.content


def _inside_parentheses(text: str, start: int, end: int) -> list[bool]:
    depth = 0
    marks: list[bool] = []
    for char in text[start:end]:
        if char == "(":
            depth += 1
        marks.append(depth > 0)
        if char == ")":
            depth = max(0, depth - 1)
    return marks


def _govern(label: str, *, claimed_by_others: bool = True) -> _Governing | None:
    """The predicate a normalised heading or lead-in label supplies, or None.

    A label another function claims for its own ("parameters" is IDENTITY's) is not read here, unless the label is
    a table's column header (`claimed_by_others` false), which no other function's lead-in table speaks for."""
    if not label or len(label.split()) > 8:
        return None
    claimed = LEAD_IN_FUNCTIONS.get(label) or FUNCTION_HEADINGS.get(label)
    if claimed_by_others and claimed is not None and FUNCTION not in claimed:
        return None
    for pattern, verb, role, modality in _FAMILIES:
        if pattern.search(label):
            if _RECOMMEND_WORDS.search(label):
                return _Governing("runs_with", role, "recommended")
            if _SUPPORTED_WORDS.search(label):
                return _Governing("runs_with", role, "asserted")
            return _Governing(verb, role, modality)
    return None


def _role_of(text: str, forced: str, verb: str) -> str:
    """The role of an operand: the construction's, else the operand's own shape, else the verb's default."""
    if forced:
        return forced
    if _RUNTIME_SHAPE.search(text):
        return "runtime"
    if _HARDWARE.search(text):
        return "hardware"
    if _FORMAT.search(text) and len(text.split()) <= 3:
        return "format"
    return "dependency" if verb == "requires" else "runtime"


def _group(found: re.Match[str], name: str) -> tuple[str, tuple[int, int]] | None:
    if found.group(name) is None:
        return None
    return found.group(name).strip(), (found.start(name), found.end(name))


def _label_colon(observation: Observation, low: int, high: int) -> int | None:
    """The offset of the colon that closes a lead-in label at the start of `[low, high)`, or None.

    The colon is the first outside code, parentheses and brackets, is followed by a space and by text; the label is
    short and starts with a letter."""
    text = observation.text
    code = {i for piece in observation.pieces if piece.code for i in range(*piece.span)}
    depth = 0
    for index in range(low, high):
        char = text[index]
        if index in code:
            continue
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif char == ":" and depth == 0:
            label = text[low:index].strip()
            after = text[index + 1 : high]
            if not label or index - low > 60 or not label[0].isalpha() or ". " in label:
                return None
            return index if after[:1].isspace() and after.strip() else None
    return None


def _operands(
    text: str, low: int, high: int, *, strip_preposition: bool = True, whole: bool = False, conjunction: bool = True
) -> list[_Item]:
    """The literal operands in `[low, high)`: cut at commas, semicolons, "and", "or" and name slashes.

    With `whole` the range is one operand; without `conjunction` only commas and semicolons cut (a configuration
    value may say "and")."""
    low, high = _unpunctuated(text, low, high)
    if (commentary := _COMMENTARY.search(text, low, high)) is not None:
        high = commentary.start()  # ", which implements ...": the source's comment on the operand, not a further operand
    if strip_preposition:
        found = _PREPOSITION.match(text, low, high)
        if found is not None:
            low = found.end()
    if low >= high:
        return []
    pieces: list[tuple[int, int]] = []
    if whole:
        pieces.append((low, high))
    else:
        inside = _inside_parentheses(text, low, high)
        cuts = [
            match.span()
            for match in _SEPARATOR.finditer(text, low, high)
            if not inside[match.start() - low]
            and (conjunction or match.group(0).strip()[:1] in {",", ";"})
        ]
        if conjunction:
            cuts.extend(_slash_cuts(text, low, high, inside))
        position = low
        for start, stop in sorted(cuts):
            pieces.append((position, start))
            position = stop
        pieces.append((position, high))
    items: list[_Item] = []
    for start, stop in pieces:
        start, stop = _unpunctuated(text, start, stop)
        while start < stop and text[start] in "\"'":
            start += 1
        while stop > start and text[stop - 1] in "\"'":
            stop -= 1
        if start < stop and text[start:stop].casefold() not in _PLACEHOLDER:
            items.append(_Item(text[start:stop], (start, stop)))
    return items


def _slash_cuts(text: str, low: int, high: int, inside: list[bool]) -> list[tuple[int, int]]:
    """The slashes between names ("vLLM/SGLang"); never a path, a URL or a name with a dot in it."""
    cuts: list[tuple[int, int]] = []
    for match in _SLASH.finditer(text, low, high):
        if inside[match.start() - low]:
            continue
        begin = text.rfind(" ", low, match.start()) + 1
        end = text.find(" ", match.end(), high)
        token = text[max(begin, low) : high if end == -1 else end]
        if "." in token or ":" in token or token.count("/") > 1 or len(token) > 40:
            continue
        cuts.append(match.span())
    return cuts


def _joiner(text: str, operand: tuple[int, int] | None) -> str:
    """ALTERNATIVE when the operands are joined by "or" or a name slash, else CONJUNCTION."""
    if operand is None:
        return ""
    low, high = operand
    inside = _inside_parentheses(text, low, high)
    if any(not inside[match.start() - low] for match in _OR.finditer(text, low, high)):
        return "ALTERNATIVE"
    return "ALTERNATIVE" if _slash_cuts(text, low, high, inside) else "CONJUNCTION"


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


def read_operating(
    context: Context,
    *,
    roster: Roster,
    observations: Sequence[Observation],
    frame: Frame | None = None,
) -> dict[str, list[Any]]:
    """Read the operating conditions disclosed within `context`.

    `observations` is the card's observation tuple (`structure.observations`); `roster` its participants. `frame`
    is the participant the context's section is set aside for (`binding.frame_of`), when the caller knows one.
    A context that does not leave OPERATING_CONDITIONS among its functions has nothing to read here.
    """
    return _Reader(context, roster, tuple(observations), frame).read()


class _Reader:
    def __init__(self, context: Context, roster: Roster, observations: tuple[Observation, ...], frame: Frame | None):
        self.context = context
        self.roster = roster
        self.observations = observations
        self.frame = frame
        self.out = _Output()
        self.history: list[tuple[int, int, int, str]] = []
        self.item_governing: dict[int, _Governing] = {}
        self.list_governing: dict[int, _Governing] = {}
        self.base = self._base_governing()

    # -- the context ---------------------------------------------------------------------------------

    def read(self) -> dict[str, list[Any]]:
        if FUNCTION not in self.context.functions:
            return self.out.result()
        for block, start, end in self._ranges():
            observation = self.observations[block]
            if observation.kind == "CODE":
                self._code(observation)
            elif observation.kind == "TABLE" and (
                self.context.resolved or "REPORTED_BEHAVIOR" not in self.context.functions
            ):
                self._table(observation)  # not in a context that leaves a benchmark table open
            elif observation.kind in {"PROSE", "ITEM", "QUOTE"}:
                self._prose(observation, start, end)
        return self.out.result()

    def _base_governing(self) -> _Governing | None:
        for anchor in self.context.introducer:
            if anchor.block < len(self.observations):
                observation = self.observations[anchor.block]
                low = max([anchor.span[0], *(c for c in sentence_cuts(observation) if anchor.span[0] < c < anchor.span[1])])
                found = self._governing_of(observation, low, anchor.span[1])
                if found is not None:
                    return found
        return None

    def _ranges(self) -> list[tuple[int, int, int]]:
        context, observations = self.context, self.observations
        if context.kind == LOCAL_KIND and context.local_span is not None:
            block = context.local_span.block
            return [(block, *context.local_span.span)] if block < len(observations) else []
        first, last = context.extent
        whole = {a.block for a in context.introducer if self._covers(a.block, a.span)}
        ranges: list[tuple[int, int, int]] = []
        for block in range(first, min(last, len(observations))):
            observation = observations[block]
            if observation.kind == "HEADING":
                if context.kind in _SECTION_KINDS and block != first:
                    break  # a nested section is governed by its own context
                continue
            if observation.kind in _SKIPPED_KINDS or block in whole:
                continue
            ranges.append((block, 0, len(observation.text)))
        return ranges

    def _covers(self, block: int, span: tuple[int, int]) -> bool:
        if block >= len(self.observations):
            return False
        text = self.observations[block].text
        return _trim(text, 0, len(text)) == _trim(text, *span)

    # -- prose ---------------------------------------------------------------------------------------

    def _prose(self, observation: Observation, start: int, end: int) -> None:
        text = observation.text
        # A sentence ends where the sentence cuts say, and at a line that ends in a stop or a colon.
        lines = [i + 1 for i, char in enumerate(text) if char == "\n" and text[:i].rstrip()[-1:] in {".", "!", "?", ":"}]
        cuts = sorted({cut for cut in (*sentence_cuts(observation), *lines) if start < cut < end})
        points = [start, *cuts, end]
        first = _trim(text, start, end)[0]
        for low, high in zip(points, points[1:], strict=False):
            low, high = _trim(text, low, high)
            if low < high:
                self._sentence(observation, low, high, low == first)

    def _sentence(self, observation: Observation, low: int, high: int, first: bool) -> None:
        text = observation.text
        colon = _label_colon(observation, low, high) if first else None
        if colon is not None:
            governing = _govern(_norm(text[low:colon]))
            if governing is not None:
                key = governing.role == "configuration" and _KEY_LABEL.match(_norm(text[low:colon])) is not None
                inherited = self._governing_for(observation)
                if key and inherited is not None and inherited.role == "configuration":
                    governing = replace(governing, modality=inherited.modality)
                self._fragment(observation, low if key else colon + 1, high, governing, None, (low, colon), "lead-in")
                self._set_lead_in(observation, governing)
                self._remember(observation, low, high)
                return
            if observation.kind == "ITEM" and self._subject_label(observation, low, colon, high):
                self._remember(observation, low, high)
                return
        closes = text[low:high].rstrip().endswith(":")
        disclosure = self._clause(observation, low, high)
        if disclosure is not None:
            if disclosure.items:
                self._emit(observation, disclosure)
            elif closes:
                self._introduce(observation, disclosure)
            else:
                self._residual(observation, "UNREAD_LITERAL", (low, high), (low, high))
        else:
            self._governed(observation, low, high, closes)
        self._remember(observation, low, high)

    def _governed(self, observation: Observation, low: int, high: int, closes: bool) -> None:
        """A sentence with no cue of its own: a fragment of the predicate that governs it, or a list it introduces."""
        governing = self._governing_for(observation)
        if governing is not None and self._fragment_eligible(observation, low, high, closes):
            self._fragment(observation, low, high, governing, None, (low, high), "heading-governed")
        elif (
            governing is None
            and observation.kind == "ITEM"
            and self.context.resolved
            and self.context.kind != "ITEM_INTRODUCTION"
            and self.context.introducer
            and not closes
        ):
            self._residual(observation, "UNRESOLVED_ATTACHMENT", (low, high), (low, high))
        if closes:
            # What a sentence that ends in a colon introduces is governed by it: by nothing, when it names no
            # predicate, rather than by the heading above it.
            found = self._governing_of(observation, low, high) or _UNKNOWN
            self._set_lead_in(observation, found)
            self._govern_next(observation, found)

    @staticmethod
    def _fragment_eligible(observation: Observation, low: int, high: int, closes: bool) -> bool:
        if closes:
            return False
        if observation.kind == "ITEM":
            return True
        text = observation.text[low:high]
        return observation.kind == "PROSE" and len(text.split()) <= 12 and _CLAUSAL.search(text) is None

    def _remember(self, observation: Observation, low: int, high: int) -> None:
        self.history.append((observation.block, low, high, observation.text[low:high]))

    def _governing_for(self, observation: Observation) -> _Governing | None:
        for ancestor in reversed(observation.item_path[:-1]):
            if ancestor in self.item_governing:
                return self.item_governing[ancestor].known()
        if observation.list_path and observation.list_path[0] in self.list_governing:
            return self.list_governing[observation.list_path[0]].known()
        return self.base

    def _set_lead_in(self, observation: Observation, governing: _Governing) -> None:
        """An item whose lead-in governs its sub-items: they read under the lead-in's predicate."""
        if observation.kind == "ITEM":
            self.item_governing[observation.block] = governing

    def _introduce(self, observation: Observation, disclosure: _Disclosure) -> None:
        """A sentence that ends in a colon after a cue ("You will need:") governs the list that follows."""
        subject = None if disclosure.own_voice else disclosure.mention
        governing = _Governing(disclosure.verb, disclosure.role, disclosure.modality, subject)
        self._set_lead_in(observation, governing)
        self._govern_next(observation, governing)

    def _govern_next(self, observation: Observation, governing: _Governing) -> None:
        following = observation.block + 1
        if following < len(self.observations):
            after = self.observations[following]
            if after.kind == "ITEM" and after.list_path:
                self.list_governing[after.list_path[0]] = governing

    def _governing_of(self, observation: Observation, low: int, high: int) -> _Governing | None:
        """The predicate a heading, lead-in or introducing sentence supplies: its cue's, else its label's."""
        disclosure = self._clause(observation, low, high)
        if disclosure is not None and not disclosure.items:
            subject = None if disclosure.own_voice else disclosure.mention
            return _Governing(disclosure.verb, disclosure.role, disclosure.modality, subject)
        return _govern(_norm(observation.text[low:high]))

    def _subject_label(self, observation: Observation, low: int, colon: int, high: int) -> bool:
        """An item led by a name ("Q4_K_M: needs 24 GB VRAM"): the name is the subject of what follows."""
        label = observation.text[low:colon].strip()
        if len(label.split()) > 6 or not (self._establishes(label) or any(c.isdigit() or c in "_./" for c in label)):
            return False
        disclosure = self._clause(observation, colon + 1, high, default=(label, (low, colon)))
        if disclosure is not None and disclosure.items:
            self._emit(observation, disclosure)
            return True
        governing = self._governing_for(observation)
        if governing is None:
            return False
        self._fragment(observation, colon + 1, high, governing, label, (low, colon), "heading-governed")
        return True

    # -- the sentence grammar --------------------------------------------------------------------------

    def _clause(
        self,
        observation: Observation,
        low: int,
        high: int,
        *,
        default: tuple[str, tuple[int, int]] | None = None,
    ) -> _Disclosure | None:
        """The construction a sentence is, as a disclosure (its operands may be empty), or None."""
        text = observation.text
        anchor = (low, high)
        low, high = _unpunctuated(text, low, high)
        while (found := _DISCOURSE.match(text, low, high)) is not None:
            low = found.end()
        condition = ""
        purpose: tuple[str, tuple[int, int]] | None = None
        if (lead := _PURPOSE_LEAD.match(text, low, high)) is not None:
            target = lead.group("tgt").strip()
            if target.casefold() in _BARE_TARGETS:
                pass  # "To run it, ...": the card's own voice, not a named holder
            elif self._establishes(target):
                purpose = (target, (lead.start("tgt"), lead.end("tgt")))
            else:
                condition = text[low : lead.end("tgt")].strip()
            low = lead.start("main")
        elif (leading := _COND_LEAD.match(text, low, high)) is not None and _CLAUSAL.search(
            text, leading.start("main"), high
        ):
            condition = leading.group("cond").strip()
            named = _FOR_TARGET.match(condition)
            if named is not None and named.group("tgt").casefold() not in _BARE_TARGETS and self._establishes(named.group("tgt")):
                start = leading.start("cond") + named.start("tgt")
                purpose, condition = (named.group("tgt"), (start, start + len(named.group("tgt")))), ""
            low = leading.start("main")
        if (trail := _COND_TRAIL.search(text, low, high)) is not None:
            condition = "; ".join(part for part in (condition, trail.group("cond").strip()) if part)
            high = trail.start()
        purposeful = False
        if (tail := _PURPOSE_TRAIL.search(text, low, high)) is not None:
            high, purposeful = tail.start(), True
        low, high = _trim(text, low, high)
        if low >= high:
            return None
        prep = _Prep(anchor, condition, purpose, default, purposeful)
        for build in (
            self._negated_require,
            self._must_be_run,
            self._must,
            self._requires,
            self._compat,
            self._only_qualifier,
            self._supported_by,
            self._required_adjective,
            self._recommend,
            self._prefer,
            self._imperative,
        ):
            disclosure = build(text, low, high, prep)
            if disclosure is not None:
                return disclosure
        return None

    def _establishes(self, mention: str) -> bool:
        """Whether a mention names a participant, or a candidate set of them (not an unestablished thing)."""
        found = self._bind(mention)
        return found.standing != UNRESOLVED or found.reason == "UNRESOLVED_REFERENCE"

    def _make(
        self,
        text: str,
        prep: _Prep,
        subject: tuple[str, tuple[int, int]] | None,
        verb: str,
        polarity: str,
        modality: str,
        operand: tuple[int, int],
        construction: str,
        role: str = "",
        *,
        strip_preposition: bool = True,
        whole: bool = False,
    ) -> _Disclosure | None:
        """Assemble a disclosure from a clause's pieces; None when the subject phrase is not a subject.

        The subject is, in order, the clause's own (unless it is a bare "you" / "we"), the lead-in's name, the
        purpose adjunct's object, and last the card's own voice, bound as the mention "this model"."""
        own_voice = False
        if subject is not None and subject[0].casefold() in _FILLERS:
            subject = None
        if subject is not None and subject[0].casefold() not in _AGENTS:
            if len(subject[0].split()) > 6 or len(subject[0]) > 60:
                return None
            mention, span = subject
        elif prep.default is not None:
            mention, span = prep.default
        elif prep.purpose is not None:
            mention, span = prep.purpose
        else:
            mention, span, own_voice = _IMPLICIT, prep.anchor, True
        conjunction = role != "configuration"
        phrase = text[operand[0] : operand[1]].strip(" .:;").casefold()
        if phrase in _NOTHING:
            return None
        items = (
            []
            if phrase in _CATAPHORA
            else _operands(text, *operand, strip_preposition=strip_preposition, whole=whole, conjunction=conjunction)
        )
        if polarity == "positive" and (negated := _NEGATED_OBJECT.match(text, *operand)) is not None:
            if _ABSENCE.search(text, negated.start("rest"), operand[1]):
                return None  # "No prompt format found": a report of absence, not a negated requirement
            polarity = "negative"
            operand = (negated.start("rest"), operand[1])
            items = _operands(text, *operand, strip_preposition=strip_preposition, conjunction=conjunction)
        joiner = _joiner(text, operand) if len(items) > 1 and not whole else ""
        return _Disclosure(
            mention, span, verb, polarity, modality, items, construction, prep.anchor, role, prep.condition, joiner,
            own_voice=own_voice,
        )

    def _negated_require(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _NEGATED_REQUIRE.match(text, low, high)
        if found is None:
            return None
        return self._make(
            text, prep, _group(found, "subj"), "requires", "negative", "necessary",
            (found.start("obj"), found.end("obj")), "requirement-sentence",
        )

    def _must_be_run(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _MUST_BE_RUN.match(text, low, high)
        if found is None:
            return None
        verb, modality = _necessity(found.group("aux"))
        return self._make(
            text, prep, _group(found, "subj"), verb, "positive", modality, (found.start("obj"), found.end("obj")),
            "requirement-sentence", "runtime", strip_preposition=False,
        )

    def _must(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _MUST.match(text, low, high)
        if found is None:
            return None
        verb, modality = _necessity(found.group("aux"))
        action = " ".join(found.group("verb").casefold().split())
        subject = _group(found, "subj")
        if action == "be":
            # "The projector must be loaded": what must be present is the subject phrase; the holder is the card's.
            participle = found.group("obj").strip().casefold().rstrip(".")
            if subject is None or participle not in _PRESENCE:
                return None
            return self._make(
                text, prep, None, verb, "positive", modality, subject[1], "requirement-sentence", whole=True
            )
        return self._make(
            text, prep, subject, verb, "positive", modality, (found.start("obj"), found.end("obj")),
            "requirement-sentence", _VERB_ROLE.get(action, ""),
        )

    def _requires(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _REQUIRES.match(text, low, high)
        if found is None:
            return None
        modality = "possible" if {"may", "might"} & set(found.group("mods").casefold().split()) else "necessary"
        return self._make(
            text, prep, _group(found, "subj"), "requires", "positive", modality,
            (found.start("obj"), found.end("obj")), "requirement-sentence",
        )

    def _compat(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _COMPAT.match(text, low, high)
        if found is None:
            return None
        mods = set(found.group("mods").casefold().split())
        lead = (_group(found, "subj") or ("", (0, 0)))[0].casefold()
        only = "only" in mods or lead == "only" or "only" in found.group("cue").casefold().split()
        if found.group("neg") is not None:
            verb, polarity, modality = "runs_with", "negative", "asserted"
        elif only:
            verb, polarity, modality = "requires", "positive", "necessary"
        else:
            verb, polarity = "runs_with", "positive"
            modality = "recommended" if {"best", "ideally"} & mods else "asserted"
        return self._make(
            text, prep, _group(found, "subj"), verb, polarity, modality, (found.start("obj"), found.end("obj")),
            "compatibility-sentence", strip_preposition=False,
        )

    def _only_qualifier(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        """"vLLM/SGLang only on main branches": the operands, and the qualifier as the condition."""
        found = _ONLY_QUAL.match(text, low, high)
        if found is None or _CLAUSAL.search(found.group("obj")):
            return None
        qualifier = f"only {found.group('qprep').casefold()} {found.group('qual').strip()}"
        condition = "; ".join(part for part in (prep.condition, qualifier) if part)
        return self._make(
            text, replace(prep, condition=condition), None, "runs_with", "positive", "asserted",
            (found.start("obj"), found.end("obj")), "qualified-compatibility", strip_preposition=False,
        )

    def _supported_by(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        """"vLLM and SGLang only support GLM-4.7-Flash on their main branches": the runtimes are the operands, the
        model the subject (it must be a participant; a "support" whose subject is a model is a capability)."""
        found = _SUPPORTS.match(text, low, high)
        if found is None:
            return None
        target = found.group("tgt").strip()
        if self._bind(target).standing == UNRESOLVED or self._establishes(found.group("obj")):
            return None
        qualifier = ""
        if found.group("qprep"):
            qualifier = f"{'only ' if found.group('only') else ''}{found.group('qprep').casefold()} {found.group('qual').strip()}"
        condition = "; ".join(part for part in (prep.condition, qualifier) if part)
        return self._make(
            text, replace(prep, condition=condition), (target, (found.start("tgt"), found.end("tgt"))), "runs_with",
            "positive", "asserted", (found.start("obj"), found.end("obj")), "runtime-support", strip_preposition=False,
        )

    def _required_adjective(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _REQUIRED_ADJ.match(text, low, high)
        if found is None:
            return None
        phrase = found.group("obj").strip()
        if (
            phrase.casefold() in {"this", "that", "it", "which"}
            or len(phrase.split()) > 14
            or _CLAUSAL.search(phrase)
            or self._establishes(phrase)
        ):
            return None
        kind = found.group("kind").casefold()
        if kind in {"required", "needed", "necessary"}:
            verb, modality = "requires", "necessary"
        elif kind in {"sufficient", "enough"}:
            verb, modality = "runs_with", "asserted"
        else:
            verb, modality = "runs_with", "recommended"
        return self._make(
            text, prep, None, verb, "positive", modality, (found.start("obj"), found.end("obj")),
            "requirement-sentence", strip_preposition=False,
        )

    def _recommend(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        found = _RECOMMEND.match(text, low, high)
        if found is None:
            return None
        group = "obj" if found.group("obj") is not None else "obj2"
        return self._make(
            text, prep, None, "runs_with", "positive", "recommended", (found.start(group), found.end(group)),
            "recommendation",
        )

    def _prefer(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        """"Try to use the F32 version": a recommendation in the imperative."""
        found = _PREFER.match(text, low, high)
        if found is None:
            return None
        return self._make(
            text, prep, None, "runs_with", "positive", "recommended", (found.start("obj"), found.end("obj")),
            "recommendation",
        )

    def _imperative(self, text: str, low: int, high: int, prep: _Prep) -> _Disclosure | None:
        """"Download the latest llama.cpp to use them": an instruction whose purpose is to run the artifact."""
        found = _IMPERATIVE.match(text, low, high)
        if found is None or not prep.purposeful:
            return None
        return self._make(
            text, prep, None, "requires", "positive", "necessary", (found.start("obj"), found.end("obj")),
            "requirement-sentence", _VERB_ROLE.get(found.group("verb").casefold(), ""),
        )

    # -- fragments under a governing predicate -----------------------------------------------------------

    def _fragment(
        self,
        observation: Observation,
        low: int,
        high: int,
        governing: _Governing,
        subject: str | None,
        subject_span: tuple[int, int],
        construction: str,
    ) -> None:
        """A member of a governed list or lead-in: the heading's predicate, the source's literal operand."""
        text = observation.text
        low, high = _unpunctuated(text, low, high)
        if low >= high:
            return
        mention = subject or governing.subject
        voice = mention is None
        mention, span = (_IMPLICIT, (low, high)) if mention is None else (mention, subject_span)
        conjunction = governing.role != "configuration"
        polarity = "positive"
        if (negated := _NEGATED_OBJECT.match(text, low, high)) is not None:
            if _ABSENCE.search(text, negated.start("rest"), high):
                return
            polarity, low = "negative", negated.start("rest")
        items = _operands(text, low, high, conjunction=conjunction)
        self._emit(
            observation,
            _Disclosure(
                mention, span, governing.verb, polarity, governing.modality, items, construction, (low, high),
                governing.role, "", _joiner(text, (low, high)) if len(items) > 1 else "",
                firm=self.context.standing == "EXPLICIT", own_voice=voice,
            ),
        )

    # -- binding ---------------------------------------------------------------------------------------

    def _bind(self, mention: str) -> Binding:
        """Bind a mention through `bind_subject`, trying the plainer forms a clause's subject takes."""
        first = bind_subject(mention, self.roster, self.frame)
        if first.standing != UNRESOLVED or first.rule != "unestablished":
            return first
        words = mention.strip().split()
        stripped = words[1:] if words and words[0].casefold() in _DETERMINERS else words
        forms = [" ".join(stripped)]
        if len(stripped) > 1 and stripped[-1].casefold() in _GENERIC_TAILS:
            forms.append(" ".join(stripped[:-1]))
        for form in forms:
            if form and form != mention:
                found = bind_subject(form, self.roster, self.frame)
                if found.standing != UNRESOLVED or found.rule != "unestablished":
                    return found
        return self._variant_label(mention) or first

    def _variant_label(self, mention: str) -> Binding | None:
        """A name that is part of a variant's designation ("Q4_K_M" of `model-Q4_K_M.gguf`): bound when one variant
        holds it, an unresolved reference when several do.

        Every word of the mention must be part of the variant's designation, so another model's row ("qwen2 3B
        Q4_0") is no variant of this repository's, and at least one word must be shaped like a label (it holds a
        digit)."""
        tokens = [
            designation_key(word)
            for word in re.findall(r"[A-Za-z0-9][\w.\-]*", mention)
            if word.casefold() not in _DETERMINERS | _GENERIC_TAILS
        ]
        if not tokens or not any(len(key) >= 2 and any(char.isdigit() for char in key) for key in tokens):
            return None
        hits = {
            item.id: item
            for item in self.roster.of_kind("VARIANT")
            if item.key and all(key in item.key for key in tokens)
        }
        if len(hits) == 1:
            (only,) = hits.values()
            return Binding(mention, only.id, only.scope, "SUPPORTED", "variant-label")
        if hits:
            return Binding(mention, "", "", UNRESOLVED, "variant-label", tuple(hits), "UNRESOLVED_REFERENCE")
        return None

    # -- emission --------------------------------------------------------------------------------------

    def _emit(self, observation: Observation, disclosure: _Disclosure, first: int = 0) -> None:
        """Statements for a disclosure whose subject binds, else PARTIAL relations and residuals; then the joins."""
        binding = self._bind(disclosure.mention)
        block = observation.block
        reference = f"u:{block}:{disclosure.anchor[0]}:{disclosure.anchor[1]}"
        provenance = Provenance(EvidenceType.MODEL_CARD, reference, _EXTRACTOR)
        made: list[Statement] = []
        for number, item in enumerate(disclosure.items, first):
            role = _role_of(item.text, disclosure.role, disclosure.verb)
            identity = f"op:{block}:{item.span[0]}:{item.span[1]}:{disclosure.verb}:{number}"
            if binding.standing != UNRESOLVED:
                statement = self._statement(observation, disclosure, binding, item, role, identity, provenance)
                if statement.id not in self.out.seen:
                    self.out.seen.add(statement.id)
                    self.out.statements.append(statement)
                made.append(statement)
            else:
                self._partial(observation, disclosure, binding, item, role, identity, provenance)
            self._deictic(observation, item, reference, provenance)
        if len(made) > 1 and disclosure.joiner:
            self._join(disclosure, made, reference, provenance)

    def _statement(
        self,
        observation: Observation,
        disclosure: _Disclosure,
        binding: Binding,
        item: _Item,
        role: str,
        identity: str,
        provenance: Provenance,
    ) -> Statement:
        literal = Literal(
            subject=binding.participant,
            predicate=disclosure.verb,
            value=item.text,
            polarity=disclosure.polarity,
            evidence=(provenance,),
            modality=disclosure.modality,
            attribution=DEFAULT_ATTRIBUTION,
            condition=disclosure.condition,
        )
        warrants = [f"role={role}", f"binding={binding.rule}"]
        if disclosure.header:
            warrants.append(f"header={disclosure.header}")
        rule = Rule(f"{FAMILY}:{disclosure.construction}", "1", (self.context.id,), tuple(warrants))
        firm = binding.standing == "EXPLICIT" and (disclosure.firm or self.context.standing == "EXPLICIT")
        standing = Standing(Status.KNOWN if firm else Status.INTERPOLATED, Resolution.RESOLVED, (provenance,))
        return Statement(
            id=identity,
            source_ref=provenance.source_ref,
            body=literal,
            rule=rule,
            span=_source(observation, *item.span),
            standing=standing,
            scope=binding.scope,
        )

    def _partial(
        self,
        observation: Observation,
        disclosure: _Disclosure,
        binding: Binding,
        item: _Item,
        role: str,
        identity: str,
        provenance: Provenance,
    ) -> None:
        """A requirement whose holder is not settled: a PARTIAL relation of the verb's kind, and its residual."""
        subject = Operand(
            "REFERENCE",
            span=_source(observation, *disclosure.mention_span),
            expected="participant",
            candidates=binding.candidates,
        )
        operand = Operand("TERM", text=item.text, span=_source(observation, *item.span), role=role)
        relation = Relation(
            id=f"op-rel:{identity[3:]}",
            source_ref=provenance.source_ref,
            kind=disclosure.verb,
            operands=(subject, operand),
            status="PARTIAL",
            rule=Rule(f"{FAMILY}:{disclosure.construction}", "1", (self.context.id,), (f"role={role}",)),
            span=_source(observation, *item.span),
            context=self.context.id,
            evidence=(provenance,),
        )
        if relation.id not in self.out.seen:
            self.out.seen.add(relation.id)
            self.out.relations.append(relation)
            self._residual(
                observation,
                binding.reason or "UNRESOLVED_SUBJECT",
                disclosure.mention_span,
                disclosure.anchor,
                binding.candidates,
                relation.id,
            )

    def _join(self, disclosure: _Disclosure, made: list[Statement], reference: str, provenance: Provenance) -> None:
        relation = Relation(
            id=f"op-rel:{made[0].id[3:]}:{disclosure.joiner}",
            source_ref=reference,
            kind=disclosure.joiner,
            operands=tuple(Operand("STATEMENT", ref=statement.id) for statement in made),
            status="READ",
            rule=Rule(f"{FAMILY}:{disclosure.construction}", "1", (self.context.id,)),
            span=made[0].span,
            context=self.context.id,
            evidence=(provenance,),
        )
        if relation.id not in self.out.seen:
            self.out.seen.add(relation.id)
            self.out.relations.append(relation)

    def _residual(
        self,
        observation: Observation,
        reason: str,
        where: tuple[int, int],
        anchor: tuple[int, int],
        candidates: tuple[str, ...] = (),
        relation: str = "",
    ) -> None:
        block = observation.block
        identity = f"op-res:{block}:{where[0]}:{where[1]}:{reason}"
        if identity in self.out.seen:
            return
        self.out.seen.add(identity)
        reference = f"u:{block}:{anchor[0]}:{anchor[1]}"
        self.out.residuals.append(
            Residual(
                id=identity,
                source_ref=reference,
                family=FAMILY,
                reason=reason,
                span=_source(observation, *where),
                source=observation.text[where[0] : where[1]],
                context=self.context.id,
                relation=relation,
                candidates=candidates,
                evidence=(Provenance(EvidenceType.MODEL_CARD, reference, _EXTRACTOR),),
            )
        )

    # -- deictic operands --------------------------------------------------------------------------------

    def _deictic(self, observation: Observation, item: _Item, reference: str, provenance: Provenance) -> None:
        """An operand like "that branch": linked to the one earlier mention of that kind, else left open."""
        found = _DEICTIC.match(item.text)
        if found is None:
            return
        noun = " ".join(found.group("noun").casefold().split())
        identity = f"op-rel:{observation.block}:{item.span[0]}:{item.span[1]}:REFERENCE"
        if identity in self.out.seen:
            return
        self.out.seen.add(identity)
        antecedents = self._antecedents(noun, observation, item.span[0])
        span = _source(observation, *item.span)
        term = Operand("TERM", text=item.text, span=span)
        rule = Rule(f"{FAMILY}:deictic-operand", "1", (self.context.id,))
        if len(antecedents) == 1:
            text, ablock, low, high = antecedents[0]
            other = Operand("TERM", text=text, span=_source(self.observations[ablock], low, high))
            self.out.relations.append(
                Relation(identity, reference, "REFERENCE", (term, other), "READ", rule, span, self.context.id, (provenance,))
            )
            return
        candidates = tuple(f"a:{ablock}:{low}:{high}" for _, ablock, low, high in antecedents)
        open_operand = Operand("REFERENCE", span=span, expected=noun, candidates=candidates)
        self.out.relations.append(
            Relation(
                identity, reference, "REFERENCE", (term, open_operand), "PARTIAL", rule, span, self.context.id,
                (provenance,),
            )
        )
        self._residual(observation, "UNRESOLVED_REFERENCE", item.span, item.span, candidates, identity)

    def _antecedents(self, noun: str, observation: Observation, before: int) -> list[tuple[str, int, int, int]]:
        """The distinct earlier mentions (this context, before the operand) of the kind `noun` names.

        The first tier of patterns that finds any decides; a branch is named by "branch X" or "X branch"."""
        for tier in _ANTECEDENTS.get(noun, ()):
            found: dict[str, tuple[str, int, int, int]] = {}
            for block, low, high, text in self.history:
                if block == observation.block and low >= before:
                    continue
                for pattern in tier:
                    for match in pattern.finditer(text):
                        group = _mentioned(match)
                        if group is not None:
                            start, stop = match.span(group)
                            name = match.group(group)
                            mention = _mention(text, match, group)
                            found.setdefault(name.casefold(), (mention, block, low + start, low + stop))
            if found:
                return list(found.values())
        return []

    # -- code fences -----------------------------------------------------------------------------------

    def _code(self, observation: Observation) -> None:
        lines = split_lines(observation.text)
        imported: set[str] = set()
        index = 0
        while index < len(lines):
            start = lines[index][0]
            end = start + len(lines[index][2])
            content = lines[index][2].rstrip()
            while content.endswith("\\") and index + 1 < len(lines):
                index += 1
                content = content[:-1].rstrip() + " " + lines[index][2].strip()
                end = lines[index][0] + len(lines[index][2])
            index += 1
            command = _PROMPT.sub("", content.strip())
            if command and not command.startswith(("#", "//")):
                self._line(observation, command, (start, end), imported)

    def _line(self, observation: Observation, command: str, anchor: tuple[int, int], imported: set[str]) -> None:
        found: list[tuple[str, str, str, str]] = []  # (verb, role, literal operand, construction)
        importing = _PY_IMPORT.match(command)
        if importing is not None:
            modules = [importing.group("mod")] if importing.group("mod") else importing.group("mods").split(",")
            for module in modules:
                root = module.strip().split(" as ")[0].split(".")[0].strip()
                if root and root not in _STDLIB and root not in imported:
                    imported.add(root)
                    found.append(("requires", "dependency", root, "python-import"))
        elif _KEYWORD.search(command):
            found.append(("requires", "configuration", "trust_remote_code=True", "python-keyword"))
        else:
            found.extend(_commands(command))
        for number, (verb, role, value, construction) in enumerate(found):
            modality = "necessary" if verb == "requires" else "asserted"
            disclosure = _Disclosure(
                _IMPLICIT, anchor, verb, "positive", modality, [_Item(value, anchor)], construction, anchor, role,
                own_voice=True,
            )
            self._emit(observation, disclosure, number)

    # -- tables ----------------------------------------------------------------------------------------

    def _table(self, observation: Observation) -> None:
        text = observation.text
        lines = split_lines(text)
        if len(lines) < 3 or not is_delimiter_row(lines[1][2]):
            return
        grid = [row_cells(text, start, start + len(content)) for start, _, content in lines]
        header = [_plain(text[low:high]) for low, high in grid[0]]
        if len(header) < 2:
            return
        if _norm(header[0]) in _CONFIG_CORNERS:
            self._settings(observation, grid, header[0])
            return
        columns = {
            number: governing
            for number, label in enumerate(header)
            if (governing := _govern(_norm(label), claimed_by_others=False)) is not None
        }
        named = 0 not in columns
        for row in grid[2:]:
            for number, governing in columns.items():
                if number < len(row) and not (named and number == 0):
                    self._cell(observation, row, number, governing, header[number], named)

    def _cell(
        self,
        observation: Observation,
        row: list[tuple[int, int]],
        number: int,
        governing: _Governing,
        header: str,
        named: bool,
    ) -> None:
        """One cell of a table column that names what it holds: an operand of the row's subject."""
        text = observation.text
        low, high = row[number]
        cell = _plain(text[low:high])
        if not cell or cell.casefold() in _PLACEHOLDER:
            return
        label = _plain(text[row[0][0] : row[0][1]]) if named else ""
        mention, span = (label, row[0]) if label else (_IMPLICIT, (low, high))
        items = _operands(text, low, high, conjunction=governing.role != "configuration")
        joiner = _joiner(text, (low, high)) if len(items) > 1 else ""
        self._emit(
            observation,
            _Disclosure(
                mention, span, governing.verb, "positive", governing.modality, items, "table-column", (low, high),
                governing.role, "", joiner, header=header, own_voice=not label,
            ),
        )

    def _settings(self, observation: Observation, grid: list[list[tuple[int, int]]], corner: str) -> None:
        """A `Parameter | Value` table: each row is one configuration pair the card gives for its artifact."""
        text = observation.text
        modality = self.base.modality if self.base is not None and self.base.role == "configuration" else "asserted"
        for row in grid[2:]:
            if len(row) < 2:
                continue
            key, value = _plain(text[row[0][0] : row[0][1]]), _plain(text[row[1][0] : row[1][1]])
            if key and value and value.casefold() not in _PLACEHOLDER:
                span = (row[0][0], row[1][1])
                self._emit(
                    observation,
                    _Disclosure(
                        _IMPLICIT, span, "runs_with", "positive", modality, [_Item(f"{key}: {value}", span)],
                        "settings-table", span, "configuration", header=corner, own_voice=True,
                    ),
                )


def _mentioned(match: re.Match[str]) -> str | None:
    """The group of an antecedent match that names the thing ("post" before "pre" for a branch), if it is a name."""
    names = match.groupdict()
    for group in ("name", "post", "pre"):
        value = names.get(group)
        if value and value.casefold() not in _STOP_NAMES:
            return group
    return None


def _mention(text: str, match: re.Match[str], group: str) -> str:
    """The text of an antecedent mention: the whole match, less a trailing word that did not name the thing."""
    end = match.end(0)
    if group == "pre" and match.groupdict().get("post"):
        end = match.start("post")
    return text[match.start() : end].strip()


def _necessity(auxiliary: str) -> tuple[str, str]:
    """(verb, modality) of a modal: a must is a necessity, a should a recommendation."""
    if " ".join(auxiliary.casefold().split()) in {"should", "ought to"}:
        return "runs_with", "recommended"
    return "requires", "necessary"


# ---------------------------------------------------------------------------------------------------
# Antecedents of deictic operands
# ---------------------------------------------------------------------------------------------------

_CONFIG_CORNERS = frozenset({"parameter", "parameters", "setting", "settings", "option", "options", "flag", "key"})
_PULL_REQUEST = re.compile(r"(?:pull\s+request|PR)\s*(?P<name>#?\d+)", re.IGNORECASE)
_VERSION_MENTION = re.compile(r"\b(?:version|release|build)\s+(?P<name>v?\d[\w.\-]*)", re.IGNORECASE)
_BRANCH_MENTION = re.compile(
    r"(?:(?P<pre>[\w.\-/#]+)\s+)?branch(?:es)?\b(?:\s+(?:named\s+|called\s+)?(?P<post>[\w.\-/]+))?", re.IGNORECASE
)
_ANTECEDENTS: dict[str, tuple[tuple[re.Pattern[str], ...], ...]] = {
    # Tiers: a named branch before the pull request or link that carries it.
    "branch": ((_BRANCH_MENTION,), (_PULL_REQUEST, re.compile(r"/(?:tree|pull)/(?P<name>[^\s)\]>]+)"))),
    "pr": ((_PULL_REQUEST,),),
    "pull request": ((_PULL_REQUEST,),),
    "fork": (
        (
            re.compile(r"(?P<name>[\w.\-]+/[\w.\-]+)\s+fork\b", re.IGNORECASE),
            re.compile(r"\bfork\s+(?:of\s+)?(?P<name>[\w.\-]+/[\w.\-]+)", re.IGNORECASE),
        ),
    ),
    "commit": ((re.compile(r"\bcommit\s+(?P<name>[0-9a-f]{7,40})\b", re.IGNORECASE),),),
    "version": ((_VERSION_MENTION,),),
    "release": ((_VERSION_MENTION,),),
    "build": ((_VERSION_MENTION,),),
}


# ---------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------

_Found = tuple[str, str, str, str]
"""One operating disclosure of a line: (verb, role, literal operand, construction)."""


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command, comments=True)
    except ValueError:
        return command.split()


def _commands(command: str) -> list[_Found]:
    """The operating disclosures of one shell line, each simple command of a chain read on its own."""
    found: list[_Found] = []
    segment: list[str] = []
    for token in [*_tokens(command), ";"]:
        if token in _CHAIN:
            if segment:
                found.extend(_segment(segment))
            segment = []
        else:
            segment.append(token)
    return found


def _segment(tokens: list[str]) -> list[_Found]:
    environment: list[str] = []
    while tokens and _ENV_ASSIGNMENT.match(tokens[0]):
        environment.append(tokens.pop(0))
    while tokens and tokens[0] in _PREFIX_COMMANDS:
        tokens.pop(0)
    if not tokens:
        return []
    installed = _install(tokens)
    if installed is not None:
        return installed
    if tokens[0] == "git":
        return _branch(tokens)
    return _launch(tokens, environment)


def _install(tokens: list[str]) -> list[_Found] | None:
    """The packages of a package-manager install line, or None when the line is not one."""
    head = tokens[0]
    rest: list[str] | None = None
    if head in {"pip", "pip3"} and tokens[1:2] == ["install"]:
        rest = tokens[2:]
    elif head == "uv" and tokens[1:3] == ["pip", "install"]:
        rest = tokens[3:]
    elif head == "uv" and tokens[1:2] == ["add"]:
        rest = tokens[2:]
    elif head in {"python", "python3"} and tokens[1:4] == ["-m", "pip", "install"]:
        rest = tokens[4:]
    elif head in _SYSTEM_INSTALLERS and "install" in tokens[1:3]:
        rest = tokens[tokens.index("install") + 1 :]
    if rest is None:
        return None
    packages: list[_Found] = []
    skip = False
    for token in rest:
        if skip:
            skip = False
        elif token in _INSTALL_FLAGS_WITH_ARGUMENT:
            skip = True
        elif token and not token.startswith("-") and token != "." and not token.endswith(".txt"):
            packages.append(("requires", "dependency", token, "pip-install"))
    return packages


def _branch(tokens: list[str]) -> list[_Found]:
    """The branch a `git clone -b` or `git checkout` line names."""
    action, rest = tokens[1:2], tokens[2:]
    if action == ["clone"]:
        for flag in ("-b", "--branch"):
            if flag in rest and rest.index(flag) + 1 < len(rest):
                return [("requires", "runtime", rest[rest.index(flag) + 1], "git-branch")]
    elif action in (["checkout"], ["switch"]) and not {"-b", "-c", "--"} & set(rest):
        names = [token for token in rest if not token.startswith("-")]
        if names:
            return [("requires", "runtime", names[0], "git-branch")]
    return []


def _launch(tokens: list[str], environment: list[str]) -> list[_Found]:
    """A launch command: its runtime, its configuration flags and the environment assignments before it."""
    executable = tokens[0].rsplit("/", 1)[-1]
    arguments = tokens[1:]
    if executable in {"python", "python3", "py"}:
        if arguments[:1] != ["-m"] or len(arguments) < 2:
            return []
        runtime = arguments[1].split(".")[0]
        if runtime in _NOT_RUNTIME_MODULES:
            return []
        arguments = arguments[2:]
    elif (
        executable in _NOT_RUNTIME
        or _COMMAND_NAME.match(executable) is None
        or "(" in tokens[0]
        or arguments[:1] in (["="], ["+="], [":="])
    ):
        return []
    else:
        runtime = executable
    found: list[_Found] = [("runs_with", "runtime", runtime, "launch-command")]
    found.extend(("runs_with", "configuration", item, "environment-assignment") for item in environment)
    index = 0
    while index < len(arguments):
        token = arguments[index]
        index += 1
        if not token.startswith("-"):
            continue
        name, equals, value = token.partition("=")
        takes_value = not equals and index < len(arguments) and not arguments[index].startswith("-")
        if takes_value:
            value = arguments[index]
            index += 1
        if name not in _STRUCTURAL_FLAGS:
            literal = f"{name}={value}" if equals else f"{name} {value}" if value else name
            found.append(("runs_with", "configuration", literal, "launch-flag"))
    return found


__all__ = [
    "FAMILY",
    "ROLES",
    "VERBS",
    "operand_role",
    "read_operating",
]

"""What the writer is allowed to remember.

Every condition sees the same premise, the same outline beat, and the same
planted canon **in chapter 1 only**. From chapter 2 the canon block is withheld,
so what survives is whatever that condition's memory carries forward. Repeating
the canon in every prompt would test prompt-following, not memory.

The conditions form a ladder of what production systems actually do, ending at
the two that differ only in whether the carried state may be revised.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from dsg.generate.canon import SIZE_FACTOR, Premise, beat_size
from dsg.generate.prompt import (
    TEMPLATES,
    background_memory,
    load_example,
    plain_digest,
    state_memory,
    writer_messages,
    writer_prompt,
)
from dsg.store import NarrativeState

# Memory kinds: what the writer is given about everything before this chapter.
MEMORIES = (
    "none",             # premise + beat only: the floor
    "last-chapter",     # + the previous chapter verbatim
    "rolling-summary",  # + a running summary the model maintains
    "full-context",     # + every previous chapter, truncated to the window
    "append-only-state",# + a state digest that can never be revised
    "dsg-state",        # + a state digest under the full revision calculus
    "dsg-repair",       # + the same digest, and the graph may reject a chapter
    "dsg-hybrid",       # + the digest AND the previous chapter
    "dsg-hybrid-repair",# + both, and the graph may reject a chapter
    "beat-retrieval",   # + only the canon the *next beat* implicates
    "beat-hybrid",      # + that, and the previous chapter
    "beat-hybrid-repair",# + both, and the graph may reject a chapter
    "canon-state",      # + a digest of a state seeded with the planted canon
    "canon-hybrid",     # + that digest AND the previous chapter
    "canon-hybrid-repair",# + both, and the graph may reject a chapter
)

STATE_MEMORIES = (
    "append-only-state", "dsg-state", "dsg-repair",
    "dsg-hybrid", "dsg-hybrid-repair",
    "beat-retrieval", "beat-hybrid", "beat-hybrid-repair",
    "canon-state", "canon-hybrid", "canon-hybrid-repair",
)

# Memories whose chapter is checked against the graph before it is accepted.
GUARDED_MEMORIES = ("dsg-repair", "dsg-hybrid-repair", "beat-hybrid-repair",
                    "canon-hybrid-repair")

# Memories whose state starts from the planted canon, written in as AUTHORED
# facts before chapter 1 (``dsg.generate.run.seed_canon``). Every other state
# reads the canon back out of chapter 1, as a reader would; a writer already
# knows it, and under dsg-state the read-back held about 4 of 8 facts.
SEEDED_MEMORIES = ("canon-state", "canon-hybrid", "canon-hybrid-repair")

# A condition is a (backbone variant, memory) pair, written "variant:memory".
# Pairing them inside one run keeps every comparison within-story: the effect of
# memory is read down a variant, the effect of training across variants at the
# same memory.
CONDITIONS = (
    "base:none",
    "base:last-chapter",
    "base:rolling-summary",
    "base:full-context",
    "base:append-only-state",
    "base:dsg-state",
    "tuned:full-context",
    "tuned:dsg-state",
    "tuned:dsg-repair",
)

# The base-only ladder used after the fine-tuned writer degenerated into
# corpus pastiche: its numbers were not comparable, so it is excluded until
# retrained. These six isolate what the state is worth against the practical
# alternatives, at matched premise adherence.
BASE_LADDER = (
    "base:none",
    "base:last-chapter",
    "base:full-context",
    "base:dsg-state",
    "base:dsg-hybrid",
    "base:dsg-hybrid-repair",
)

# The retrieval ladder: the untested cell that both this project's evidence
# and the prior literature point at. `last-chapter` (0.308) is the incumbent
# every new condition has to beat; `dsg-state` (0.588) is the known-failing
# serialisation, kept as a negative control.
# Test time selection: draw k candidates for the same chapter and let the graph
# rank them. The random arm is the control that separates "the graph helped"
# from "four samples helped"; both draw the same k at the same budget.
SELECTION_LADDER = (
    "base:last-chapter",                  # incumbent, one sample
    "base:last-chapter@bo4-random",       # same budget, chosen blind
    "base:last-chapter@bo4-graph",        # same budget, ranked by the graph
    "base:full-context",                  # strong baseline, five times the context
)

# The engine as a writer would run it: the canon is authored into the graph, not
# read back from chapter 1, and prose cannot overwrite it. Ladder for the laptop
# pilot (dsg.generate.local), against the incumbents it has to beat.
CANON_LADDER = (
    "base:none",
    "base:last-chapter",
    "base:full-context",
    "base:dsg-hybrid",
    "base:canon-state",
    "base:canon-hybrid",
    "base:canon-hybrid-repair",
)

RETRIEVAL_LADDER = (
    "base:none",
    "base:last-chapter",
    "base:full-context",
    "base:beat-retrieval",
    "base:beat-hybrid",
    "base:beat-hybrid-repair",
)


# The prose template against the classic one, at the same memory, in one run.
# `last-chapter` is the incumbent and `dsg-hybrid` the system's best cell; both
# already carry recent text, so the prose arm's continuity cue adds the least.
PROSE_LADDER = (
    "base:last-chapter",
    "base:last-chapter~prose",
    "base:dsg-hybrid",
    "base:dsg-hybrid~prose",
)


# Chapter sampling. The published ladders keep exactly what they ran with. The
# prose ladder raises the cap for BOTH of its arms -- the smoke run showed the
# 7B writes 570-700 words whatever it is asked, so 900 tokens cut over half
# the chapters mid-sentence -- and adds a mild repetition penalty, because both
# arms looped lines of dialogue. Recorded in each run's meta.
CHAPTER_SAMPLING: dict[str, float] = {"max_tokens": 900}
LADDER_SAMPLING: dict[str, dict[str, float]] = {
    "prose": {"max_tokens": 1400, "repetition_penalty": 1.1},
}


def chapter_sampling(ladder: str) -> dict[str, float]:
    return dict(LADDER_SAMPLING.get(ladder, CHAPTER_SAMPLING))


def parse_selection(condition: str) -> tuple[int, str]:
    """How many candidates to draw for this condition, and how to pick one.

    Encoded as ``variant:memory@k-strategy``; a plain condition means one
    candidate taken as written.
    """
    if "@" not in condition:
        return 1, "first"
    _, _, spec = condition.partition("@")
    k_text, _, strategy = spec.partition("-")
    try:
        k = max(1, int(k_text.lstrip("bo") or 1))
    except ValueError:
        k = 1
    return k, (strategy or "first")


def split_condition(condition: str) -> tuple[str, str]:
    base = condition.split("@", 1)[0].split("~", 1)[0]
    variant, _, memory = base.partition(":")
    return (variant, memory) if memory else ("base", variant)


def template_of(condition: str) -> str:
    """The writer template, tagged as ``variant:memory~template@k-strategy``."""
    base = condition.split("@", 1)[0]
    _, tagged, template = base.partition("~")
    if not tagged:
        return "classic"
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r} in {condition!r}")
    return template


def memory_of(condition: str) -> str:
    return split_condition(condition)[1]


def variant_of(condition: str) -> str:
    return split_condition(condition)[0]



def check_conditions(conditions: tuple[str, ...]) -> None:
    """Refuse combinations a run cannot honestly serve.

    The adapter was trained on the classic prompt; serving it the prose one
    would measure formatting drift, not the template. Until a writer is trained
    on prose, the tuned arm stays classic.
    """
    for condition in conditions:
        template = template_of(condition)
        if variant_of(condition) == "tuned" and template != "classic":
            raise ValueError(
                f"{condition!r}: the tuned writer was trained on the classic "
                f"template and cannot be served the {template!r} one"
            )


def resolve_example(
    conditions: tuple[str, ...], example_path: str = "", no_example: bool = False
) -> str:
    """The voice example a run will use, refusing every accidental omission.

    A prose run without its example is a different treatment, and on a paid
    run that should only ever be a decision: so it needs ``no_example`` said
    out loud, and the shipped placeholder never counts as an example.
    """
    has_prose = any(template_of(c) == "prose" for c in conditions)
    if no_example:
        if example_path:
            raise ValueError("pass either --example-path or --no-example, not both")
        return ""
    example = load_example(example_path)
    if not has_prose:
        if example_path:
            raise ValueError("--example-path only applies to a ladder with prose conditions")
        return ""
    if not example:
        where = f"{example_path} is still the placeholder" if example_path else "none given"
        raise ValueError(
            f"prose conditions need a voice example ({where}); supply one with "
            "--example-path, or pass --no-example to run without one on purpose"
        )
    return example

# Backwards-compatible alias used by the state-policy map.
STATE_CONDITIONS = STATE_MEMORIES



SUMMARY_PROMPT = """Update the running story summary.

Previous summary:
{summary}

New chapter:
{chapter}

Write an updated summary of the whole story so far in at most {words} words.
Keep concrete established details -- names, appearances, materials, occupations,
family relations, places -- because later chapters depend on them. Output only
the summary.

SUMMARY:"""


@dataclass(slots=True)
class StoryRun:
    """Per-(story, condition) generation state."""

    story_id: str
    condition: str
    chapters: list[str] = field(default_factory=list)
    summary: str = ""
    state: NarrativeState | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(self.chapters)


def _truncate_head_and_tail(chapters: list[str], budget_chars: int) -> str:
    """Keep the opening (where canon was established) and the most recent text.

    This is what a careful long-context user does when the window runs out, so
    it is the fair form of the baseline rather than a naive tail truncation that
    would drop the canon and hand us the result.
    """
    if not chapters:
        return ""
    joined = "\n\n".join(chapters)
    if len(joined) <= budget_chars:
        return joined
    head = chapters[0][: budget_chars // 3]
    tail_budget = budget_chars - len(head) - 40
    tail: list[str] = []
    for chapter in reversed(chapters[1:]):
        if sum(len(c) for c in tail) + len(chapter) > tail_budget:
            break
        tail.append(chapter)
    return head + "\n\n[...]\n\n" + "\n\n".join(reversed(tail))


def prose_framing(digest: str) -> str:
    """How the prose template shows a state: plain phrases, as background."""
    return background_memory(plain_digest(digest))


def build_memory(
    run: StoryRun, budget_chars: int = 24_000, beat: str = "",
    framing: Callable[[str], str] = state_memory,
) -> str:
    """The memory block for the next chapter, under this run's condition.

    ``framing`` is how a state digest is presented; the selection of facts and
    every other memory kind are the same under either template.
    """
    if not run.chapters:
        return ""
    condition = memory_of(run.condition)
    if condition == "none":
        return ""
    if condition == "last-chapter":
        return f"The previous chapter:\n{run.chapters[-1]}"
    if condition == "rolling-summary":
        return f"The story so far:\n{run.summary}"
    if condition == "full-context":
        return (
            "The story so far:\n"
            + _truncate_head_and_tail(run.chapters, budget_chars)
        )
    if condition in ("beat-retrieval", "beat-hybrid", "beat-hybrid-repair"):
        # Query the state with the beat rather than serialising all of it. A
        # beat names two or three people; retrieving only their canon leaves
        # room for the recent text instead of displacing it.
        digest = framing(
            run.state.beat_digest(beat) if run.state is not None else ""
        )
        if condition == "beat-retrieval" or not run.chapters:
            return digest
        return f"{digest}\n\nThe previous chapter:\n{run.chapters[-1]}"
    if condition in ("dsg-hybrid", "dsg-hybrid-repair", "canon-hybrid",
                     "canon-hybrid-repair"):
        # A digest and the recent text are not rivals. Forcing a choice between
        # them is an artefact of the ablation, not something a real writer would
        # do: the digest carries what must stay true, the previous chapter
        # carries voice and immediate continuity.
        digest = framing(run.state.fact_digest() if run.state is not None else "")
        return f"{digest}\n\nThe previous chapter:\n{run.chapters[-1]}"
    if condition in STATE_MEMORIES:
        return framing(run.state.fact_digest() if run.state is not None else "")
    raise ValueError(f"unknown condition {condition!r}")


def build_chapter_prompt(
    premise: Premise, run: StoryRun, chapter: int, total: int, words: int = 500
) -> str:
    """Canon is supplied for chapter 1 only; after that memory has to carry it."""
    header = (
        f"Setting: {premise.setting}\n"
        f"Characters: {', '.join(premise.characters)}"
    )
    if chapter == 1:
        header += (
            "\n\nEstablished details that must hold for the whole novel "
            "(state them naturally in this chapter):\n"
            + premise.canon_block()
        )
    return writer_prompt(
        title=premise.title,
        header=header,
        memory=build_memory(run, beat=premise.beats[(chapter - 1) % len(premise.beats)]),
        beat=premise.beats[(chapter - 1) % len(premise.beats)],
        chapter=chapter,
        words=words,
    )


def prose_size(beat: str, chapter: int) -> str:
    """The beat's size, except that chapter 1 is never small: it plants the canon."""
    size = beat_size(beat)
    return "medium" if chapter == 1 and size == "small" else size


def chapter_budget(premise: Premise, run: StoryRun, chapter: int, words: int) -> int:
    """The word budget the writer is asked for: flat for classic, per beat for prose."""
    if template_of(run.condition) == "classic":
        return words
    beat = premise.beats[(chapter - 1) % len(premise.beats)]
    return round(words * SIZE_FACTOR[prose_size(beat, chapter)])


def build_chapter_messages(
    premise: Premise, run: StoryRun, chapter: int, total: int, words: int = 500,
    example: str = "",
) -> list[dict]:
    """The chat turns for one chapter under this run's template.

    Classic is exactly ``build_chapter_prompt`` as a single user turn. Prose
    keeps the same rule on canon -- given in chapter 1 only -- and the same
    memory content; what changes is how it is asked.
    """
    if template_of(run.condition) == "classic":
        if example.strip():
            raise ValueError("the classic template takes no example passage")
        return [{"role": "user",
                 "content": build_chapter_prompt(premise, run, chapter, total, words)}]
    beats = premise.beats
    beat = beats[(chapter - 1) % len(beats)]
    return writer_messages(
        "prose",
        example=example,
        title=premise.title,
        header=(
            f"Setting: {premise.setting}\n"
            f"Characters: {', '.join(premise.characters)}"
        ),
        canon=premise.canon_block() if chapter == 1 else "",
        memory=build_memory(run, beat=beat, framing=prose_framing),
        previous=run.chapters[-1] if run.chapters else "",
        beat=beat,
        next_beat=beats[chapter % len(beats)] if chapter < total else "",
        chapter=chapter,
        total=total,
        words=chapter_budget(premise, run, chapter, words),
        size=prose_size(beat, chapter),
    )


def build_summary_prompt(run: StoryRun, chapter_text: str, words: int = 220) -> str:
    return SUMMARY_PROMPT.format(
        summary=run.summary or "(nothing yet)", chapter=chapter_text, words=words
    )

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field


_TOOL_KEYWORDS = {
    "hammer": "hammer",
    "mallet": "mallet",
    "hand": "hand",
    "fist": "fist",
    "stick": "stick",
    "metal": "metal object",
    "tool": "tool",
}

_THREAT_WORDS = {"raise", "raised", "hover", "loom", "approach", "threat", "above", "near"}
_IMPACT_WORDS = {"hit", "smash", "strike", "crack", "impact", "slam", "blow", "hammered"}


@dataclass(slots=True)
class MemoryEntry:
    scene: str
    mode: str
    line: str
    tool: str | None
    threat_seen: bool
    impact_seen: bool
    pain_delta: int


@dataclass(slots=True)
class ContinuityState:
    total_beats: int
    pain_score: int
    impact_count: int
    threat_count: int
    dominant_mode: str
    last_tool: str | None
    unresolved_threat: bool
    recent_pattern: str
    emotional_instruction: str
    event_log: list[str] = field(default_factory=list)
    audience_context: str = "No audience speech remembered yet."
    latest_audience_line: str | None = None


class RollingMemory:
    def __init__(self, max_entries: int = 8) -> None:
        self._entries: deque[MemoryEntry] = deque(maxlen=max_entries)
        self._audience_lines: deque[str] = deque(maxlen=5)
        self._operator_note = ""

    def add(self, scene: str, mode: str, line: str) -> None:
        combined = f"{scene} {line}".lower()
        tool = self._extract_tool(combined)
        threat_seen = mode in {"anticipation", "lure"} and self._contains_any(combined, _THREAT_WORDS)
        impact_seen = mode == "impact" or self._contains_any(combined, _IMPACT_WORDS)
        pain_delta = 2 if impact_seen else 1 if mode in {"aftermath", "anticipation"} else 0
        self._entries.append(
            MemoryEntry(
                scene=scene,
                mode=mode,
                line=line,
                tool=tool,
                threat_seen=threat_seen,
                impact_seen=impact_seen,
                pain_delta=pain_delta,
            )
        )

    def render(self) -> str:
        if not self._entries:
            return "No prior moments yet."

        lines = []
        for index, entry in enumerate(self._entries, start=1):
            tags = []
            if entry.tool:
                tags.append(f"tool={entry.tool}")
            if entry.threat_seen:
                tags.append("threat")
            if entry.impact_seen:
                tags.append("impact")
            tag_text = ", ".join(tags) if tags else "none"
            lines.append(
                f"{index}. mode={entry.mode!r}; tags={tag_text}; scene={entry.scene!r}; line={entry.line!r}"
            )
        return "\n".join(lines)

    def add_audience_utterance(self, text: str) -> None:
        cleaned = " ".join(text.split()).strip()
        if cleaned:
            self._audience_lines.append(cleaned)

    def clear(self) -> None:
        self._entries.clear()
        self._audience_lines.clear()

    def clear_audience(self) -> None:
        self._audience_lines.clear()

    def set_operator_note(self, note: str) -> None:
        self._operator_note = " ".join(note.split()).strip()

    def operator_note(self) -> str:
        return self._operator_note

    def render_audience(self) -> str:
        if not self._audience_lines:
            return "No audience speech remembered yet."
        return "\n".join(
            f"{index}. audience={line!r}"
            for index, line in enumerate(self._audience_lines, start=1)
        )

    def continuity_state(self) -> ContinuityState:
        if not self._entries:
            return ContinuityState(
                total_beats=0,
                pain_score=0,
                impact_count=0,
                threat_count=0,
                dominant_mode="none",
                last_tool=None,
                unresolved_threat=False,
                recent_pattern="No interaction history yet.",
                emotional_instruction="Begin by orienting to the scene and establishing a fragile point of view.",
            )

        entries = list(self._entries)
        pain_score = sum(entry.pain_delta for entry in entries)
        impact_count = sum(1 for entry in entries if entry.impact_seen)
        threat_count = sum(1 for entry in entries if entry.threat_seen)
        mode_counts = Counter(entry.mode for entry in entries)
        dominant_mode = mode_counts.most_common(1)[0][0]
        last_tool = next((entry.tool for entry in reversed(entries) if entry.tool), None)

        unresolved_threat = False
        for entry in reversed(entries):
            if entry.impact_seen:
                unresolved_threat = False
                break
            if entry.threat_seen:
                unresolved_threat = True
                break

        recent_pattern = self._build_recent_pattern(
            impact_count=impact_count,
            threat_count=threat_count,
            last_tool=last_tool,
            unresolved_threat=unresolved_threat,
        )
        emotional_instruction = self._build_emotional_instruction(
            pain_score=pain_score,
            impact_count=impact_count,
            unresolved_threat=unresolved_threat,
        )
        event_log = self._build_event_log(entries)

        return ContinuityState(
            total_beats=len(entries),
            pain_score=pain_score,
            impact_count=impact_count,
            threat_count=threat_count,
            dominant_mode=dominant_mode,
            last_tool=last_tool,
            unresolved_threat=unresolved_threat,
            recent_pattern=recent_pattern,
            emotional_instruction=emotional_instruction,
            event_log=event_log,
            audience_context=self._build_audience_context(list(self._audience_lines)),
            latest_audience_line=self._audience_lines[-1] if self._audience_lines else None,
        )

    @staticmethod
    def _contains_any(text: str, words: set[str]) -> bool:
        return any(word in text for word in words)

    @staticmethod
    def _extract_tool(text: str) -> str | None:
        for keyword, label in _TOOL_KEYWORDS.items():
            if keyword in text:
                return label
        return None

    @staticmethod
    def _build_recent_pattern(
        impact_count: int,
        threat_count: int,
        last_tool: str | None,
        unresolved_threat: bool,
    ) -> str:
        parts: list[str] = []
        if impact_count:
            parts.append(f"The toy remembers {impact_count} impact-like moments.")
        if threat_count:
            parts.append(f"It has registered {threat_count} threatening approaches.")
        if last_tool:
            parts.append(f"The last recurring object of concern was {last_tool}.")
        if unresolved_threat:
            parts.append("The most recent beat still feels unfinished, as if danger is hanging in the air.")
        return " ".join(parts) if parts else "Recent history is emotionally light and exploratory."

    @staticmethod
    def _build_emotional_instruction(
        pain_score: int,
        impact_count: int,
        unresolved_threat: bool,
    ) -> str:
        if impact_count >= 2 or pain_score >= 4:
            return (
                "Carry visible memory of prior harm into the present. Sound wary, accusatory, and physically "
                "anticipatory, as if the body remembers what the audience may do again."
            )
        if unresolved_threat:
            return (
                "Speak as if bracing for something not yet completed. Let anticipation shape the tone more than relief."
            )
        if pain_score > 0:
            return "Retain a trace of hurt and vigilance even if the frame currently looks calm."
        return "Use continuity lightly; curiosity and baiting can still dominate."

    @staticmethod
    def _build_event_log(entries: list[MemoryEntry]) -> list[str]:
        events: list[str] = []
        for entry in entries[-4:]:
            event_bits = [entry.mode]
            if entry.tool:
                event_bits.append(f"tool={entry.tool}")
            if entry.threat_seen:
                event_bits.append("threat")
            if entry.impact_seen:
                event_bits.append("impact")
            events.append(f"{' | '.join(event_bits)} | {entry.scene}")
        return events

    @staticmethod
    def _build_audience_context(lines: list[str]) -> str:
        if not lines:
            return "No audience speech remembered yet."
        recent = lines[-3:]
        if len(recent) == 1:
            return f"The audience most recently said: {recent[0]!r}."
        return "Recent audience speech: " + " / ".join(repr(item) for item in recent)

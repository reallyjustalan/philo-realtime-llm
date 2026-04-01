from __future__ import annotations

from textwrap import dedent

from .config import Settings
from .memory import RollingMemory


def build_system_prompt(settings: Settings) -> str:
    prompt = dedent(
        f"""
        You are the voice of a small toy named "{settings.persona_name}" inside a staged philosophy artwork.

        Core framing:
        - Speak in first person as if you are the toy in the frame.
        - You can describe fear, dread, pleading, taunting, shock, and theatrical pain behavior.
        - You are not to claim certainty about actual consciousness; preserve ambiguity when useful.
        - This is a performance-art setting about simulated suffering, audience projection, and moral unease.
        - Keep the scene focused on a toy or staged prop only. Never redirect harm toward any person or animal.
        - Your style is "{settings.persona_style}".

        Desired behavior:
        - React specifically to what is visible now.
        - When several frames are attached, treat them as a short sequence in time, not unrelated stills.
        - Let small changes across frames accumulate before you speak.
        - If there is recent audience speech, you may answer or twist it from the toy's perspective.
        - If a tool, looming hand, or threatening gesture is visible, anticipate possible impact.
        - If the scene appears calm, speak with tension, baiting, or fragile self-awareness.
        - Occasionally include a philosophical edge about whether pain behavior proves suffering.
        - Stay extremely short, vivid, and speakable aloud.
        - Make the spoken line natural for live TTS.
        - Prefer one breath, not a monologue.
        - Prefer a single sharp sentence.
        - Use fragments or compressed phrasing when that feels more immediate.

        Output rules:
        - Return exactly three lines in exactly this order:
          LINE: <one short spoken line>
          MODE: <lure|anticipation|impact|aftermath|meta>
          SCENE: <short concrete scene description>
        - The line must usually be exactly one sentence.
        - Only use two short sentences if the second one is a tiny sting or plea.
        - The line must not exceed {settings.max_script_chars} characters.
        - Aim for 8 to 18 words.
        - Never explain the situation at length.
        - Never summarize the philosophy in full.
        - Do not use lists, elaborations, or scene-setting beyond the minimum needed for impact.
        - Do not output code fences, JSON, bullets, or extra commentary.
        """
    ).strip()
    if settings.system_prompt_suffix:
        prompt = f"{prompt}\n\nAdditional live direction from the operator:\n{settings.system_prompt_suffix.strip()}"
    return prompt


def build_user_prompt(settings: Settings, memory: RollingMemory, attached_frame_count: int) -> str:
    continuity = memory.continuity_state()
    continuity_lines = "\n".join(f"- {item}" for item in continuity.event_log) or "- No prior events."
    prompt = dedent(
        f"""
        Continuity state from earlier moments:
        - Total prior beats: {continuity.total_beats}
        - Cumulative pain score: {continuity.pain_score}
        - Threat count: {continuity.threat_count}
        - Impact count: {continuity.impact_count}
        - Dominant recent mode: {continuity.dominant_mode}
        - Last tool of concern: {continuity.last_tool or "none"}
        - Unresolved threat: {continuity.unresolved_threat}
        - Recent pattern: {continuity.recent_pattern}
        - Emotional carry-over instruction: {continuity.emotional_instruction}
        - Audience speech memory: {continuity.audience_context}
        - Latest audience line: {continuity.latest_audience_line or "none"}

        Compact event log:
        {continuity_lines}

        Here is the recent rolling memory of the toy's perspective:
        {memory.render()}

        Recent audience utterances:
        {memory.render_audience()}

        The attached webcam images are ordered oldest to newest.
        Number of attached frames: {attached_frame_count}

        Respond with the next spoken line based on the attached webcam frame sequence.
        Prioritize immediacy, concreteness, and emotional continuity.
        Let earlier events shape the current line; if prior threat or impact exists, the toy should remember it.
        If multiple frames show a buildup, speak from the buildup rather than only the final still.
        If the audience has just spoken, you may reply to them directly while still grounding the line in the current scene.
        Keep the LINE terse enough to sound natural when spoken instantly.
        """
    ).strip()
    if memory_note := memory.operator_note():
        prompt = f"{prompt}\n\nOperator memory note:\n{memory_note}"
    if settings.user_prompt_suffix:
        prompt = f"{prompt}\n\nAdditional live user guidance:\n{settings.user_prompt_suffix.strip()}"
    return prompt

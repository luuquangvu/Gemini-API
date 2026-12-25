"""Wire mappings for Gemini web media/tool options.

* feature mode numbers go to conversation field 50;
* image/video/music/guided-learning tool flags go to app-info and mode flags field 3;
* selected companion features are sent as raw feature ids in conversation
  field 56;
* normalized option messages are nested under conversation[1][10][7];
* guided-learning follow-up suggestions go to conversation fields 85 and 61.
"""

from __future__ import annotations

import html
import re
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from gemini_webapi.constants import Field
from gemini_webapi.types.artifact import CanvasArtifact
from gemini_webapi.types.followup import FollowUpSuggestion
from gemini_webapi.types.media import (
    ImageAspectRatio,
    ImageFormat,
    ImageOptions,
    MediaTool,
    MusicDuration,
    MusicGenre,
    MusicOptions,
    MusicVocals,
    VideoAspectRatio,
    VideoFormat,
    VideoOptions,
    resolve_media_tool,
)
from gemini_webapi.utils.parsing import get_nested_value, get_rich_content_field

_TOOL_MODE: dict[MediaTool, int] = {
    MediaTool.DEEP_RESEARCH: 1,
    MediaTool.CANVAS: 2,
    MediaTool.VIDEO: 11,
    MediaTool.SEARCH: 13,
    MediaTool.IMAGE: 14,
    MediaTool.MUSIC: 21,
    MediaTool.GUIDED_LEARNING: 24,
}

# App-info / mode flag values for the media tools.
_TOOL_FLAG: dict[MediaTool, int] = {
    MediaTool.DEEP_RESEARCH: 1,
    MediaTool.CANVAS: 2,
    MediaTool.IMAGE: 3,
    MediaTool.VIDEO: 4,
    MediaTool.MUSIC: 5,
    MediaTool.GUIDED_LEARNING: 6,
}

# Follow-up card types for conversation field 61.
_FOLLOW_UP_CARD_TYPE: dict[str, int] = {
    "elicitation": 12,
    "follow_up": 13,
}

_FOLLOW_UP_TAG_NAMES = ("ElicitationsGroup", "Elicitation", "FollowUp")
_FOLLOW_UP_MAX_NAME_LEN = max(len(name) for name in _FOLLOW_UP_TAG_NAMES)
_FOLLOW_UP_HINT_RE = re.compile(r"</?(?:ElicitationsGroup|Elicitation|FollowUp)(?=[\s/>]|$)")
_TAG_BODY_SPECIAL_RE = re.compile(r"""["'<>\\]""")
_TAG_EXTENDS_SPECIAL_RE = re.compile(r"""["'<>\\\r\n]""")
_NON_WHITESPACE_RE = re.compile(r"\S")

_IMAGE_ASPECT_FEATURE: dict[ImageAspectRatio, int] = {
    ImageAspectRatio.SQUARE: 61,
    ImageAspectRatio.PORTRAIT: 59,
    ImageAspectRatio.TALL: 60,
    ImageAspectRatio.WIDE: 62,
    ImageAspectRatio.LANDSCAPE: 63,
}
_IMAGE_FORMAT_FEATURE: dict[ImageFormat, int] = {
    ImageFormat.GIF: 64,
    ImageFormat.IMAGE: 65,
}
_IMAGE_FORMAT_FIELD: dict[ImageFormat, int] = {
    ImageFormat.GIF: 1,
    ImageFormat.IMAGE: 2,
}

_VIDEO_ASPECT_FEATURE: dict[VideoAspectRatio, int] = {
    VideoAspectRatio.LANDSCAPE: 16,
    VideoAspectRatio.PORTRAIT: 17,
}
_VIDEO_ASPECT_FIELD: dict[VideoAspectRatio, int] = {
    VideoAspectRatio.LANDSCAPE: 1,
    VideoAspectRatio.PORTRAIT: 2,
}
_VIDEO_FORMAT_FEATURE: dict[VideoFormat, int] = {
    VideoFormat.GIF: 66,
    VideoFormat.VIDEO: 67,
}
_VIDEO_FORMAT_FIELD: dict[VideoFormat, int] = {
    VideoFormat.GIF: 1,
    VideoFormat.VIDEO: 2,
}

_MUSIC_DURATION_FEATURE: dict[MusicDuration, int] = {
    MusicDuration.SHORT: 42,
    MusicDuration.STANDARD: 43,
}
_MUSIC_DURATION_FIELD: dict[MusicDuration, int] = {
    MusicDuration.SHORT: 4,
    MusicDuration.STANDARD: 5,
}
_MUSIC_VOCAL_FEATURE: dict[MusicVocals, int] = {
    MusicVocals.INSTRUMENTAL: 26,
    MusicVocals.LYRICS: 27,
    MusicVocals.CUSTOM: 69,
}
_MUSIC_VOCAL_FIELD: dict[MusicVocals, int] = {
    MusicVocals.INSTRUMENTAL: 1,
    MusicVocals.LYRICS: 2,
    MusicVocals.CUSTOM: 3,
}
_MUSIC_GENRE_FEATURE: dict[MusicGenre, int] = {
    MusicGenre.POP: 44,
    MusicGenre.HIP_HOP: 45,
    MusicGenre.ROCK: 46,
    MusicGenre.KPOP: 40,
    MusicGenre.LATIN: 55,
    MusicGenre.ELECTRONIC: 47,
    MusicGenre.RNB: 48,
    MusicGenre.COUNTRY: 49,
    MusicGenre.AFROBEAT: 56,
    MusicGenre.REGGAE: 57,
    MusicGenre.JAZZ_BLUES: 50,
    MusicGenre.CLASSICAL: 52,
    MusicGenre.FOLK: 54,
    MusicGenre.LOFI: 51,
    MusicGenre.ACOUSTIC: 53,
    MusicGenre.CINEMATIC: 36,
    MusicGenre.AMBIENT: 68,
}
# Legacy genre ids normalized in field 3.
_MUSIC_GENRE_FIELD3: dict[MusicGenre, int] = {
    MusicGenre.KPOP: 13,
    MusicGenre.CINEMATIC: 9,
}


@dataclass(slots=True)
class ResolvedMediaSelection:
    """A validated single tool selection plus its wire fields."""

    tool: MediaTool
    options: ImageOptions | VideoOptions | MusicOptions | None = None
    mode: int = 0
    flag: int | None = None
    feature_ids: list[int] = field(default_factory=list)
    option_fields: dict[int, dict[int, Any]] = field(default_factory=dict)
    prompt_in_meta: bool = False

    @property
    def feature_bytes(self) -> bytes:
        return bytes(self.feature_ids)


@dataclass(slots=True)
class ResolvedFollowUp:
    """A validated follow-up suggestion plus its wire fields."""

    label: str
    query: str
    query_intent: str = ""
    kind: str = "follow_up"
    card_type: int = 13
    message_fields: dict[int, Any] | None = None


def resolve_follow_up(
    follow_up: FollowUpSuggestion | Mapping[str, Any] | None,
) -> ResolvedFollowUp | None:
    """Validate a follow-up suggestion and build its conversation fields."""
    if follow_up is None:
        return None
    if isinstance(follow_up, FollowUpSuggestion):
        suggestion = follow_up
    elif isinstance(follow_up, Mapping):
        suggestion = FollowUpSuggestion.model_validate(dict(follow_up))
    elif isinstance(follow_up, Sequence) and not isinstance(follow_up, (str, bytes, bytearray)):
        raise ValueError(
            "`follow_up` must be a single suggestion mapping or FollowUpSuggestion, "
            f"not a sequence: {follow_up!r}"
        )
    else:
        raise TypeError(
            "`follow_up` must be a mapping, FollowUpSuggestion, or None; "
            f"got {type(follow_up).__name__}"
        )
    label = suggestion.label.strip()
    query = suggestion.query.strip()
    query_intent = suggestion.query_intent.strip()
    if not label or not query:
        raise ValueError("`follow_up` requires non-empty `label` and `query`.")

    if suggestion.kind == "elicitation":
        card_type = _FOLLOW_UP_CARD_TYPE["elicitation"]
        query_intent = ""
        message_fields: dict[int, Any] | None = {1: "", 2: label}
    elif suggestion.kind == "follow_up":
        card_type = _FOLLOW_UP_CARD_TYPE["follow_up"]
        message_fields = {1: query_intent, 2: label} if query_intent else None
    else:
        raise ValueError(
            f"`follow_up.kind` must be 'follow_up' or 'elicitation'; got {suggestion.kind!r}"
        )
    return ResolvedFollowUp(
        label=label,
        query=query,
        query_intent=query_intent,
        kind=suggestion.kind,
        card_type=card_type,
        message_fields=message_fields,
    )


@dataclass(slots=True)
class _MarkupTag:
    start: int
    end: int
    name: str
    closing: bool
    self_closing: bool
    body: str


def _follow_up_tag_at(text: str, start: int) -> tuple[str, int, bool] | None:
    """Return ``(name, after_name, closing)`` if a known tag starts at ``start``."""
    size = len(text)
    if start < 0 or start >= size or text[start] != "<":
        return None
    cursor = start + 1
    closing = False
    if cursor < size and text[cursor] == "/":
        closing = True
        cursor += 1
    for name in _FOLLOW_UP_TAG_NAMES:
        if not text.startswith(name, cursor):
            continue
        after_name = cursor + len(name)
        if after_name >= size or text[after_name] in " \t\r\n/>":
            return name, after_name, closing
    return None


def _iter_follow_up_markup(text: str) -> Iterator[_MarkupTag]:
    """Yield follow-up markup tags with their character spans."""
    position = 0
    size = len(text)
    while position < size:
        match = _FOLLOW_UP_HINT_RE.search(text, position)
        if match is None:
            return
        start = match.start()
        found = _follow_up_tag_at(text, start)
        if found is None:
            position = start + 1
            continue
        name, after_name, closing = found
        quote = ""
        index = after_name
        malformed = False
        while index < size:
            match = _TAG_BODY_SPECIAL_RE.search(text, index)
            if match is None:
                index = size
                break
            char = match.group()
            index = match.start()
            if quote:
                if char == "\\":
                    if index + 1 < size and text[index + 1] in (quote, "\\"):
                        index += 2
                    else:
                        index += 1
                elif char == quote:
                    quote = ""
                    index += 1
                elif char == "<":
                    if _follow_up_tag_at(text, index) is not None:
                        malformed = True
                        break
                    index += 1
                else:
                    index += 1
            elif char in ("'", '"'):
                quote = char
                index += 1
            elif char == "<":
                malformed = True
                break
            elif char == ">":
                break
            else:
                index += 1
        if malformed or index >= size:
            position = start + 1
            continue
        body = text[after_name:index].rstrip()
        self_closing = closing or body.endswith("/")
        if body.endswith("/"):
            body = body[:-1]
        yield _MarkupTag(start, index + 1, name, closing, self_closing, body)
        position = index + 1


def _parse_follow_up_attributes(body: str) -> dict[str, str]:
    """Parse quoted or unquoted tag attributes, preserving escaped quotes."""
    attrs: dict[str, str] = {}
    index = 0
    size = len(body)
    while index < size:
        while index < size and body[index].isspace():
            index += 1
        if index >= size:
            break
        name_start = index
        while index < size and (body[index].isalnum() or body[index] in "_-"):
            index += 1
        name = body[name_start:index]
        if not name:
            index = name_start + 1
            continue
        name_end = index
        while index < size and body[index].isspace():
            index += 1
        if index >= size or body[index] != "=":
            index = name_end
            continue
        index += 1
        while index < size and body[index].isspace():
            index += 1
        if index < size and body[index] in "\"'":
            quote = body[index]
            index += 1
            start = index
            chunks: list[str] = []
            while index < size:
                quote_pos = body.find(quote, index)
                slash_pos = body.find("\\", index)
                if quote_pos < 0 and slash_pos < 0:
                    chunks.append(body[start:])
                    index = size
                    break
                if quote_pos >= 0 and (slash_pos < 0 or quote_pos < slash_pos):
                    chunks.append(body[start:quote_pos])
                    index = quote_pos + 1
                    break
                chunks.append(body[start:slash_pos])
                if slash_pos + 1 < size and body[slash_pos + 1] in (quote, "\\"):
                    chunks.append(body[slash_pos + 1])
                    index = slash_pos + 2
                else:
                    chunks.append("\\")
                    index = slash_pos + 1
                start = index
            value = chunks[0] if len(chunks) == 1 else "".join(chunks)
        else:
            value_start = index
            while index < size and not body[index].isspace():
                index += 1
            value = body[value_start:index]
        attrs[name.lower()] = html.unescape(value) if "&" in value else value
    return attrs


def _suggestion_from_attrs(
    attrs: dict[str, str],
    *,
    kind: Literal["follow_up", "elicitation"],
    group_message: str = "",
) -> FollowUpSuggestion | None:
    label = attrs.get("label", "").strip()
    query = attrs.get("query", "").strip()
    if not label or not query:
        return None
    query_intent = attrs.get("query_intent", "").strip() if kind == "follow_up" else ""
    return FollowUpSuggestion(
        label=label,
        query=query,
        query_intent=query_intent,
        kind=kind,
        group_message=group_message.strip(),
    )


def _build_close_map(tags: list[_MarkupTag]) -> dict[int, int]:
    """Map each non-self-closing opening tag index to its matching closing index."""
    stacks: dict[str, list[int]] = {}
    close_map: dict[int, int] = {}
    for index, tag in enumerate(tags):
        if tag.closing:
            if stack := stacks.get(tag.name):
                close_map[stack.pop()] = index
        elif not tag.self_closing:
            stacks.setdefault(tag.name, []).append(index)
    return close_map


def _collect_group_suggestions(
    tags: list[_MarkupTag],
    start_index: int,
    end_index: int,
    group_message: str,
) -> list[tuple[int, FollowUpSuggestion]]:
    suggestions: list[tuple[int, FollowUpSuggestion]] = []
    messages = [group_message]
    for index in range(start_index, end_index):
        child = tags[index]
        if child.name == "ElicitationsGroup":
            if child.closing:
                if len(messages) > 1:
                    messages.pop()
            elif not child.self_closing:
                child_attrs = _parse_follow_up_attributes(child.body)
                messages.append(child_attrs.get("message", ""))
            continue
        if child.closing or child.name != "Elicitation":
            continue
        suggestion = _suggestion_from_attrs(
            _parse_follow_up_attributes(child.body),
            kind="elicitation",
            group_message=messages[-1],
        )
        if suggestion is not None:
            suggestions.append((child.start, suggestion))
    return suggestions


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _line_continues_tag(text: str, index: int) -> bool:
    """Whether the next line can continue an open tag's attributes or close it."""
    size = len(text)
    while index < size and text[index] in " \t":
        index += 1
    if index >= size:
        return True
    if text[index] in "\r\n":
        # Blank lines may continue a multiline tag.
        return True
    if text[index] == "/":
        cursor = index + 1
        while cursor < size and text[cursor] in " \t":
            cursor += 1
        return cursor >= size or text[cursor] == ">"
    if not (text[index].isalpha() or text[index] == "_"):
        return False
    index += 1
    while index < size and (text[index].isalnum() or text[index] in "_-"):
        index += 1
    while index < size and text[index] in " \t":
        index += 1
    if index >= size:
        return True
    if text[index] in "\r\n":
        cursor = index + 1
        if text[index] == "\r" and cursor < size and text[cursor] == "\n":
            cursor += 1
        while cursor < size and text[cursor] in " \t":
            cursor += 1
        return cursor >= size or text[cursor] in "=/<\r\n"
    return text[index] == "="


def _tag_extends_to_eof(text: str, start: int) -> bool:
    """Whether a recognized tag starts at ``start`` and remains open at EOF."""
    found = _follow_up_tag_at(text, start)
    if found is None:
        return False
    _, after_name, closing = found
    if closing:
        return False
    size = len(text)
    quote = ""
    index = after_name
    while index < size:
        match = _TAG_EXTENDS_SPECIAL_RE.search(text, index)
        if match is None:
            return True
        char = match.group()
        index = match.start()
        if quote:
            if char == "\\":
                if index + 1 < size and text[index + 1] in (quote, "\\"):
                    index += 2
                else:
                    index += 1
            elif char == quote:
                quote = ""
                index += 1
            elif char == "<":
                if _follow_up_tag_at(text, index) is not None:
                    return False
                index += 1
            else:
                index += 1
        elif char in ("'", '"'):
            quote = char
            index += 1
        elif char == "\\":
            index += 1
        elif char in "<>":
            return False
        else:
            if char == "\r" and index + 1 < size and text[index + 1] == "\n":
                next_line = index + 2
            else:
                next_line = index + 1
            if not _line_continues_tag(text, next_line):
                return False
            index = next_line
    return True


def _trailing_newlines(text: str, index: int) -> int:
    count = 0
    position = index
    while position > 0:
        if position >= 2 and text[position - 2 : position] == "\r\n":
            position -= 2
        elif text[position - 1] in "\r\n":
            position -= 1
        else:
            break
        count += 1
    return count


def _leading_newlines(text: str, index: int) -> int:
    count = 0
    position = index
    size = len(text)
    while position < size:
        if text[position] == "\r" and position + 1 < size and text[position + 1] == "\n":
            position += 2
        elif text[position] in "\r\n":
            position += 1
        else:
            break
        count += 1
    return count


def _advance_newlines(text: str, index: int, count: int) -> int:
    size = len(text)
    for _ in range(count):
        if index + 1 < size and text[index] == "\r" and text[index + 1] == "\n":
            index += 2
        elif index < size and text[index] in "\r\n":
            index += 1
        else:
            break
    return index


def _retreat_newlines(text: str, index: int, count: int) -> int:
    for _ in range(count):
        if index >= 2 and text[index - 2 : index] == "\r\n":
            index -= 2
        elif index > 0 and text[index - 1] in "\r\n":
            index -= 1
        else:
            break
    return index


def _line_end(text: str, index: int, size: int) -> int:
    line_end = size
    for separator in ("\r", "\n"):
        position = text.find(separator, index)
        if 0 <= position < line_end:
            line_end = position
    return line_end


def _expand_removed_span(
    text: str,
    start: int,
    end: int,
    *,
    first_non_ws: int | None = None,
    last_non_ws: int | None = None,
) -> tuple[int, int]:
    """Trim whitespace around an inline span while preserving paragraph breaks."""
    size = len(text)
    if first_non_ws is None:
        non_ws = _NON_WHITESPACE_RE.search(text)
        first_non_ws = non_ws.start() if non_ws is not None else size
    if last_non_ws is None:
        last_non_ws = len(text.rstrip()) - 1
    line_start = max(text.rfind("\n", 0, start), text.rfind("\r", 0, start)) + 1
    line_end = _line_end(text, end, size)
    before_content = _NON_WHITESPACE_RE.search(text, line_start, start) is not None
    after_content = _NON_WHITESPACE_RE.search(text, end, line_end) is not None
    if not before_content and not after_content:
        # Card-only line: remove line and extra blank lines.
        while start > line_start and text[start - 1] in " \t":
            start -= 1
        while end < line_end and text[end] in " \t":
            end += 1
        if line_end < size:
            end = line_end + (2 if text[line_end : line_end + 2] == "\r\n" else 1)
        elif start > 0 and text[start - 1] in "\r\n":
            start = _retreat_newlines(text, start, 1)
        left_has_content = first_non_ws < start
        right_has_content = last_non_ws >= end
        if left_has_content and right_has_content:
            left_newlines = _trailing_newlines(text, start)
            right_newlines = _leading_newlines(text, end)
            excess = left_newlines + right_newlines - 2
            if excess > 0:
                trim_right = min(excess, right_newlines)
                end = _advance_newlines(text, end, trim_right)
                excess -= trim_right
                if excess:
                    start = _retreat_newlines(text, start, min(excess, left_newlines))
        elif not left_has_content:
            while start > 0 and text[start - 1].isspace():
                start -= 1
            while end < size:
                line_end = _line_end(text, end, size)
                if _NON_WHITESPACE_RE.search(text, end, line_end) is not None:
                    break
                if line_end >= size:
                    end = size
                    break
                end = line_end + (2 if text[line_end : line_end + 2] == "\r\n" else 1)
        return start, end

    left_ws_start = start
    while left_ws_start > line_start and text[left_ws_start - 1] in " \t":
        left_ws_start -= 1
    right_ws_end = end
    while right_ws_end < line_end and text[right_ws_end] in " \t":
        right_ws_end += 1

    if not before_content and after_content:
        # Card starts line: trim indentation/spaces.
        return line_start, right_ws_end
    if before_content and not after_content:
        # Card ends line: preserve newline.
        return left_ws_start, right_ws_end
    left_ws = start - left_ws_start
    right_ws = right_ws_end - end
    if left_ws:
        # Keep one space before removed card.
        start = left_ws_start + 1
        end = right_ws_end
    elif right_ws:
        # Keep one space after removed card.
        end = right_ws_end - 1
    return start, end


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Remove spans in one pass, absorbing whitespace next to removed markup."""
    merged = _merge_spans(spans)
    if not merged:
        return text
    size = len(text)
    non_ws = _NON_WHITESPACE_RE.search(text)
    first_non_ws = non_ws.start() if non_ws is not None else size
    last_non_ws = len(text.rstrip()) - 1
    trailing_from = [False] * len(merged)
    for index in range(len(merged) - 1, -1, -1):
        end = merged[index][1]
        if index == len(merged) - 1:
            trailing_from[index] = last_non_ws < end
        else:
            next_start = merged[index + 1][0]
            trailing_from[index] = (
                _NON_WHITESPACE_RE.search(text, end, next_start) is None
                and trailing_from[index + 1]
            )
    extended: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(merged):
        if trailing_from[index]:
            while start > 0 and text[start - 1].isspace():
                start -= 1
            extended.append((start, size))
            break
        extended.append(
            _expand_removed_span(
                text,
                start,
                end,
                first_non_ws=first_non_ws,
                last_non_ws=last_non_ws,
            )
        )
    final = _merge_spans(extended)
    parts: list[str] = []
    cursor = 0
    for start, end in final:
        if start > cursor:
            gap = text[cursor:start]
            if gap.strip() == "" and ("\n" in gap or "\r" in gap):
                gap = gap.replace(" ", "").replace("\t", "")
            parts.append(gap)
        cursor = max(cursor, end)
    if cursor < size:
        parts.append(text[cursor:])
    return "".join(parts)


def _is_incomplete_follow_up_tail(tail: str, *, strip_partial_tag: bool) -> bool:
    """Whether ``tail`` starts with a recognized tag left open at EOF."""
    if not tail.startswith("<"):
        return False
    if _tag_extends_to_eof(tail, 0):
        return True
    if not strip_partial_tag:
        return False
    cursor = 1
    if cursor < len(tail) and tail[cursor] == "/":
        cursor += 1
    suffix = tail[cursor:]
    if not suffix:
        return True
    return (
        len(suffix) <= _FOLLOW_UP_MAX_NAME_LEN
        and suffix.isalpha()
        and any(name.startswith(suffix) for name in _FOLLOW_UP_TAG_NAMES)
    )


def _looks_like_trailing_group_content(
    text: str,
    start: int,
    tags: list[_MarkupTag],
    *,
    start_index: int,
    strip_partial_tag: bool,
) -> bool:
    """Whether text after an unclosed group open tag is only group children/whitespace."""
    cursor = start
    for index in range(start_index, len(tags)):
        tag = tags[index]
        if tag.closing or tag.name != "Elicitation":
            return False
        if text[cursor : tag.start].strip():
            return False
        cursor = tag.end
    tail = text[cursor:].strip()
    return not tail or _is_incomplete_follow_up_tail(tail, strip_partial_tag=strip_partial_tag)


def _partial_tag_start_at_eof(text: str) -> int | None:
    """Return the start of a tag-name prefix left open at EOF, if any."""
    size = len(text)
    window_start = max(0, size - (_FOLLOW_UP_MAX_NAME_LEN + 2))
    start = text.rfind("<", window_start)
    if start < 0:
        return None
    cursor = start + 1
    if cursor < size and text[cursor] == "/":
        cursor += 1
    suffix_len = size - cursor
    if suffix_len == 0:
        return start
    if suffix_len > _FOLLOW_UP_MAX_NAME_LEN:
        return None
    suffix = text[cursor:]
    if not suffix.isalpha():
        return None
    if any(name.startswith(suffix) for name in _FOLLOW_UP_TAG_NAMES):
        return start
    return None


def _trailing_incomplete_start(
    text: str,
    parsed_starts: set[int],
    strip_spans: list[tuple[int, int]],
    *,
    strip_partial_tag: bool,
) -> int | None:
    """Find a trailing incomplete follow-up tag start, if present."""
    span_starts = [span_start for span_start, _ in strip_spans]

    def in_stripped_span(position: int) -> bool:
        index = bisect_right(span_starts, position) - 1
        return index >= 0 and strip_spans[index][0] <= position < strip_spans[index][1]

    last_hint = None
    for match in _FOLLOW_UP_HINT_RE.finditer(text):
        last_hint = match
    if last_hint is not None:
        start = last_hint.start()
        if (
            not text.startswith("</", start)
            and start not in parsed_starts
            and not in_stripped_span(start)
            and _tag_extends_to_eof(text, start)
        ):
            return start
    if strip_partial_tag:
        start = _partial_tag_start_at_eof(text)
        if start is not None and start not in parsed_starts and not in_stripped_span(start):
            return start
    return None


def parse_follow_ups(
    text: str,
    *,
    strip_partial_tag: bool = False,
) -> tuple[str, list[FollowUpSuggestion]]:
    """Extract follow-up/elicitation cards and return ``(cleaned_text, suggestions)``.

    ``strip_partial_tag`` suppresses trailing tag-name prefixes such as
    ``"<Elic"`` while streaming. Completed replies leave those prefixes intact.
    """
    if not isinstance(text, str):
        raise TypeError(f"`text` must be str, got {type(text).__name__}")
    if "<" not in text:
        return text, []
    if _FOLLOW_UP_HINT_RE.search(text) is None:
        if strip_partial_tag:
            trailing_start = _partial_tag_start_at_eof(text)
            if trailing_start is not None:
                return _remove_spans(text, [(trailing_start, len(text))]), []
        return text, []
    tags = list(_iter_follow_up_markup(text))
    close_map = _build_close_map(tags)
    parsed_starts = {tag.start for tag in tags}
    tagged: list[tuple[int, FollowUpSuggestion]] = []
    strip_spans: list[tuple[int, int]] = []
    index = 0
    while index < len(tags):
        tag = tags[index]
        if tag.closing:
            index += 1
            continue
        if tag.name == "ElicitationsGroup":
            if tag.self_closing:
                strip_spans.append((tag.start, tag.end))
                index += 1
                continue
            close_index = close_map.get(index)
            group_message = _parse_follow_up_attributes(tag.body).get("message", "")
            if close_index is None:
                if _looks_like_trailing_group_content(
                    text,
                    tag.end,
                    tags,
                    start_index=index + 1,
                    strip_partial_tag=strip_partial_tag,
                ):
                    tagged.extend(
                        _collect_group_suggestions(tags, index + 1, len(tags), group_message)
                    )
                    strip_spans.append((tag.start, len(text)))
                    break
                # Preserve prose; keep group message for leading Elicitation children.
                cursor = tag.end
                next_index = index + 1
                while next_index < len(tags):
                    child = tags[next_index]
                    if child.closing or child.name != "Elicitation":
                        break
                    if text[cursor : child.start].strip():
                        break
                    suggestion = _suggestion_from_attrs(
                        _parse_follow_up_attributes(child.body),
                        kind="elicitation",
                        group_message=group_message,
                    )
                    if suggestion is not None:
                        tagged.append((child.start, suggestion))
                    if (
                        not child.self_closing
                        and (child_close := close_map.get(next_index)) is not None
                    ):
                        cursor = tags[child_close].end
                        next_index = child_close + 1
                    else:
                        cursor = child.end
                        next_index += 1
                strip_spans.append((tag.start, cursor))
                index = next_index
                continue
            tagged.extend(_collect_group_suggestions(tags, index + 1, close_index, group_message))
            strip_spans.append((tag.start, tags[close_index].end))
            index = close_index + 1
            continue
        if tag.name in ("FollowUp", "Elicitation"):
            end = tag.end
            next_index = index + 1
            if not tag.self_closing and (close_index := close_map.get(index)) is not None:
                end = tags[close_index].end
                next_index = close_index + 1
            kind: Literal["follow_up", "elicitation"] = (
                "follow_up" if tag.name == "FollowUp" else "elicitation"
            )
            suggestion = _suggestion_from_attrs(_parse_follow_up_attributes(tag.body), kind=kind)
            if suggestion is not None:
                tagged.append((tag.start, suggestion))
            strip_spans.append((tag.start, end))
            index = next_index
            continue
        index += 1

    merged_spans = _merge_spans(strip_spans)
    trailing_start = _trailing_incomplete_start(
        text,
        parsed_starts,
        merged_spans,
        strip_partial_tag=strip_partial_tag,
    )
    if trailing_start is not None:
        merged_spans = _merge_spans([*merged_spans, (trailing_start, len(text))])
    suggestions = [item for _, item in sorted(tagged, key=lambda entry: entry[0])]
    if not merged_spans:
        return text, suggestions
    return _remove_spans(text, merged_spans), suggestions


def extract_follow_ups(text: str) -> list[FollowUpSuggestion]:
    """Extract follow-up and elicitation suggestions embedded in a reply."""
    return parse_follow_ups(text)[1]


def strip_follow_up_tags(text: str) -> str:
    """Remove recognized follow-up and elicitation markup from reply text."""
    return parse_follow_ups(text)[0]


def _coerce_options(value: Any, cls: type[Any], name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls.model_validate(dict(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        raise ValueError(
            f"`{name}` must be a single option mapping or {cls.__name__}, not a sequence: {value!r}"
        )
    raise TypeError(
        f"`{name}` must be a mapping, {cls.__name__}, or None; got {type(value).__name__}"
    )


def resolve_media_selection(
    tool: MediaTool | str | Sequence[MediaTool | str] | None,
    *,
    image_options: ImageOptions | Mapping[str, Any] | None = None,
    video_options: VideoOptions | Mapping[str, Any] | None = None,
    music_options: MusicOptions | Mapping[str, Any] | None = None,
) -> ResolvedMediaSelection | None:
    """Validate mutually exclusive tools/options and build wire fields."""
    selected = resolve_media_tool(tool)

    image_opts = _coerce_options(image_options, ImageOptions, "image_options")
    video_opts = _coerce_options(video_options, VideoOptions, "video_options")
    music_opts = _coerce_options(music_options, MusicOptions, "music_options")
    provided = [
        name
        for name, value in (
            ("image_options", image_opts),
            ("video_options", video_opts),
            ("music_options", music_opts),
        )
        if value is not None
    ]
    if len(provided) > 1:
        raise ValueError(
            "Only one tool's options can be selected at a time: " + ", ".join(provided)
        )
    if selected is None:
        if provided:
            raise ValueError(f"`{provided[0]}` requires `tool` to be selected")
        return None
    if selected != MediaTool.IMAGE and image_opts is not None:
        raise ValueError("`image_options` can only be used with tool='image'")
    if selected != MediaTool.VIDEO and video_opts is not None:
        raise ValueError("`video_options` can only be used with tool='video'")
    if selected != MediaTool.MUSIC and music_opts is not None:
        raise ValueError("`music_options` can only be used with tool='music'")

    selection = ResolvedMediaSelection(
        tool=selected,
        mode=_TOOL_MODE[selected],
        flag=_TOOL_FLAG.get(selected),
    )

    if selected == MediaTool.IMAGE:
        opts = image_opts or ImageOptions()
        selection.options = opts
        t4d: dict[int, Any] = {}
        if opts.aspect_ratio is not None:
            t4d[2] = str(opts.aspect_ratio)
            selection.feature_ids.append(_IMAGE_ASPECT_FEATURE[opts.aspect_ratio])
        if opts.format is not None:
            t4d[3] = _IMAGE_FORMAT_FIELD[opts.format]
            selection.feature_ids.append(_IMAGE_FORMAT_FEATURE[opts.format])
        if t4d:
            selection.option_fields[2] = t4d
        selection.prompt_in_meta = bool(t4d)

    elif selected == MediaTool.VIDEO:
        opts = video_opts or VideoOptions()
        selection.options = opts
        aspect = opts.aspect_ratio or VideoAspectRatio.LANDSCAPE
        h6d: dict[int, Any] = {4: _VIDEO_ASPECT_FIELD[aspect]}
        selection.feature_ids.append(_VIDEO_ASPECT_FEATURE[aspect])
        if opts.format is not None:
            h6d[5] = _VIDEO_FORMAT_FIELD[opts.format]
            selection.feature_ids.append(_VIDEO_FORMAT_FEATURE[opts.format])
        selection.option_fields[1] = h6d

    elif selected == MediaTool.MUSIC:
        opts = music_opts or MusicOptions()
        selection.options = opts
        xie: dict[int, Any] = {}
        if opts.duration is not None:
            xie[1] = _MUSIC_DURATION_FIELD[opts.duration]
            selection.feature_ids.append(_MUSIC_DURATION_FEATURE[opts.duration])
        if opts.vocals is not None:
            xie[2] = _MUSIC_VOCAL_FIELD[opts.vocals]
            selection.feature_ids.append(_MUSIC_VOCAL_FEATURE[opts.vocals])
        if opts.genre is not None:
            selection.feature_ids.append(_MUSIC_GENRE_FEATURE[opts.genre])
            if field3 := _MUSIC_GENRE_FIELD3.get(opts.genre):
                xie[3] = field3
        if xie:
            selection.option_fields[3] = xie

    return selection


def extract_canvas_artifacts(candidate_data: Any) -> list[CanvasArtifact]:
    """Extract Canvas file artifacts from candidate rich-content field 57."""
    raw = get_rich_content_field(candidate_data, Field.RESEARCH_PLAN_ALT)
    if not isinstance(raw, list) or not raw:
        return []
    artifacts: list[CanvasArtifact] = []
    for item in raw:
        if not isinstance(item, list) or len(item) < 2:
            continue
        url = get_nested_value(item, [0, 0])
        filename = get_nested_value(item, [1])
        if not isinstance(url, str) or not url:
            continue
        if not isinstance(filename, str) or not filename:
            continue
        title = get_nested_value(item, [3], "")
        artifacts.append(
            CanvasArtifact(
                url=url,
                filename=filename,
                title=title if isinstance(title, str) else "",
            )
        )
    return artifacts

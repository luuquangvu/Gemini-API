"""Offline tests for media/tool option validation and payloads."""

import asyncio
import inspect
import unittest
from contextlib import contextmanager
from typing import Any, cast

from curl_cffi.requests import AsyncSession
from pydantic import ValidationError

from gemini_webapi import GeminiClient
from gemini_webapi.types import (
    AvailableModel,
    Candidate,
    CanvasArtifact,
    FollowUpSuggestion,
    GeneratedGif,
    ImageFormat,
    ImageOptions,
    MediaTool,
    ModelOutput,
    MusicDuration,
    MusicGenre,
    MusicOptions,
    MusicVocals,
    VideoFormat,
    VideoOptions,
)
from gemini_webapi.utils.media_tools import (
    extract_canvas_artifacts,
    extract_follow_ups,
    parse_follow_ups,
    resolve_follow_up,
    resolve_media_selection,
    strip_follow_up_tags,
)
from gemini_webapi.utils.parsing import get_delta_by_fp_len
from gemini_webapi.utils.process_session import (
    ProcessSessionClient,
    _rich_content_to_jspb,
)
from gemini_webapi.utils.protobuf import (
    encode_message,
    get_path,
    get_string,
    parse_message,
)


@contextmanager
def _raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def _model() -> AvailableModel:
    return AvailableModel(
        model_id="8c46e95b1a07cecc",
        model_name="gemini-auto",
        display_name="Auto",
        description="",
        capacity=2,
        model_number=6,
    )


def _session() -> ProcessSessionClient:
    return ProcessSessionClient(
        client=cast(AsyncSession, GeminiClient().client or object()),
        language="vi",
        build_label="boq_gemini-web-uiserver_20261214.04_p0",
        server_token="",
        api_key="",
        timezone="Asia/Saigon",
    )


def _conversation(
    prompt: str = "prompt",
    *,
    tool=None,
    image_options=None,
    video_options=None,
    music_options=None,
    follow_up=None,
):
    selection = resolve_media_selection(
        tool,
        image_options=image_options,
        video_options=video_options,
        music_options=music_options,
    )
    resolved_follow_up = resolve_follow_up(follow_up)
    payload = _session()._context_payload(
        _model(),
        None,
        False,
        None,
        prompt=prompt,
        media_selection=selection,
        follow_up=resolved_follow_up,
    )
    message = parse_message(payload)
    conversation = get_path(message, [1, 8, 5, 1])
    app_flags = get_path(message, [1, 1, 5])
    return message, conversation, app_flags


class TestMediaToolValidation(unittest.TestCase):
    def test_only_one_tool_can_be_selected(self):
        with _raises(ValueError):
            resolve_media_selection(["image", "video"])
        with _raises(ValueError):
            resolve_media_selection([])
        selection = resolve_media_selection(["image"])
        assert selection is not None
        assert selection.tool is MediaTool.IMAGE

    def test_option_groups_only_accept_one_value(self):
        with _raises(ValidationError):
            ImageOptions(aspect_ratio=cast(Any, ["16:9", "1:1"]))
        with _raises(ValidationError):
            VideoOptions(format=cast(Any, ["video", "gif"]))
        with _raises(ValidationError):
            MusicOptions(genre=cast(Any, ["pop", "rock"]))
        options = ImageOptions(aspect_ratio=cast(Any, ["16:9"]))
        assert options.aspect_ratio is not None
        assert str(options.aspect_ratio) == "16:9"

    def test_conflicting_tool_options_raise(self):
        with _raises(ValueError):
            resolve_media_selection("image", image_options={}, video_options={})
        with _raises(ValueError):
            resolve_media_selection("image", video_options={})
        with _raises(ValueError):
            resolve_media_selection(None, image_options={})
        with _raises(ValueError):
            resolve_media_selection("deep_research", image_options={})
        selection = resolve_media_selection("deep_research")
        assert selection is not None
        assert selection.tool is MediaTool.DEEP_RESEARCH
        assert selection.mode == 1
        assert selection.flag == 1

    def test_guided_learning_is_single_select_and_validated(self):
        selection = resolve_media_selection("guided_learning")
        assert selection is not None
        assert selection.tool is MediaTool.GUIDED_LEARNING
        assert selection.mode == 24
        assert selection.flag == 6
        with _raises(ValueError):
            resolve_media_selection(["guided_learning", "search"])
        with _raises(ValueError):
            resolve_media_selection("guided_learning", image_options={})

    def test_follow_up_validation(self):
        resolved = resolve_follow_up(
            {
                "label": " Quick quiz ",
                "query": " Make a quiz ",
                "query_intent": "CANVAS_QUIZ",
            }
        )
        assert resolved is not None
        assert resolved.label == "Quick quiz"
        assert resolved.query == "Make a quiz"
        assert resolved.query_intent == "CANVAS_QUIZ"
        assert resolved.card_type == 13
        assert resolved.message_fields == {1: "CANVAS_QUIZ", 2: "Quick quiz"}

        plain = resolve_follow_up(FollowUpSuggestion(label="More", query="Tell me more"))
        assert plain is not None
        assert plain.card_type == 13
        assert plain.message_fields is None

        elicitation = resolve_follow_up(
            FollowUpSuggestion(
                label="More",
                query="Tell me more",
                query_intent="IGNORED",
                kind="elicitation",
                group_message="Where next?",
            )
        )
        assert elicitation is not None
        assert elicitation.card_type == 12
        assert elicitation.query_intent == ""
        assert elicitation.message_fields == {1: "", 2: "More"}

        with _raises(ValueError):
            resolve_follow_up(cast(Any, ["guided_learning"]))
        with _raises(ValueError):
            resolve_follow_up({"label": "Missing query"})
        with _raises(ValueError):
            resolve_follow_up({"label": " ", "query": "q"})
        with _raises(ValueError):
            resolve_follow_up({"label": "x", "query": "y", "kind": "unknown"})
        with _raises(ValidationError):
            resolve_follow_up({"label": "x", "query": "y", "queryInten": "CANVAS_QUIZ"})
        mutated = FollowUpSuggestion(label="x", query="y")
        mutated.kind = cast(Any, "bogus")
        with _raises(ValueError):
            resolve_follow_up(mutated)
        with _raises(TypeError):
            resolve_follow_up(cast(Any, 123))

    def test_generate_content_validates_tool_arguments_before_network(self):
        client = GeminiClient()
        with _raises(ValueError):
            asyncio.run(client.generate_content("hi", tool=["image", "music"]))
        with _raises(ValueError):
            asyncio.run(
                client.generate_content(
                    "hi",
                    tool="image",
                    image_options={"aspect_ratio": ["16:9", "1:1"]},
                )
            )
        with _raises(ValueError):
            asyncio.run(
                client.generate_content(
                    "hi",
                    follow_up={"label": "x", "query": "y", "kind": "invalid"},
                )
            )

    def test_generate_content_stream_forwards_follow_up(self):
        client = GeminiClient()
        client.auto_close = False
        captured: dict[str, Any] = {}

        async def fake_generate(**kwargs):
            captured.update(kwargs)
            yield ModelOutput(
                metadata=["c_1", "r_1"],
                candidates=[Candidate(rcid="rc_1", text="ok")],
            )

        cast(Any, client)._generate = fake_generate

        async def collect():
            return [
                chunk
                async for chunk in client.generate_content_stream(
                    "hi",
                    follow_up=FollowUpSuggestion(label="More", query="Tell me more"),
                )
            ]

        chunks = asyncio.run(collect())
        assert len(chunks) == 1
        assert captured["follow_up"].label == "More"
        assert captured["follow_up"].card_type == 13
        assert captured["follow_up"].message_fields is None

    def test_public_stream_closes_inner_generator_on_early_exit(self):
        client = GeminiClient()
        client.auto_close = False
        closed = False

        async def fake_generate(**kwargs):
            nonlocal closed
            try:
                yield ModelOutput(
                    metadata=["c_1", "r_1"],
                    candidates=[Candidate(rcid="rc_1", text="first")],
                )
                yield ModelOutput(
                    metadata=["c_1", "r_1"],
                    candidates=[Candidate(rcid="rc_1", text="second")],
                )
            finally:
                closed = True

        cast(Any, client)._generate = fake_generate

        async def consume_first():
            stream = client.generate_content_stream("hi")
            first = await stream.__anext__()
            assert first.text == "first"
            await stream.aclose()

        asyncio.run(consume_first())
        assert closed is True

    def test_duplicate_compatibility_arguments_are_removed(self):
        for method in (
            GeminiClient.generate_content,
            GeminiClient.generate_content_stream,
        ):
            params = inspect.signature(method).parameters
            assert "skills" in params
            assert "skill" not in params
            assert "deep_research" not in params
        assert not hasattr(AvailableModel, "from_dict")
        assert not hasattr(AvailableModel, "model_header")

    def test_follow_up_is_appended_after_existing_positional_arguments(self):
        from gemini_webapi import ChatSession

        for method in (
            GeminiClient.generate_content,
            GeminiClient.generate_content_stream,
        ):
            names = list(inspect.signature(method).parameters)
            assert names.index("follow_up") > names.index("edit_parent_rcid")
        for method in (ChatSession.send_message, ChatSession.send_message_stream):
            names = list(inspect.signature(method).parameters)
            assert names.index("follow_up") > names.index("task_mode")


class TestMediaToolPayload(unittest.TestCase):
    def test_image_value_and_default_payloads(self):
        _, conv, app_flags = _conversation(
            "A red apple",
            tool="image",
            image_options={"aspect_ratio": "16:9", "format": "gif"},
        )
        assert conv[50] == 14
        assert app_flags[3] == b"\x03"
        f23 = parse_message(conv[23])
        assert parse_message(f23[8])[3] == b"\x03"
        meta = parse_message(conv[1])
        assert get_string(meta, [1]) == "A red apple"
        options = get_path(meta, [10, 7])
        assert parse_message(options[2]) == {2: b"16:9", 3: 1}
        assert options[11] == 3
        assert conv[55] == b""
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([63, 64])

        _, default_conv, _ = _conversation("A red apple", tool="image")
        default_meta = parse_message(default_conv[1])
        default_opts = get_path(default_meta, [10, 7])
        assert set(default_opts) == {11}
        assert default_opts[11] == 3
        assert default_conv[55] == b""
        assert default_conv[56] == b""

    def test_image_format_only_fields(self):
        _, conv, _ = _conversation(
            "A cup",
            tool="image",
            image_options={"format": ImageFormat.IMAGE},
        )
        meta = parse_message(conv[1])
        t4d = get_path(meta, [10, 7, 2])
        assert t4d == {3: 2}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([65])

    def test_video_default_and_explicit_options(self):
        _, default_conv, app_flags = _conversation("Clip", tool="video")
        assert default_conv[50] == 11
        assert app_flags[3] == b"\x04"
        meta = parse_message(default_conv[1])
        options = get_path(meta, [10, 7])
        h6d = parse_message(options[1])
        assert h6d == {4: 1}
        assert options[11] == 3
        assert default_conv[55] == b""
        f56 = parse_message(default_conv[56])
        assert f56[1] == bytes([16])

        _, conv, _ = _conversation(
            "Clip",
            tool="video",
            video_options={"aspect_ratio": "9:16", "format": VideoFormat.GIF},
        )
        meta = parse_message(conv[1])
        h6d = get_path(meta, [10, 7, 1])
        assert h6d == {4: 2, 5: 1}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([17, 66])

    def test_music_options_and_default(self):
        _, default_conv, app_flags = _conversation("Song", tool="music")
        assert default_conv[50] == 21
        assert app_flags[3] == b"\x05"
        meta = parse_message(default_conv[1])
        default_options = get_path(meta, [10, 7])
        assert set(default_options) == {11}
        assert default_options[11] == 3
        assert default_conv[55] == b""
        assert default_conv[56] == b""

        _, conv, _ = _conversation(
            "Song",
            tool="music",
            music_options={
                "duration": MusicDuration.SHORT,
                "vocals": MusicVocals.INSTRUMENTAL,
                "genre": MusicGenre.POP,
            },
        )
        meta = parse_message(conv[1])
        xie = get_path(meta, [10, 7, 3])
        assert xie == {1: 4, 2: 1}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([42, 26, 44])

        _, conv, _ = _conversation(
            "Song",
            tool="music",
            music_options={
                "duration": "standard",
                "vocals": "lyrics",
                "genre": "kpop",
            },
        )
        meta = parse_message(conv[1])
        xie = get_path(meta, [10, 7, 3])
        assert xie == {1: 5, 2: 2, 3: 13}
        f56 = parse_message(conv[56])
        assert f56[1] == bytes([43, 27, 40])

    def test_canvas_and_search_modes(self):
        _, conv, app_flags = _conversation("Page", tool="canvas")
        assert conv[50] == 2
        assert app_flags[3] == b"\x02"
        f23 = parse_message(conv[23])
        assert parse_message(f23[8])[3] == b"\x02"
        assert 56 not in conv

        _, conv, app_flags = _conversation("Query", tool="search")
        assert conv[50] == 13
        assert 3 not in app_flags
        assert 56 not in conv

    def test_guided_learning_payload_matches_live_capture(self):
        _, conv, app_flags = _conversation("Explain Pythagoras", tool="guided_learning")
        assert conv[50] == 24
        assert app_flags[3] == b"\x06"
        f23 = parse_message(conv[23])
        assert parse_message(f23[8])[3] == b"\x06"
        assert 56 not in conv
        meta = parse_message(conv[1])
        assert 10 not in meta

    def test_guided_learning_follow_up_payload(self):
        suggestion = FollowUpSuggestion(
            label="Quick quiz",
            query="Make a 3-question quiz",
            query_intent="CANVAS_QUIZ",
        )
        _, conv, app_flags = _conversation(
            suggestion.query,
            tool="guided_learning",
            follow_up=suggestion,
        )
        assert conv[50] == 24
        assert app_flags[3] == b"\x06"
        assert conv[61] == 13
        assert get_string(conv, [85, 1]) == "CANVAS_QUIZ"
        assert get_string(conv, [85, 2]) == "Quick quiz"
        meta = parse_message(conv[1])
        assert get_string(meta, [1]) == suggestion.query

        _, plain_conv, _ = _conversation(
            "Tell me more", follow_up={"label": "More", "query": "Tell me more"}
        )
        assert plain_conv[50] == 0
        assert plain_conv[61] == 13
        assert 85 not in plain_conv
        assert get_string(parse_message(plain_conv[1]), [1]) == "Tell me more"

        _, elicitation_conv, _ = _conversation(
            "Show more",
            follow_up={
                "label": "Show more",
                "query": "Show more",
                "kind": "elicitation",
                "group_message": "Next?",
            },
        )
        assert elicitation_conv[50] == 0
        assert elicitation_conv[61] == 12
        assert parse_message(elicitation_conv[85])[1] == b""
        assert get_string(elicitation_conv, [85, 2]) == "Show more"
        assert get_string(parse_message(elicitation_conv[1]), [1]) == "Show more"

    def test_extract_follow_up_tags(self):
        text = (
            "Answer text.\n\n"
            '<FollowUp label="Quiz &#39;one&#39;" '
            'query="Solve a > b with \\"quotes\\"" query_intent="CANVAS_QUIZ"/>'
            "\n<FollowUp label='Second' query='Follow up'/>"
        )
        suggestions = extract_follow_ups(text)
        assert suggestions == [
            FollowUpSuggestion(
                label="Quiz 'one'",
                query='Solve a > b with "quotes"',
                query_intent="CANVAS_QUIZ",
            ),
            FollowUpSuggestion(label="Second", query="Follow up"),
        ]
        cleaned = strip_follow_up_tags(text)
        assert "<FollowUp" not in cleaned
        assert cleaned == "Answer text."
        assert extract_follow_ups("") == []
        assert strip_follow_up_tags("plain") == "plain"

    def test_extract_follow_up_tags_ignores_unterminated_or_similar_names(self):
        assert extract_follow_ups('<FollowUpHelper label="x" query="y"/>') == []
        assert extract_follow_ups('<FollowUp label="x" query="y"') == []
        malformed = 'Text <FollowUp label="no query"/>'
        assert extract_follow_ups(malformed) == []
        assert strip_follow_up_tags(malformed) == "Text"
        assert strip_follow_up_tags('<FollowUp label="x" query="y"') == ""

    def test_unclosed_quote_recovers_later_valid_tag(self):
        text = 'Text <FollowUp label="broken>rest <FollowUp label="z" query="w"/>'
        cleaned, suggestions = parse_follow_ups(text)
        assert suggestions == [FollowUpSuggestion(label="z", query="w")]
        assert cleaned == 'Text <FollowUp label="broken>rest'
        with_tail = f"{text} tail text"
        cleaned, suggestions = parse_follow_ups(with_tail)
        assert suggestions == [FollowUpSuggestion(label="z", query="w")]
        assert "tail text" in cleaned
        assert "FollowUp" in cleaned  # malformed non-trailing tag is preserved

    def test_malformed_follow_up_before_prose_preserves_prose(self):
        text = 'Text <FollowUp label="x"\nMore text'
        assert parse_follow_ups(text) == (text, [])

    def test_unclosed_elicitations_group_preserves_later_prose_and_cards(self):
        text = (
            'Text <ElicitationsGroup message="x">\n'
            "Middle paragraph\n"
            '<FollowUp label="A" query="Q"/>'
        )
        cleaned, suggestions = parse_follow_ups(text)
        assert suggestions == [FollowUpSuggestion(label="A", query="Q")]
        assert cleaned == "Text\nMiddle paragraph"

    def test_paragraph_breaks_are_preserved_when_removing_cards(self):
        for text in (
            'A <FollowUp label="A" query="Q"/>\n\nB',
            'A\n<FollowUp label="A" query="Q"/>\n\nB',
        ):
            cleaned, suggestions = parse_follow_ups(text)
            assert cleaned == "A\n\nB"
            assert suggestions == [FollowUpSuggestion(label="A", query="Q")]

    def test_inline_and_blank_line_cleanup_around_cards(self):
        card = '<FollowUp label="A" query="Q"/>'
        cases = {
            f"A\n\n{card}\n\nB": "A\n\nB",
            f"{card} B": "B",
            f"A\n{card} B": "A\nB",
            f"A  {card}B": "A B",
            f"A{card}  B": "A B",
            f"A  {card}  B": "A B",
            f"A {card} {card} B": "A B",
            f"\n\n{card}\n\nB": "B",
            f"A\n{card}\n \n{card}\nB": "A\n\nB",
            f"A\n\n{card}\n\nB".replace("\n", "\r\n"): "A\r\n\r\nB",
        }
        for text, expected in cases.items():
            cleaned, suggestions = parse_follow_ups(text)
            assert cleaned == expected, (text, cleaned)
            assert len(suggestions) == text.count('<FollowUp label="A"')

    def test_quoted_values_ending_with_backslashes(self):
        escaped = r'Answer <FollowUp label="A" query="x \\"/>'
        cleaned, suggestions = parse_follow_ups(escaped)
        assert cleaned == "Answer"
        assert suggestions == [FollowUpSuggestion(label="A", query="x \\")]
        one_backslash = r'Answer <FollowUp label="A" query="x \"/>'
        cleaned, suggestions = parse_follow_ups(one_backslash)
        assert cleaned == "Answer"
        assert suggestions == []

    def test_valueless_attribute_does_not_consume_next_attribute(self):
        text = '<FollowUp disabled label="A" query="Q" flag/>'
        assert extract_follow_ups(text) == [FollowUpSuggestion(label="A", query="Q")]

    def test_extract_elicitations_group(self):
        text = (
            "Answer text.\n\n"
            '<ElicitationsGroup message="Want to go deeper?">\n'
            '  <Elicitation label="Compare A and B" query="Compare A and B in detail."/>\n'
            "  <Elicitation label='Explain grid' query='Explain grid systems.'/>\n"
            "</ElicitationsGroup>"
        )
        cleaned, suggestions = parse_follow_ups(text)
        assert cleaned == "Answer text."
        assert suggestions == [
            FollowUpSuggestion(
                label="Compare A and B",
                query="Compare A and B in detail.",
                kind="elicitation",
                group_message="Want to go deeper?",
            ),
            FollowUpSuggestion(
                label="Explain grid",
                query="Explain grid systems.",
                kind="elicitation",
                group_message="Want to go deeper?",
            ),
        ]
        assert strip_follow_up_tags(text) == "Answer text."

    def test_extract_mixed_follow_up_and_elicitation_order(self):
        text = (
            "Intro\n"
            '<Elicitation label="First" query="Q1"/>'
            '<FollowUp label="Second" query="Q2"/>'
            '<ElicitationsGroup message="Group">'
            '<Elicitation label="Third" query="Q3"/>'
            "</ElicitationsGroup>"
            "Outro"
        )
        cleaned, suggestions = parse_follow_ups(text)
        assert [item.label for item in suggestions] == ["First", "Second", "Third"]
        assert suggestions[0].kind == "elicitation"
        assert suggestions[1].kind == "follow_up"
        assert suggestions[2].group_message == "Group"
        assert "Elicitation" not in cleaned
        assert "FollowUp" not in cleaned
        assert "Intro" in cleaned
        assert "Outro" in cleaned

    def test_malformed_elicitations_group_is_stripped(self):
        malformed = 'Text <ElicitationsGroup message="x"><Elicitation label="no query"/></ElicitationsGroup>'
        assert extract_follow_ups(malformed) == []
        assert strip_follow_up_tags(malformed) == "Text"
        unclosed = 'Text <ElicitationsGroup message="x"><Elicitation label="A" query="Q"/>'
        assert extract_follow_ups(unclosed) == [
            FollowUpSuggestion(
                label="A",
                query="Q",
                kind="elicitation",
                group_message="x",
            )
        ]
        assert strip_follow_up_tags(unclosed) == "Text"

    def test_nested_elicitations_groups_keep_nearest_message(self):
        text = (
            '<ElicitationsGroup message="Outer">'
            '<Elicitation label="A" query="QA"/>'
            '<ElicitationsGroup message="Inner">'
            '<Elicitation label="B" query="QB"/>'
            "</ElicitationsGroup>"
            '<Elicitation label="C" query="QC"/>'
            "</ElicitationsGroup>"
        )
        cleaned, suggestions = parse_follow_ups(text)
        assert cleaned == ""
        assert [(item.label, item.group_message) for item in suggestions] == [
            ("A", "Outer"),
            ("B", "Inner"),
            ("C", "Outer"),
        ]

    def test_inline_markup_removal_preserves_surrounding_whitespace(self):
        text = 'Intro\n<FollowUp label="A" query="Q"/>\nOutro  '
        assert strip_follow_up_tags(text) == "Intro\nOutro  "
        trailing = 'Answer\n\n<FollowUp label="A" query="Q"/>'
        assert strip_follow_up_tags(trailing) == "Answer"
        untouched = "Text with spaces  "
        assert parse_follow_ups(untouched) == (untouched, [])

    def test_incomplete_trailing_markup_is_suppressed(self):
        assert parse_follow_ups('Answer <FollowUp label="Partial') == ("Answer", [])
        assert parse_follow_ups('Answer <ElicitationsGroup message="x">') == ("Answer", [])
        assert parse_follow_ups("Text <FollowUpHelper") == ("Text <FollowUpHelper", [])
        assert parse_follow_ups("Intro <F") == ("Intro <F", [])
        assert parse_follow_ups('Answer <FollowUp label="Quiz" query="Solve x < 5') == (
            "Answer",
            [],
        )
        # Completed replies preserve ordinary prose/code endings that merely
        # resemble a tag prefix.
        for suffix in ("<", "<F", "</", "</F", "<Fo", "<Elic", "<Follow"):
            text = f"Show the prefix {suffix}"
            assert parse_follow_ups(text) == (text, [])
            assert parse_follow_ups(text, strip_partial_tag=True) == (
                "Show the prefix",
                [],
            )
        assert parse_follow_ups("Intro <F") == ("Intro <F", [])
        assert parse_follow_ups(r'Answer <FollowUp label="A" query=C:\temp') == (
            "Answer",
            [],
        )

    def test_streaming_suppresses_partial_prefix_and_multiline_tags(self):
        frames = [
            "Answer",
            "Answer <",
            "Answer <F",
            'Answer <FollowUp label="A"',
            'Answer <FollowUp label="A"\n query',
            'Answer <FollowUp label="A"\n query="Q"/> Next',
        ]
        deltas: list[str] = []
        last = ""
        for index, raw in enumerate(frames):
            cleaned, suggestions = parse_follow_ups(raw, strip_partial_tag=True)
            delta, last = get_delta_by_fp_len(
                cleaned,
                last,
                is_final=index == len(frames) - 1,
            )
            deltas.append(delta)
            if index < len(frames) - 1:
                assert suggestions == []
        assert "".join(deltas) == "Answer Next"
        assert last == "Answer Next"

        multiline_frames = [
            'Answer <FollowUp label="A"\n/',
            'Answer <FollowUp label="A"\n/> Next',
        ]
        cleaned, suggestions = parse_follow_ups(multiline_frames[0], strip_partial_tag=True)
        assert cleaned == "Answer"
        assert suggestions == []
        cleaned, suggestions = parse_follow_ups(multiline_frames[1], strip_partial_tag=True)
        assert cleaned == "Answer Next"
        assert suggestions == []

        code_frames = ["if (a <", "if (a < b)"]
        cleaned, _ = parse_follow_ups(code_frames[0], strip_partial_tag=True)
        assert cleaned == "if (a"
        delta, last_code = get_delta_by_fp_len(
            cleaned,
            "",
            is_final=False,
        )
        assert delta == "if (a"
        cleaned, _ = parse_follow_ups(code_frames[1], strip_partial_tag=True)
        assert cleaned == "if (a < b)"
        delta, last_code = get_delta_by_fp_len(
            cleaned,
            last_code,
            is_final=True,
        )
        assert delta == " < b)"
        assert last_code == "if (a < b)"

    def test_unclosed_group_preserves_prose_and_keeps_group_message(self):
        card = '<Elicitation label="A" query="Q"/>'
        cleaned, suggestions = parse_follow_ups(
            f'Answer <ElicitationsGroup message="M">{card} tail'
        )
        assert cleaned == "Answer tail"
        assert suggestions == [
            FollowUpSuggestion(
                label="A",
                query="Q",
                kind="elicitation",
                group_message="M",
            )
        ]

        cleaned, suggestions = parse_follow_ups(
            f'Answer <ElicitationsGroup message="M">{card} <b>bold</b>'
        )
        assert cleaned == "Answer <b>bold</b>"
        assert suggestions == [
            FollowUpSuggestion(
                label="A",
                query="Q",
                kind="elicitation",
                group_message="M",
            )
        ]

        cleaned, suggestions = parse_follow_ups(
            'A <ElicitationsGroup message="M"><Elicitation label="X" query="Y"></Elicitation> B'
        )
        assert cleaned == "A B"
        assert suggestions == [
            FollowUpSuggestion(
                label="X",
                query="Y",
                kind="elicitation",
                group_message="M",
            )
        ]

    def test_multiline_follow_up_tag_is_parsed(self):
        text = 'Intro <FollowUp label="A"\n query="Q"/> Outro'
        cleaned, suggestions = parse_follow_ups(text)
        assert cleaned == "Intro Outro"
        assert suggestions == [FollowUpSuggestion(label="A", query="Q")]

    def test_self_closing_elicitations_group_does_not_swallow_text(self):
        assert parse_follow_ups('Intro <ElicitationsGroup message="x"/> Outro') == (
            "Intro Outro",
            [],
        )
        cleaned, suggestions = parse_follow_ups(
            'Intro <ElicitationsGroup message="x"/> Outro <Elicitation label="A" query="Q"/>'
        )
        assert cleaned == "Intro Outro"
        assert suggestions == [FollowUpSuggestion(label="A", query="Q", kind="elicitation")]

    def test_non_string_text_raises_type_error(self):
        for function in (parse_follow_ups, extract_follow_ups, strip_follow_up_tags):
            with _raises(TypeError):
                function(cast(Any, None))

    def test_partial_follow_up_markup_does_not_leak_into_stream_deltas(self):
        frames = [
            "Answer",
            'Answer <FollowUp label="Quick quiz"',
            'Answer <FollowUp label="Quick quiz" query="Solve x < 5',
            'Answer <FollowUp label="Quick quiz" query="Solve x < 5"/>',
        ]
        deltas: list[str] = []
        last = ""
        for index, raw in enumerate(frames):
            cleaned, suggestions = parse_follow_ups(raw, strip_partial_tag=True)
            delta, last = get_delta_by_fp_len(
                cleaned,
                last,
                is_final=index == len(frames) - 1,
            )
            deltas.append(delta)
            if index < len(frames) - 1:
                assert suggestions == []
        assert "".join(deltas) == "Answer"
        assert last == "Answer"


class TestMediaOutputs(unittest.TestCase):
    def test_gif_url_from_reply_text_becomes_generated_gif(self):
        candidate = [
            "rc_1",
            ["Your GIF is ready!\n\nhttp://googleusercontent.com/generated_animated_image/123"],
        ]
        parsed = GeminiClient()._parse_candidate(candidate, "c_1", "r_1", "rc_1")
        images = parsed[3]
        assert len(images) == 1
        assert isinstance(images[0], GeneratedGif)
        assert images[0].url == "http://googleusercontent.com/generated_animated_image/123"

    def test_canvas_artifact_from_rich_field_57(self):
        candidate = [
            "rc_1",
            ["Canvas text"],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            [
                {
                    "57": [
                        [
                            ["http://googleusercontent.com/immersive_entry_chip/0"],
                            "c_123_index.html",
                            None,
                            "Hello Button Page",
                            None,
                            [1797316606, 392962041],
                            None,
                            2,
                        ]
                    ]
                }
            ],
        ]
        artifacts = extract_canvas_artifacts(candidate)
        assert artifacts == [
            CanvasArtifact(
                url="http://googleusercontent.com/immersive_entry_chip/0",
                filename="c_123_index.html",
                title="Hello Button Page",
            )
        ]
        parsed = GeminiClient()._parse_candidate(candidate, "c_123", "r_1", "rc_1")
        assert parsed[7] == artifacts

    def test_canvas_artifact_from_process_session_proto_field(self):
        artifact_proto = encode_message(
            {
                1: encode_message({1: "http://googleusercontent.com/immersive_entry_chip/0"}),
                2: "c_123_index.html",
                4: "Hello Button Page",
                6: encode_message({1: 1797316606, 2: 392962041}),
                8: 2,
            }
        )
        rich = _rich_content_to_jspb({57: artifact_proto})
        candidate: list[Any] = [None] * 12 + [rich]
        candidate[0] = "rc_1"
        candidate[1] = ["Canvas text"]
        artifacts = extract_canvas_artifacts(candidate)
        assert artifacts == [
            CanvasArtifact(
                url="http://googleusercontent.com/immersive_entry_chip/0",
                filename="c_123_index.html",
                title="Hello Button Page",
            )
        ]
        parsed = GeminiClient()._parse_candidate(candidate, "c_123", "r_1", "rc_1")
        assert parsed[7] == artifacts

    def test_follow_up_suggestion_parsed_from_candidate_text(self):
        tag = '<FollowUp label="Quick quiz" query="Make a quiz" query_intent="CANVAS_QUIZ"/>'
        candidate = ["rc_1", [f"Guided explanation.\n\n{tag}"]]
        parsed = GeminiClient()._parse_candidate(candidate, "c_1", "r_1", "rc_1")
        assert parsed[0] == "Guided explanation."
        assert parsed[8] == [
            FollowUpSuggestion(
                label="Quick quiz",
                query="Make a quiz",
                query_intent="CANVAS_QUIZ",
            )
        ]
        # Tuple layout also keeps task_progress as the final element.
        assert parsed[-1] is None
        output = GeminiClient()._parse_candidate(["rc_1", ["No suggestions"]], "c_1", "r_1", "rc_1")
        assert output[8] == []

    def test_card_only_candidate_returns_empty_text_and_follow_ups(self):
        parsed = GeminiClient()._parse_candidate(
            ["rc_1", ['<FollowUp label="Quiz" query="Make a quiz"/>']],
            "c_1",
            "r_1",
            "rc_1",
        )
        assert parsed[0] == ""
        suggestion = FollowUpSuggestion(label="Quiz", query="Make a quiz")
        assert parsed[8] == [suggestion]
        fallback_text, fallback_suggestions = GeminiClient._merge_event_text(
            parsed[0],
            parsed[8],
            '<FollowUp label="Quiz" query="Make a quiz"/>',
        )
        assert fallback_text == ""
        assert fallback_suggestions == [suggestion]

    def test_event_text_fallback_is_cleaned(self):
        fallback_text, suggestions = GeminiClient._merge_event_text(
            "",
            [],
            'Answer\n\n<FollowUp label="A" query="Q"/>',
        )
        assert fallback_text == "Answer"
        assert suggestions == [FollowUpSuggestion(label="A", query="Q")]
        text, follow_ups = GeminiClient._merge_event_text("Parsed", [], "raw fallback")
        assert text == "Parsed"
        assert follow_ups == []

    def test_candidate_tag_prefix_is_only_stripped_for_streaming_events(self):
        candidate = ["rc_1", ["Use <Fo"]]
        parsed = GeminiClient()._parse_candidate(candidate, "c_1", "r_1", "rc_1")
        assert parsed[0] == "Use <Fo"
        assert parsed[8] == []
        streamed = GeminiClient()._parse_candidate(
            candidate,
            "c_1",
            "r_1",
            "rc_1",
            strip_partial_tag=True,
        )
        assert streamed[0] == "Use"
        assert streamed[8] == []

    def test_parse_candidate_exposes_model_output_follow_ups(self):
        from gemini_webapi.types import Candidate, ModelOutput

        suggestion = FollowUpSuggestion(label="Quiz", query="Make a quiz")
        output = ModelOutput(
            metadata=["c_1", "r_1"],
            candidates=[Candidate(rcid="rc_1", text="Answer", follow_ups=[suggestion])],
        )
        assert output.follow_ups == [suggestion]


if __name__ == "__main__":
    unittest.main()

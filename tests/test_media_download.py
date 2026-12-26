"""Offline tests for generated video/media download polling."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import AsyncSession
from curl_cffi.requests.exceptions import HTTPError

from gemini_webapi.types.video import GeneratedVideo


class TestGeneratedVideoDownload(unittest.IsolatedAsyncioTestCase):
    async def test_polls_206_until_ready(self):
        pending = MagicMock()
        pending.status_code = 206
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "video/mp4"}
        ready.content = b"video-bytes"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=[pending, ready])

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("gemini_webapi.types.video.asyncio.sleep", AsyncMock()) as sleep,
        ):
            result = await GeneratedVideo(url="https://example.test/video").save(
                path=directory,
                filename="clip.mp4",
                client=session,
            )

            saved = Path(str(result["video"]))
            assert saved.read_bytes() == b"video-bytes"
            assert saved == (Path(directory) / "clip.mp4").resolve()
            assert session.get.await_count == 2
            sleep.assert_awaited_once_with(8.0)

    async def test_follows_text_plain_pointer_to_download_url(self):
        pointer = MagicMock()
        pointer.status_code = 200
        pointer.headers = {"content-type": "text/plain; charset=utf-8"}
        pointer.text = " https://cdn.example.test/video.mp4 "
        ready = MagicMock()
        ready.status_code = 200
        ready.headers = {"content-type": "video/mp4"}
        ready.content = b"final-video"
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=[pointer, ready])

        with tempfile.TemporaryDirectory() as directory:
            result = await GeneratedVideo(url="https://example.test/video?foo=bar").save(
                path=directory,
                filename="clip.mp4",
                client=session,
            )

            assert Path(str(result["video"])).read_bytes() == b"final-video"
            assert [call.args[0] for call in session.get.await_args_list] == [
                "https://example.test/video?foo=bar&alr=yes",
                "https://cdn.example.test/video.mp4",
            ]

    async def test_polling_stops_after_max_attempts(self):
        pending = MagicMock()
        pending.status_code = 206
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=pending)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("gemini_webapi.types.video._MEDIA_POLL_MAX_ATTEMPTS", 2),
            patch("gemini_webapi.types.video.asyncio.sleep", AsyncMock()) as sleep,
        ):
            raised: HTTPError | None = None
            try:
                await GeneratedVideo(url="https://example.test/video").save(
                    path=directory,
                    filename="clip.mp4",
                    client=session,
                )
            except HTTPError as exc:
                raised = exc

            assert raised is not None
            assert session.get.await_count == 2
            sleep.assert_awaited_once_with(8.0)

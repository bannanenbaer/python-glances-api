"""Test the limit on the size of the answers of the Glances API."""

import gzip
import json
from collections.abc import Iterator
from unittest import mock

import httpx
import pytest
from pytest_httpx import HTTPXMock, IteratorStream

from glances_api import MAX_RESPONSE_SIZE, Glances
from glances_api.exceptions import (
    GlancesApiConnectionError,
    GlancesApiNoDataAvailable,
)

CHUNK_SIZE = 64 * 1024
MEM = {"mem": {"percent": 42.0}}


def chunks(body: bytes, sent: list[int]) -> Iterator[bytes]:
    """Yield the body in chunks, recording the size of each chunk read."""
    for start in range(0, len(body), CHUNK_SIZE):
        chunk = body[start : start + CHUNK_SIZE]
        sent.append(len(chunk))
        yield chunk


def padded(size: int) -> bytes:
    """Return a JSON answer of exactly size bytes."""
    body = json.dumps(MEM).encode()
    return body + b" " * (size - len(body))


@pytest.mark.asyncio
async def test_body_at_limit_is_parsed_once(httpx_mock: HTTPXMock) -> None:
    """Test that an answer of MAX_RESPONSE_SIZE bytes is read and parsed once."""
    httpx_mock.add_response(
        headers={"Content-Length": str(MAX_RESPONSE_SIZE)},
        stream=IteratorStream(chunks(padded(MAX_RESPONSE_SIZE), [])),
    )

    client = Glances(version=4)
    with mock.patch.object(json, "loads", wraps=json.loads) as loads:
        await client.get_data("all")

    assert client.data == MEM
    assert loads.call_count == 1
    request = httpx_mock.get_request()
    assert request is not None
    assert request.headers["Accept-Encoding"] == "identity"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [1, 10 * CHUNK_SIZE])
async def test_body_over_limit_is_refused(httpx_mock: HTTPXMock, extra: int) -> None:
    """Test that an answer over MAX_RESPONSE_SIZE bytes is not read to its end."""
    sent: list[int] = []
    httpx_mock.add_response(
        stream=IteratorStream(chunks(padded(MAX_RESPONSE_SIZE + extra), sent))
    )

    client = Glances(version=4)
    with pytest.raises(GlancesApiConnectionError):
        await client.get_data("all")

    assert sum(sent) <= MAX_RESPONSE_SIZE + CHUNK_SIZE
    assert client.data == {}


@pytest.mark.asyncio
async def test_declared_size_over_limit_is_refused_unread(
    httpx_mock: HTTPXMock,
) -> None:
    """Test that an answer declaring more than MAX_RESPONSE_SIZE is not read."""
    sent: list[int] = []
    httpx_mock.add_response(
        headers={"Content-Length": str(MAX_RESPONSE_SIZE + 1)},
        stream=IteratorStream(chunks(padded(MAX_RESPONSE_SIZE + 1), sent)),
    )

    client = Glances(version=4)
    with pytest.raises(GlancesApiConnectionError):
        await client.get_data("all")

    assert sent == []
    assert client.data == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["gzip", "gzip, gzip", "deflate"])
async def test_compressed_body_is_refused_unread(
    httpx_mock: HTTPXMock, encoding: str
) -> None:
    """Test that a compressed answer is not inflated, as its size has no limit."""
    sent: list[int] = []
    httpx_mock.add_response(
        headers={"Content-Encoding": encoding},
        stream=IteratorStream(
            chunks(gzip.compress(gzip.compress(json.dumps(MEM).encode())), sent)
        ),
    )

    client = Glances(version=4)
    with pytest.raises(GlancesApiConnectionError):
        await client.get_data("all")

    assert sent == []
    assert client.data == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("username", "password"), [(None, None), ("glances", "secret")]
)
async def test_redirect_is_not_followed_or_read(
    httpx_mock: HTTPXMock, username: str | None, password: str | None
) -> None:
    """Test that a redirect is neither read nor followed, even by a client that follows them."""
    sent: list[int] = []
    httpx_mock.add_response(
        status_code=302,
        headers={"Location": "http://localhost:61208/api/4/other"},
        stream=IteratorStream(chunks(padded(MAX_RESPONSE_SIZE + 1), sent)),
    )

    client = Glances(
        version=4,
        username=username,
        password=password,
        httpx_client=httpx.AsyncClient(follow_redirects=True),
    )
    with pytest.raises(GlancesApiNoDataAvailable):
        await client.get_data("all")

    assert sent == []
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "error"),
    [(MAX_RESPONSE_SIZE, None), (MAX_RESPONSE_SIZE + 1, GlancesApiConnectionError)],
)
async def test_buffered_body_is_capped(size: int, error: type[Exception] | None) -> None:
    """Test that a body a transport has already read is used, and capped."""

    def handler(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(200, content=padded(size))
        # Leave no Content-Length, so that the read body itself is checked
        del response.headers["Content-Length"]
        return response

    client = Glances(
        version=4,
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    if error is None:
        await client.get_data("all")
        assert client.data == MEM
    else:
        with pytest.raises(error):
            await client.get_data("all")
        assert client.data == {}


@pytest.mark.asyncio
async def test_invalid_declared_size_falls_back_to_reading(
    httpx_mock: HTTPXMock,
) -> None:
    """Test that an invalid Content-Length still gets the answer read, capped."""
    httpx_mock.add_response(
        headers={"Content-Length": "invalid"},
        stream=IteratorStream(chunks(padded(1024), [])),
    )

    client = Glances(version=4)
    await client.get_data("all")

    assert client.data == MEM

"""Test the error handling of the client."""

import json
import logging
from unittest import mock

import pytest
from pytest_httpx import HTTPXMock

from glances_api import Glances, exceptions


def test_version_2_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Test the warning for API version 2."""
    with caplog.at_level(logging.WARNING):
        Glances(version=2)
    assert "older than v3" in caplog.text


@pytest.mark.asyncio
async def test_password_without_username() -> None:
    """Test a password without a username."""
    client = Glances(password="secret")
    with pytest.raises(ValueError):
        await client.get_data("all")


@pytest.mark.asyncio
async def test_unauthorized(httpx_mock: HTTPXMock) -> None:
    """Test wrong credentials."""
    httpx_mock.add_response(status_code=401)

    client = Glances(username="glances", password="wrong")
    with pytest.raises(exceptions.GlancesApiAuthorizationError):
        await client.get_data("all")


@pytest.mark.asyncio
async def test_other_endpoint(httpx_mock: HTTPXMock) -> None:
    """Test an endpoint whose data is not stored."""
    httpx_mock.add_response(json={"percent": 42.0})

    client = Glances()
    await client.get_data("mem")

    assert client.data == {}
    assert client.plugins == []


@pytest.mark.asyncio
async def test_invalid_data(httpx_mock: HTTPXMock) -> None:
    """Test data that can not be loaded."""
    httpx_mock.add_response(json={})

    client = Glances()
    with (
        mock.patch.object(json, "loads", side_effect=TypeError),
        pytest.raises(exceptions.GlancesApiConnectionError),
    ):
        await client.get_data("all")


@pytest.mark.asyncio
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_metrics_not_available(httpx_mock: HTTPXMock) -> None:
    """Test the metrics of a missing plugin."""
    httpx_mock.add_response(url="http://localhost:61208/api/3/all", json={})
    httpx_mock.add_response(
        url="http://localhost:61208/api/3/pluginslist", json=["mem"]
    )

    client = Glances()
    with pytest.raises(exceptions.GlancesApiError):
        await client.get_metrics("gpu")


@pytest.mark.asyncio
async def test_network_v3_without_counters(httpx_mock: HTTPXMock) -> None:
    """Test a Glances v3 interface without rx and tx."""
    httpx_mock.add_response(
        json={
            "network": [
                {
                    "interface_name": "lo",
                    "time_since_update": 1,
                    "is_up": True,
                    "speed": 0,
                }
            ]
        }
    )

    client = Glances()
    result = await client.get_ha_sensor_data()

    assert result["network"] == {
        "lo": {"is_up": True, "rx": None, "tx": None, "speed": 0.0}
    }


@pytest.mark.asyncio
async def test_amps_result_without_count(httpx_mock: HTTPXMock) -> None:
    """Test an AMP result that does not start with a count."""
    httpx_mock.add_response(
        json={"amps": [{"name": "Default", "result": "CPU: 0.0% | MEM: 0.0%"}]}
    )

    client = Glances(version=4)
    result = await client.get_ha_sensor_data()

    assert result["amps"] == {
        "Default": {"result": "CPU: 0.0% | MEM: 0.0%", "resultcount": 0}
    }

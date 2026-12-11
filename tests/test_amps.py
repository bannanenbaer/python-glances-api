"""Test the AMP sensors."""

import pytest
from pytest_httpx import HTTPXMock

from glances_api import Glances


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


@pytest.mark.asyncio
async def test_amps_without_result(httpx_mock: HTTPXMock) -> None:
    """Test an AMP without a result."""
    httpx_mock.add_response(json={"amps": [{"name": "Default", "result": None}]})

    client = Glances(version=4)
    result = await client.get_ha_sensor_data()

    assert result["amps"] == {"Default": {"result": "None", "resultcount": 0}}

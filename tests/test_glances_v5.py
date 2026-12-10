"""Test the support of the Glances v5 API.

The fixtures in ``tests/fixtures`` are real answers of Glances 5.0.0 and of
Glances 4.5.10, recorded at the same time on the same host (three Docker
containers, one of them with a health check, and one AMP). The
``processlist`` and ``programlist`` plugins are left out of them, as the
library does not read them.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock

from glances_api import Glances
from glances_api.exceptions import GlancesApiNoDataAvailable

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    """Load a JSON fixture."""
    return json.loads((FIXTURES / name).read_text())


def structure(sensor_data: dict[str, Any]) -> dict[str, Any]:
    """Return the keys of the sensor data, and the keys of their entries."""
    result: dict[str, Any] = {}
    for section, value in sensor_data.items():
        if isinstance(value, dict):
            result[section] = {
                tuple(sorted(entry)) if isinstance(entry, dict) else type(entry)
                for entry in value.values()
            }
        else:
            result[section] = type(value)
    return result


@pytest.mark.asyncio
async def test_ha_sensor_data_v5(httpx_mock: HTTPXMock) -> None:
    """Test the sensor data from a Glances v5 server."""
    httpx_mock.add_response(
        url="http://localhost:61208/api/5/all", json=load_fixture("glances_v5_all.json")
    )

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    # Rates per second (bytes_recv/bytes_sent/read_bytes/write_bytes)
    assert result["network"]["eth0"] == {"is_up": True, "rx": 92, "tx": 60, "speed": 0.0}
    # 10 Gbit/s link: same value as "speed" in Glances v4 (Mbit/s * 1024**2)
    assert result["network"]["docker0"] == {
        "is_up": True,
        "rx": 0,
        "tx": 0,
        "speed": 9.8,
    }
    assert result["diskio"]["vda"] == {"read": 0, "write": 37434}
    assert result["fs"]["/"] == {
        "disk_use": 9.0,
        "disk_use_percent": 13.1,
        "disk_size": 252.0,
        "disk_free": 59.7,
    }
    assert result["mem"] == {
        "memory_use_percent": 3.7,
        "memory_use": 590.3,
        "memory_free": 14894.9,
    }
    assert result["memswap"] == {"swap_use_percent": 0.0, "swap_use": 0.0, "swap_free": 0.0}
    assert result["load"] == {
        "processor_load": 0.31591796875,
        "processor_load_1m": 1.4541015625,
        "processor_load_5m": 0.771484375,
    }
    assert result["processcount"] == {
        "process_running": 1,
        "process_total": 92,
        "process_thread": 231,
        "process_sleeping": 44,
    }
    assert result["cpu"] == {"cpu_use_percent": 37.6}
    assert result["percpu"]["1"] == {"cpu_use_percent": 100.0}
    # Glances v5 sends the seconds, Glances v4 the str() of a timedelta
    assert result["uptime"] == "0:05:58"
    # "healthy" counts as active, as in Glances v4
    assert result["docker"] == {
        "docker_active": 3,
        "docker_cpu_use": 97.6,
        "docker_memory_use": 3.3,
    }
    assert result["containers"] == {
        "gl-busy": {"container_cpu_use": 95.7, "container_memory_use": 1.4},
        "gl-health": {"container_cpu_use": 1.9, "container_memory_use": 1.0},
        "gl-idle": {"container_cpu_use": 0.0, "container_memory_use": 0.9},
    }
    assert json.loads(json.loads(result["containerslist"])[1]) == {
        "n": "gl-health",
        "c": 1.9,
        "m": 1.0,
        # Glances v5 sends "started_at" instead of "uptime"
        "u": "None",
        "s": "healthy",
        "i": "786df3d8",
        "e": "docker",
    }
    assert result["amps"] == {
        "Sleepers": {"result": "2 sleeping processes", "resultcount": "2"}
    }
    # Empty lists in the answer: no sensors, GPU or RAID on this host
    assert "sensors" not in result
    assert "gpu" not in result
    assert "raid" not in result


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_same_structure_as_v4(httpx_mock: HTTPXMock) -> None:
    """Test that Glances v5 and v4 give the same structure on the same host."""
    httpx_mock.add_response(
        url="http://localhost:61208/api/5/all", json=load_fixture("glances_v5_all.json")
    )
    httpx_mock.add_response(
        url="http://localhost:61208/api/4/all", json=load_fixture("glances_v4_all.json")
    )

    result_v5 = await Glances(version=5).get_ha_sensor_data()
    result_v4 = await Glances(version=4).get_ha_sensor_data()

    assert structure(result_v5) == structure(result_v4)
    assert set(result_v5["containers"]) == set(result_v4["containers"])
    assert set(result_v5["fs"]) == set(result_v4["fs"])
    assert result_v5["docker"]["docker_active"] == result_v4["docker"]["docker_active"]


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_first_cycle(httpx_mock: HTTPXMock) -> None:
    """Test the sensor data right after a Glances v5 server starts."""
    # No rate before the second sample, containers and AMPs not collected yet
    httpx_mock.add_response(json=load_fixture("glances_v5_all_first_cycle.json"))

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    assert result["network"]["eth0"] == {
        "is_up": True,
        "rx": None,
        "tx": None,
        "speed": 0.0,
    }
    assert result["diskio"]["vda"] == {"read": None, "write": None}
    assert result["uptime"] == "0:05:38"
    assert result["amps"] == {"Sleepers": {"result": "None", "resultcount": 0}}
    assert "containers" not in result
    assert "docker" not in result


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_sensors_gpu_raid(httpx_mock: HTTPXMock) -> None:
    """Test the sensors, GPU and RAID arrays of Glances v5.

    The host of the real fixtures has none of them: these items follow the
    fields declared by the Glances 5.0.0 plugins.
    """
    response = {
        "sensors": {
            "data": [
                {
                    "label": "Package id 0",
                    "type": "temperature_core",
                    "unit": "C",
                    "value": 45.0,
                    "warning": 80.0,
                    "critical": 100.0,
                }
            ],
            "time_since_update": 30.0,
            "_levels": {},
            "_key": "label",
        },
        "gpu": {
            "data": [
                {
                    "gpu_id": "nvidia0",
                    "name": "NVIDIA GeForce RTX 4080",
                    "proc": 12,
                    "mem": 13.3,
                    "temperature": 38,
                    "hide_temperature": False,
                    "fan_speed": 30,
                }
            ],
            "time_since_update": 2.0,
            "_levels": {},
            "_key": "gpu_id",
        },
        "raid": {
            "data": [
                {
                    "name": "md0",
                    "type": "raid1",
                    "status": "active",
                    "used": 2,
                    "available": 2,
                    "components": {"sda1": "0", "sdb1": "1"},
                    "config": "UU",
                }
            ],
            "time_since_update": 2.0,
            "_levels": {},
            "_key": "name",
        },
    }
    httpx_mock.add_response(json=response)

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    assert result == {
        "sensors": {"Package id 0": {"temperature_core": 45.0}},
        "gpu": {
            "NVIDIA GeForce RTX 4080 (GPU nvidia0)": {
                "temperature": 38,
                "mem": 13.3,
                "proc": 12,
                "fan_speed": 30,
            }
        },
        # Same dict by array name as Glances v4
        "raid": {
            "md0": {
                "type": "raid1",
                "status": "active",
                "used": 2,
                "available": 2,
                "components": {"sda1": "0", "sdb1": "1"},
                "config": "UU",
            }
        },
    }


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_missing_and_empty_plugins(
    httpx_mock: HTTPXMock,
) -> None:
    """Test plugins which are empty, not collected yet or not available."""
    response = {
        # Empty list
        "fs": {"data": [], "time_since_update": 2.0, "_levels": {}, "_key": "mnt_point"},
        "containers": {
            "data": [],
            "time_since_update": 2.0,
            "disable_stats": [],
            "max_name_size": 20,
            "_levels": {},
            "_key": "name",
        },
        # Registered, but not collected yet
        "network": {},
        "uptime": {},
        # Not in the list of plugins
        "alert": None,
        "mem": load_fixture("glances_v5_all.json")["mem"],
    }
    httpx_mock.add_response(json=response)

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    assert result == {
        "mem": {
            "memory_use_percent": 3.7,
            "memory_use": 590.3,
            "memory_free": 14894.9,
        }
    }


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_container_without_stats(
    httpx_mock: HTTPXMock,
) -> None:
    """Test a container without CPU and memory stats ([containers] no_stats)."""
    container = load_fixture("glances_v5_all.json")["containers"]["data"][0]
    container.update({"cpu_percent": None, "memory_usage": None})
    httpx_mock.add_response(
        json={"containers": {"data": [container], "_levels": {}, "_key": "name"}}
    )

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    assert result["docker"] == {
        "docker_active": 1,
        "docker_cpu_use": 0.0,
        "docker_memory_use": 0.0,
    }
    assert result["containers"] == {
        "gl-busy": {"container_cpu_use": 0.0, "container_memory_use": 0.0}
    }


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_uptime_days(httpx_mock: HTTPXMock) -> None:
    """Test an uptime of more than one day, in the format of Glances v4."""
    httpx_mock.add_response(
        json={"uptime": {"seconds": 296720, "time_since_update": 2.0, "_levels": {}}}
    )

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    assert result == {"uptime": "3 days, 10:25:20"}


@pytest.mark.asyncio
@pytest.mark.httpx_mock(can_send_already_matched_responses=True)
async def test_get_metrics_v5(httpx_mock: HTTPXMock) -> None:
    """Test the metrics of Glances v5, with the list plugins unwrapped."""
    httpx_mock.add_response(
        url="http://localhost:61208/api/5/all", json=load_fixture("glances_v5_all.json")
    )
    httpx_mock.add_response(
        url="http://localhost:61208/api/5/pluginslist",
        json=load_fixture("glances_v5_pluginslist.json"),
    )

    client = Glances(version=5)

    await client.get_metrics("fs")
    assert isinstance(client.values, list)
    assert client.values[0]["mnt_point"] == "/"

    await client.get_metrics("mem")
    assert client.values
    assert client.values["percent"] == 3.7
    # Removed in Glances v5
    assert "percent_min" not in client.values


@pytest.mark.asyncio
async def test_unknown_api_version(httpx_mock: HTTPXMock) -> None:
    """Test a Glances v5 server asked for the v4 API, which answers 404."""
    httpx_mock.add_response(
        url="http://localhost:61208/api/4/all",
        status_code=404,
        json=load_fixture("glances_v5_not_found.json"),
    )

    client = Glances(version=4)
    with pytest.raises(GlancesApiNoDataAvailable):
        await client.get_ha_sensor_data()

    assert not client.data


@pytest.mark.asyncio
async def test_try_versions_5_then_4(httpx_mock: HTTPXMock) -> None:
    """Test a client which tries v5 first on a Glances v4 server."""
    httpx_mock.add_response(
        url="http://localhost:61208/api/5/all",
        status_code=404,
        json={"detail": "Not Found"},
    )
    httpx_mock.add_response(
        url="http://localhost:61208/api/4/all", json=load_fixture("glances_v4_all.json")
    )

    with pytest.raises(GlancesApiNoDataAvailable):
        await Glances(version=5).get_ha_sensor_data()

    result = await Glances(version=4).get_ha_sensor_data()
    assert result["uptime"] == "0:05:58"


def test_unwrap_collections() -> None:
    """Test that only the list plugins of Glances v5 are unwrapped."""
    data = {
        "fs": {"data": [{"mnt_point": "/"}], "_levels": {}, "_key": "mnt_point"},
        "mem": {"percent": 3.7, "time_since_update": 2.0, "_levels": {}},
        "network": {},
        "alert": None,
    }

    assert Glances._unwrap_collections(data) == {
        "fs": [{"mnt_point": "/"}],
        "mem": {"percent": 3.7, "time_since_update": 2.0, "_levels": {}},
        "network": {},
        "alert": None,
    }


@pytest.mark.asyncio
async def test_ha_sensor_data_v5_uptime_without_seconds(httpx_mock: HTTPXMock) -> None:
    """Test an uptime plugin without the seconds field."""
    httpx_mock.add_response(
        json={"uptime": {"time_since_update": 2.0, "_levels": {}}}
    )

    client = Glances(version=5)
    result = await client.get_ha_sensor_data()

    assert result == {}


@pytest.mark.asyncio
async def test_ha_sensor_data_v4_raid(httpx_mock: HTTPXMock) -> None:
    """Test that the RAID arrays of Glances v4 are kept as they are."""
    raid = {
        "md0": {
            "type": "raid1",
            "status": "active",
            "used": 2,
            "available": 2,
            "components": {"sda1": "0", "sdb1": "1"},
            "config": "UU",
        }
    }
    httpx_mock.add_response(json={"raid": raid})

    client = Glances(version=4)
    result = await client.get_ha_sensor_data()

    assert result == {"raid": raid}

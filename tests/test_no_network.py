import httpx
import pytest
from pytest_socket import SocketBlockedError


def test_network_is_disabled_in_tests() -> None:
    with pytest.raises(SocketBlockedError):
        httpx.get("https://api.elections.kalshi.com/trade-api/v2/historical/cutoff")

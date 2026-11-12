"""Exercise the existing strict HTTP recovery contract with preset CPU SAC."""

import pytest

from tests.service import test_sac_resume_api as contract
from tests.service.test_sac_resume_api import (  # noqa: F401
    test_http_owned_episode_retry,
    test_real_node_spawn_delivery_failure_recovers_final_episode,
)
from tests.service.test_sac_simulation import request


@pytest.fixture(autouse=True)
def preset_request(monkeypatch):
    def preset(artifact):
        body = request(artifact)
        body["recipe_snapshot"]["nodes"][0]["parameters"].update(
            episodes=2, horizon=4, batch_size=2, hidden=4)
        return body

    monkeypatch.setattr(contract, "custom_request", preset)

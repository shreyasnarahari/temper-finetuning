import httpx
import pytest
from support import FakeTime
from temper_cloud.readiness import NotReadyError, http_probe, wait_ready

MODEL = "google/teacher"


def scripted(*replies):
    queue = list(replies)

    def handler(request):
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(200, json={"data": [{"id": name} for name in reply]})

    return http_probe("http://host/v1", "key", transport=httpx.MockTransport(handler))


def test_only_the_third_reply_is_ready():
    time = FakeTime()
    probe = scripted(httpx.ConnectError("refused"), ["another/model"], [MODEL])
    used = wait_ready(probe, MODEL, timeout=60, interval=5, clock=time.clock, sleep=time.sleep)
    assert used == 3
    assert time.sleeps == [5, 5]


def test_a_wrong_model_fails_within_the_bound():
    time = FakeTime()
    with pytest.raises(NotReadyError, match="another/model"):
        wait_ready(
            scripted(["another/model"]),
            MODEL,
            timeout=60,
            interval=5,
            clock=time.clock,
            sleep=time.sleep,
        )
    assert time.now <= 60


def test_a_dead_server_fails_at_once():
    time = FakeTime()
    probe = scripted(httpx.ConnectError("refused"))
    with pytest.raises(NotReadyError, match="exited"):
        wait_ready(
            probe,
            MODEL,
            timeout=600,
            clock=time.clock,
            sleep=time.sleep,
            still_alive=lambda: False,
        )
    assert time.now == 0


def test_the_probe_authenticates_against_the_models_route():
    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers["authorization"]))
        return httpx.Response(200, json={"data": []})

    http_probe("http://host/v1", "key", transport=httpx.MockTransport(handler))()
    assert seen == [("/v1/models", "Bearer key")]


@pytest.mark.parametrize("body", [b"<html>", b"[]", b'{"data": [{}]}'])
def test_malformed_replies_count_as_not_ready(body):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    time = FakeTime()
    with pytest.raises(NotReadyError):
        wait_ready(
            http_probe("http://host/v1", None, transport=transport),
            MODEL,
            timeout=10,
            clock=time.clock,
            sleep=time.sleep,
        )

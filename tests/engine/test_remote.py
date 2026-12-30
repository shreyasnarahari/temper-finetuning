"""Branch stores when the Hub fails for a moment, before or after it has done the work."""

import sys

import httpx
import pytest
from fake_hub import FakeHub, http_error
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from temper_engine.remote import TRIES, HubStore, LocalStore, StaleWriterError, StoreError

LOST = httpx.ReadTimeout("lost")
# The installed client is built on one of the two, and its errors are not those of the other.
CLIENT = sys.modules[HfHubHTTPError.__mro__[1].__module__.partition(".")[0]]


@pytest.fixture
def hub():
    return FakeHub()


@pytest.fixture
def waits():
    return []


@pytest.fixture
def store(hub, waits):
    found = HubStore("example/ckpt", "run/r", api=hub, sleep=waits.append)
    found.commit({"first": b"1"}, "first", None)
    return found


@pytest.mark.parametrize("done", [False, True], ids=["refused", "accepted"])
@pytest.mark.parametrize(
    "error", [http_error(502), http_error(429), LOST, CLIENT.ConnectError("away")]
)
def test_a_commit_survives_a_bad_moment_and_happens_once(hub, store, waits, error, done):
    parent = store.head()
    before = len(hub.commits)
    hub.faults["create_commit"] = [(error, done)]
    revision = store.commit({"a": b"2"}, "second", parent)
    assert (store.head(), len(hub.commits) - before) == (revision, 1)
    assert hub.commits[revision].parent == parent
    assert store.read_bytes("a") == b"2"
    assert waits == [1.0]


def test_the_errors_under_test_are_those_of_the_installed_client():
    assert issubclass(HfHubHTTPError, CLIENT.HTTPError)
    assert issubclass(CLIENT.ConnectError, CLIENT.TransportError)


def test_a_lost_reply_is_not_mistaken_for_another_writer(hub, store):
    """The branch still looks unchanged right after the failure, so the commit is sent again."""
    parent = store.head()
    hub.faults["create_commit"] = [(LOST, True)]
    listing, seen = hub.list_repo_commits, []

    def late(**arguments):
        seen.append(1)
        return listing(**arguments)[1:] if len(seen) == 1 else listing(**arguments)

    hub.list_repo_commits = late
    assert store.commit({"a": b"2"}, "second", parent) == store.head()
    assert len(hub.commits) == 3


def test_another_writer_is_still_noticed_after_a_failure(hub, store):
    parent = store.head()
    other = HubStore("example/ckpt", "run/r", api=hub)
    theirs = other.commit({"a": b"theirs"}, "second", parent)
    hub.faults["create_commit"] = [(LOST, False)]
    with pytest.raises(StaleWriterError):
        store.commit({"a": b"ours"}, "second", parent)
    assert store.head() == theirs


def test_an_outage_ends_with_the_hubs_own_error(hub, store, waits):
    hub.faults["create_commit"] = [(http_error(503), False)] * TRIES
    with pytest.raises(Exception, match="503"):
        store.commit({"a": b"2"}, "second", store.head())
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_a_refusal_is_not_repeated(hub, store, waits):
    hub.faults["create_commit"] = [(http_error(403), False)]
    with pytest.raises(Exception, match="403"):
        store.commit({"a": b"2"}, "second", store.head())
    assert waits == []


@pytest.mark.parametrize(
    ("method", "ask"),
    [
        ("list_repo_refs", lambda store, path: store.head()),
        ("list_repo_tree", lambda store, path: store.list_files()),
        ("repo_info", lambda store, path: store.require_private()),
        ("snapshot_download", lambda store, path: store.download("", path)),
        ("hf_hub_download", lambda store, path: store.read_bytes("first")),
    ],
)
def test_reads_are_repeated(hub, store, tmp_path, method, ask):
    expected = ask(store, tmp_path / "a")
    hub.faults[method] = [(http_error(500), False), (LOST, False)]
    assert ask(store, tmp_path / "b") == expected
    assert hub.faults[method] == []


def test_a_lost_connection_does_not_mean_that_a_file_is_missing(hub, store):
    hub.faults["hf_hub_download"] = [(LocalEntryNotFoundError("no connection"), False)]
    assert store.read_bytes("first") == b"1"
    with pytest.raises(StoreError, match="does not exist"):
        store.read_bytes("absent")


@pytest.mark.parametrize("done", [False, True], ids=["refused", "accepted"])
def test_branches_and_tags_are_created_once(hub, waits, done):
    store = HubStore("example/ckpt", "run/new", api=hub, sleep=waits.append)
    hub.faults["create_branch"] = [(LOST, done)]
    hub.faults["create_tag"] = [(LOST, done)]
    revision = store.commit({"a": b"1"}, "first", None)
    assert store.pin("chosen", revision) == store.pinned("chosen") == revision
    with pytest.raises(StaleWriterError):
        HubStore("example/ckpt", "run/new", api=hub).commit({"a": b"2"}, "first", None)


def test_local_revisions_come_from_their_content(tmp_path):
    def build(name):
        store = LocalStore(tmp_path / name, "r")
        first = store.commit({"a": b"1"}, "one", None)
        return [first, store.commit({"a": b"1"}, "again", first)]

    assert build("x") == build("y")
    assert len(set(build("z"))) == 2
    assert all(len(revision) == 40 for revision in build("w"))

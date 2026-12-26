import pytest
from pydantic import ValidationError
from repo_rules import (
    MEMBERS,
    excluded_models,
    member_violations,
    provider_violations,
    python_files,
)
from support import BATCH, ROOT
from temper_cloud.spec import JobSpec

PACKAGES = {path.name: path for path in (ROOT / "packages").glob("*/src/temper_*")}


def test_every_member_is_covered():
    assert set(PACKAGES) == set(MEMBERS)


@pytest.mark.parametrize("package", sorted(MEMBERS))
def test_members_respect_import_boundaries(package):
    for path in python_files(PACKAGES[package]):
        source = path.read_text("utf-8")
        assert member_violations(package, source) == [], path
        if package != "temper_cloud":
            assert provider_violations(source) == [], path


def test_export_scripts_stay_provider_neutral():
    for path in python_files(ROOT / "packages" / "export"):
        assert provider_violations(path.read_text("utf-8")) == [], path


def test_configs_name_no_excluded_model():
    for path in (ROOT / "configs").rglob("*"):
        if path.is_file():
            assert excluded_models(path.read_text("utf-8")) == [], path


@pytest.mark.parametrize(
    ("package", "source"),
    [
        ("temper_sandbox", "import temper_engine"),
        ("temper_train", "from temper_cloud.spec import JobSpec"),
        ("temper_cloud", "def f():\n    import temper_train.smoke"),
    ],
)
def test_boundary_scan_rejects(package, source):
    assert member_violations(package, source)


@pytest.mark.parametrize(
    "source",
    ["import modal", "from runpod import api", 'URL = "https://api.runpod.io/v2/pods"'],
)
def test_provider_scan_rejects(source):
    assert provider_violations(source)


def test_model_scan_rejects():
    assert excluded_models("model: Qwen/Qwen3-8B")


@pytest.mark.parametrize("field", ["gpuTypeIds", "modal_volume", "dockerStartCmd", "stopAt"])
def test_job_files_reject_provider_fields(field):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        JobSpec.model_validate({**BATCH, field: "x"})

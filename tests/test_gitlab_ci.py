from pathlib import Path

import yaml

GITLAB_CI_PATH = Path(__file__).resolve().parent.parent / ".gitlab-ci.yml"


def test_gitlab_ci_stages_and_jobs() -> None:
    config = yaml.safe_load(GITLAB_CI_PATH.read_text(encoding="utf-8"))
    assert config["stages"] == ["lint", "test", "validate", "build"]

    for required_job in (
        "lint:ruff",
        "test:smoke",
        "test:full",
        "validate:manifests",
        "validate:helm",
        "validate:airflow-dag",
        "build:docker",
    ):
        assert required_job in config
        assert "script" in config[required_job]

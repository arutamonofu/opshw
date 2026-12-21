from pathlib import Path

from sklearn.datasets import load_iris

from opshw.registry import (
    load_model_by_alias,
    load_model_by_version,
    run_lifecycle_demo,
)


def test_registry_lifecycle_and_alias_switch(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    model_name = "iris-test-registry"

    result = run_lifecycle_demo(model_name=model_name, tracking_uri=tracking_uri)
    v1 = result["v1"]
    v2 = result["v2"]

    assert v1["version"] != v2["version"]
    assert result["first_champion"] == v1["version"]
    assert result["second_champion"] == v2["version"]
    assert 0.0 <= v1["accuracy"] <= 1.0
    assert 0.0 <= v2["accuracy"] <= 1.0

    sample = load_iris().data[:2]
    model_v1 = load_model_by_version(
        model_name=model_name, version=v1["version"], tracking_uri=tracking_uri
    )
    model_champion = load_model_by_alias(
        model_name=model_name, alias="champion", tracking_uri=tracking_uri
    )

    assert len(model_v1.predict(sample)) == 2
    assert len(model_champion.predict(sample)) == 2

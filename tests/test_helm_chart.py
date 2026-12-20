from pathlib import Path

import yaml

CHART_DIR = Path(__file__).resolve().parent.parent / "helm" / "iris-api"


def test_helm_chart_metadata_and_values() -> None:
    chart = yaml.safe_load((CHART_DIR / "Chart.yaml").read_text(encoding="utf-8"))
    values = yaml.safe_load((CHART_DIR / "values.yaml").read_text(encoding="utf-8"))

    assert chart["apiVersion"] == "v2"
    assert chart["name"] == "iris-api"
    assert values["replicaCount"] >= 1
    assert values["service"]["port"] == 8000
    assert "config" in values and "secret" in values and "resources" in values


def test_helm_templates_present() -> None:
    templates = {p.name for p in (CHART_DIR / "templates").iterdir()}
    assert {
        "_helpers.tpl",
        "configmap.yaml",
        "secret.yaml",
        "pvc.yaml",
        "deployment.yaml",
        "service.yaml",
    }.issubset(templates)

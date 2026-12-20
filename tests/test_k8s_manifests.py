from pathlib import Path

import yaml

K8S_DIR = Path(__file__).resolve().parent.parent / "k8s"


def test_k8s_manifests_are_valid_yaml_with_required_fields() -> None:
    files = sorted(K8S_DIR.glob("*.yaml"))
    assert len(files) == 7

    kinds: set[str] = set()
    for path in files:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(doc, dict), f"{path.name} must be a YAML mapping"
        assert "apiVersion" in doc
        assert "kind" in doc
        assert "metadata" in doc
        kinds.add(doc["kind"])

    assert {
        "Namespace",
        "ConfigMap",
        "Secret",
        "PersistentVolumeClaim",
        "Job",
        "Deployment",
        "Service",
    }.issubset(kinds)


def test_deployment_wires_configmap_secret_resources_and_probes() -> None:
    deployment = yaml.safe_load(
        (K8S_DIR / "deployment.yaml").read_text(encoding="utf-8")
    )
    assert deployment["metadata"]["namespace"] == "opshw"
    assert deployment["spec"]["replicas"] == 2

    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_from = container["envFrom"]
    assert {"configMapRef": {"name": "iris-api-config"}} in env_from
    assert {"secretRef": {"name": "iris-api-secret"}} in env_from
    assert "requests" in container["resources"]
    assert "limits" in container["resources"]
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"

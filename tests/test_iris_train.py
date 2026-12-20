import json
from pathlib import Path

from opshw.iris_train import train_iris


def test_train_iris_saves_model_and_metadata(tmp_path: Path) -> None:
    result = train_iris(models_dir=tmp_path, model_version="v1", c_value=1.0)
    model_path = Path(result["model_path"])
    metadata_path = Path(result["metadata_path"])

    assert model_path.exists()
    assert metadata_path.exists()

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["model_version"] == "v1"
    assert meta["accuracy"] >= 0.9
    assert meta["classes"] == ["setosa", "versicolor", "virginica"]

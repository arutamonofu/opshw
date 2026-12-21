from pathlib import Path

from opshw import api
from opshw.iris_train import train_iris


def test_api_health_and_predict_two_classes(tmp_path: Path) -> None:
    train_iris(models_dir=tmp_path, model_version="v1")
    api.load_model(model_dir=str(tmp_path), model_version="v1")

    status = api.health()
    assert status["status"] == "ok"
    assert status["model_version"] == "v1"

    setosa = api.predict(
        api.IrisFeatures(
            sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
        )
    )
    virginica = api.predict(
        api.IrisFeatures(
            sepal_length=6.9, sepal_width=3.1, petal_length=5.4, petal_width=2.1
        )
    )
    assert setosa["class_name"] == "setosa"
    assert virginica["class_name"] == "virginica"
    assert setosa["model_version"] == virginica["model_version"] == "v1"

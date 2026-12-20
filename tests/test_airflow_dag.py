import importlib.util
import py_compile
from pathlib import Path

import pytest

DAG_PATH = Path(__file__).resolve().parent.parent / "dags" / "iris_mlops_dag.py"


def _load_dag_module():
    spec = importlib.util.spec_from_file_location("iris_mlops_dag", DAG_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_airflow_dag_syntax_compiles() -> None:
    py_compile.compile(str(DAG_PATH), doraise=True)


def test_airflow_dag_task_functions(tmp_path: Path) -> None:
    mod = _load_dag_module()

    data_info = mod.prepare_and_validate_data()
    assert data_info["n_samples"] == 150
    assert data_info["n_features"] == 4

    train_res = mod.train_iris_model(models_dir=str(tmp_path), model_version="v1")
    eval_res = mod.evaluate_and_register_model(train_res, threshold=0.9)
    assert eval_res["promoted"] is True

    msg = mod.notify_complete(eval_res)
    assert "Iris pipeline complete" in msg

    with pytest.raises(ValueError, match="ниже минимального порога"):
        mod.evaluate_and_register_model(
            {"metadata": {"model_version": "v0", "accuracy": 0.5}},
            threshold=0.9,
        )

from churn.training.serializer import ModelSerializer
from sklearn.linear_model import LogisticRegression


def test_save_and_load_model(tmp_path):
    serializer = ModelSerializer(base_path=tmp_path)

    model = LogisticRegression()
    serializer.save(model, "test_model")

    loaded = serializer.load("test_model")

    assert loaded is not None
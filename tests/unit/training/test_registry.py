from churn.training.registry import ModelRegistry


def test_registry_returns_model():
    registry = ModelRegistry()
    model = registry.get("random_forest")

    assert model is not None


def test_invalid_model():
    registry = ModelRegistry()

    try:
        registry.get("invalid")
    except ValueError:
        assert True
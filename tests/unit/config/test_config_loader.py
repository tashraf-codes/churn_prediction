from churn.config.loader import ConfigLoader


def test_training_config_loads():
    loader = ConfigLoader()
    config = loader.load_training()

    assert config.data.path is not None
    assert len(config.models) > 0


def test_database_config_loads():
    loader = ConfigLoader()
    config = loader.load_database()

    assert "postgresql" in config.url


def test_api_config_loads():
    loader = ConfigLoader()
    config = loader.load_api()

    assert config.port == 8000
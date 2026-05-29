from churn.training.selector import ModelSelector


def test_selector_picks_best():
    selector = ModelSelector()

    results = [
        {"model": "a", "metrics": {"f1": 0.5}},
        {"model": "b", "metrics": {"f1": 0.8}},
    ]

    best = selector.select(results)

    assert best["model"] == "b"
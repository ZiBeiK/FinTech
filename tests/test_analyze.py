from experiments.analyze_a import paired_drop


def test_drop_uses_the_same_parents_not_the_overall_clean_set():
    clean = [
        {"id": "a", "dataset": "financebench", "correct": True},
        {"id": "b", "dataset": "financebench", "correct": False},
        {"id": "unused", "dataset": "financebench", "correct": False},
    ]
    stress = [
        {"id": "a__temporal", "parent_id": "a", "condition": "temporal", "correct": False},
        {"id": "b__temporal", "parent_id": "b", "condition": "temporal", "correct": False},
        {"id": "a__entity", "parent_id": "a", "condition": "entity", "correct": True},
    ]
    summary = {item["condition"]: item for item in paired_drop(clean, stress)}
    assert summary["temporal"]["n_pairs"] == 2
    assert summary["temporal"]["clean_accuracy"] == 0.5
    assert summary["temporal"]["perturbed_accuracy"] == 0.0
    assert summary["temporal"]["drop_pp"] == 50.0
    assert summary["entity"]["n_pairs"] == 1
    assert summary["entity"]["clean_accuracy"] == 1.0
    assert summary["unit"]["n_pairs"] == 0

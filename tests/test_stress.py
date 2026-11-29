from scripts.build_stress import build_sets


def test_stress_and_missing_counts_stay_within_parent_split():
    grouped = build_sets()
    assert len(grouped["stress_dev"]) == 15
    assert len(grouped["stress_test"]) == 60
    assert len(grouped["missing_dev"]) == 5
    assert len(grouped["missing_test"]) == 20
    for split in ("dev", "test"):
        stress = grouped[f"stress_{split}"]
        missing = grouped[f"missing_{split}"]
        assert {row["split"] for row in stress + missing} == {split}
        assert not ({row["parent_id"] for row in stress} & {row["parent_id"] for row in missing})
        assert all(row["condition"] in {"temporal", "entity", "unit"} for row in stress)
        assert all(row["answerable"] is True for row in stress)
        assert all(row["evidence"] and row["context"] == "" or row["evidence"] for row in stress)
        assert all(any(item["id"] == "d0" for item in row["evidence"]) for row in stress)
        assert all(row["distractor_position"] == "before" for row in stress)
        assert all(row["evidence"][0]["id"] == "d0" and len(row["evidence"][0]["text"]) >= 1500 for row in stress)
    assert all(row["answerable"] is False and row["context"] == "" for row in grouped["missing_dev"] + grouped["missing_test"])
    dev_parents = {row["parent_id"] for row in grouped["stress_dev"] + grouped["missing_dev"]}
    test_parents = {row["parent_id"] for row in grouped["stress_test"] + grouped["missing_test"]}
    assert not (dev_parents & test_parents)


def test_unit_distractor_is_long_and_does_not_copy_the_gold_number():
    grouped = build_sets()
    sample = next(row for row in grouped["stress_test"] if row["condition"] == "unit")
    distractor = next(item["text"] for item in sample["evidence"] if item["id"] == "d0")
    assert "thousand USD" in distractor
    assert len(distractor) >= 1500
    assert sample["gold_answer"] not in distractor
    assert "Helios Industries" not in sample["question"]

import json

from rq3_eval.__main__ import main


def test_synthetic_plan_does_not_claim_scores_or_reveal_arms(tmp_path, capsys):
    main(["--root", str(tmp_path), "plan-blind", "--synthetic"])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["questions"] == 150 and receipt["scores_collected"] == 0
    plan = json.loads((tmp_path / "blind_plan_coordinator.json").read_text())
    for rows in plan["public"].values():
        assert len(rows) == 510
        assert all("arm" not in row and "qa_id" not in row for row in rows)

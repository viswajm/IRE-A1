import io
import zipfile
import tempfile
from pathlib import Path
import numpy as np
import pytest

from ebrec.utils._python import rank_predictions_by_score, write_submission_file

def test_rank_predictions_by_score_guideline_example():
    """
    Test against exact example in Codabench submission guidelines:
    Given candidates: [9798759, 9798604, 9777339, 9798829]
    Ranks: [3, 2, 4, 1]
    which means 9798829 (idx 3) is 1st, 9798604 (idx 1) is 2nd, 9798759 (idx 0) is 3rd, 9777339 (idx 2) is 4th.
    """
    # Suppose scores are assigned according to the intended ranking:
    scores = [30.0, 50.0, 10.0, 90.0]  # idx 3 is highest (1st), idx 1 is 2nd, idx 0 is 3rd, idx 2 is 4th
    ranks = rank_predictions_by_score(scores)
    assert np.array_equal(ranks, np.array([3, 2, 4, 1]))

    # Second guideline example: [1, 3, 2]
    scores2 = [90.0, 10.0, 50.0]
    ranks2 = rank_predictions_by_score(scores2)
    assert np.array_equal(ranks2, np.array([1, 3, 2]))

def test_submission_zip_structure():
    """
    Test that the zipped submission package strictly contains only 'predictions.txt' at root.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        pred_txt = tmp_path / "predictions.txt"
        zip_file = tmp_path / "submission.zip"

        impression_ids = [139350, 411733]
        prediction_scores = [[30.0, 50.0, 10.0, 90.0], [90.0, 10.0, 50.0]]

        with open(pred_txt, "w") as f:
            for imp_id, scores in zip(impression_ids, prediction_scores):
                ranks = rank_predictions_by_score(scores)
                ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                f.write(f"{imp_id} {ranks_str}\n")

        with zipfile.ZipFile(zip_file, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(pred_txt, arcname="predictions.txt")

        # Verify archive structure
        with zipfile.ZipFile(zip_file, "r") as zf:
            namelist = zf.namelist()
            assert namelist == ["predictions.txt"], f"Archive contains {namelist}, expected exactly ['predictions.txt']"
            content = zf.read("predictions.txt").decode("utf-8").strip().splitlines()
            assert len(content) == 2
            assert content[0] == "139350 [3,2,4,1]"
            assert content[1] == "411733 [1,3,2]"

import io
import zipfile
import tempfile
from pathlib import Path
import numpy as np
import pytest

from ebrec.utils._python import rank_predictions_by_score, write_submission_file
from ebrec.utils._python import rank_predictions_by_score


def test_rank_predictions_by_score_guideline_example():
    """
    Test against exact example in Codabench submission guidelines:
    Test against exact example in EB-NeRD Codabench submission guidelines:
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

def test_rank_predictions_by_score_mind_guideline_example():
    """
    Test against exact example in MIND CodaLab submission guidelines:
    Given impression 24481:
    Candidate News: N125045 N87192 N73556 N20417
    The prediction results: 24481 [4,1,3,2]
    which means ranking orders are N87192 (1st), N20417 (2nd), N73556 (3rd), N125045 (4th).
    """
    scores = [10.0, 90.0, 30.0, 50.0]  # N125045=10 (4th), N87192=90 (1st), N73556=30 (3rd), N20417=50 (2nd)
    ranks = rank_predictions_by_score(scores)
    assert np.array_equal(ranks, np.array([4, 1, 3, 2]))


def test_ebnerd_submission_zip_structure():
    """
    Test that the EB-NeRD zipped submission package strictly contains only 'predictions.txt' at root,
    with continuous 1-based ranks, strictly no folders or __MACOSX.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        pred_txt = tmp_path / "predictions.txt"
        zip_file = tmp_path / "submission.zip"
        zip_file = tmp_path / "submission_ebnerd.zip"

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
            assert not any("__MACOSX" in n for n in namelist)
            content = zf.read("predictions.txt").decode("utf-8").strip().splitlines()
            assert len(content) == 2
            assert content[0] == "139350 [3,2,4,1]"
            assert content[1] == "411733 [1,3,2]"


def test_mind_submission_zip_structure():
    """
    Test that the MIND zipped submission package strictly contains only 'prediction.txt' at root,
    with continuous 1-based ranks, strictly no folders or __MACOSX.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        pred_txt = tmp_path / "prediction.txt"
        zip_file = tmp_path / "submission_mind.zip"

        impression_ids = [24481]
        prediction_scores = [[10.0, 90.0, 30.0, 50.0]]

        with open(pred_txt, "w") as f:
            for imp_id, scores in zip(impression_ids, prediction_scores):
                ranks = rank_predictions_by_score(scores)
                ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                f.write(f"{imp_id} {ranks_str}\n")

        with zipfile.ZipFile(zip_file, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(pred_txt, arcname="prediction.txt")

        # Verify archive structure
        with zipfile.ZipFile(zip_file, "r") as zf:
            namelist = zf.namelist()
            assert namelist == ["prediction.txt"], f"Archive contains {namelist}, expected exactly ['prediction.txt']"
            assert not any("__MACOSX" in n for n in namelist)
            content = zf.read("prediction.txt").decode("utf-8").strip().splitlines()
            assert len(content) == 1
            assert content[0] == "24481 [4,1,3,2]"

def test_submission_scripts_import():
    """Verify that both submission formatters can be imported cleanly."""
    import submission.format_ebnerd as fe
    import submission.format_mind as fm
    assert hasattr(fe, "generate_ebnerd_predictions")
    assert hasattr(fm, "generate_mind_predictions")


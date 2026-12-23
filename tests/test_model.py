import json
import shutil

import numpy as np
import pytest

from analyzer.model import ARTIFACTS, ModelLoadError, SentimentModel


def test_obvious_reviews(model):
    texts = ["I love it, so comfortable and flattering!", "Terrible quality, very disappointed, returned it."]
    happy, unhappy = model.predict(texts)
    assert happy.label == "positive"
    assert unhappy.label == "negative"
    assert sum(happy.probabilities.values()) == pytest.approx(1)


def test_word_weights_add_up_to_the_model_score(model):
    text = "The fit is great, great fit! But the fabric isn\u2019t great and it looks cheap."
    weights = model.explain(text)
    p = model.predict([text])[0].probabilities
    classifier = model._pipeline.named_steps["classifier"]
    classes = list(classifier.classes_)
    constant = classifier.intercept_[classes.index("positive")] - classifier.intercept_[classes.index("negative")]
    assert sum(w.weight for w in weights) + constant == pytest.approx(np.log(p["positive"] / p["negative"]))


def test_explanation_points_the_right_way(model):
    weight = {w.span.text: w.weight for w in model.explain("lovely color, terrible fabric")}
    assert weight["terrible"] < 0 < weight["lovely"]


@pytest.mark.parametrize("text", ["", "!!! 123", "\U0001f600", "Das Kleid ist wunderschön und passt perfekt."])
def test_unreadable_text_is_unclear(model, text):
    assert model.predict([text])[0].label == "unclear"


def test_batch_and_single_predictions_agree(model):
    texts = ["Too small and scratchy", "Perfect jeans", "It is okay"]
    batch = model.predict(texts)
    for text, from_batch in zip(texts, batch):
        assert model.predict([text])[0].probabilities == pytest.approx(from_batch.probabilities)


def copy_with(tmp_path, **changes):
    folder = tmp_path / "artifacts"
    shutil.copytree(ARTIFACTS, folder)
    info = json.loads((folder / "model_info.json").read_text())
    (folder / "model_info.json").write_text(json.dumps(info | changes))
    return folder


def test_wrong_sklearn_version_is_refused(tmp_path):
    with pytest.raises(ModelLoadError, match="trained with scikit-learn 0.1"):
        SentimentModel(copy_with(tmp_path, sklearn_version="0.1"))


def test_changed_model_file_is_refused(tmp_path):
    with pytest.raises(ModelLoadError, match="checksum"):
        SentimentModel(copy_with(tmp_path, sha256="0" * 64))


def test_missing_model_says_how_to_make_one(tmp_path):
    with pytest.raises(ModelLoadError, match="training.train"):
        SentimentModel(tmp_path)

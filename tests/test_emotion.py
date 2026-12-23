from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from emotion import app as web
from emotion.data import LABELS, load, normalise
from emotion.model import predict
from emotion.train import DEMO_MODEL, run

SAMPLE = Path(__file__).parent.parent / "examples" / "sample.csv"


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    return run(SAMPLE, out, folds=2), out


@pytest.fixture
def client(trained, monkeypatch):
    monkeypatch.setenv("EMOTION_MODEL", str(trained[1] / "model.joblib"))
    web.model.cache_clear()
    yield TestClient(web.app)
    web.model.cache_clear()


def write(tmp_path, body):
    path = tmp_path / "d.csv"
    path.write_text(body, encoding="utf-8")
    return path


def test_normalise():
    assert normalise("  SOOOOO   khush ") == "soo khush"
    assert normalise("میں   خوش") == "میں خوش"


def test_repeats_are_kept_once_and_conflicts_dropped(tmp_path):
    df = load(write(tmp_path, "text,label\nBohat acha!,Happy\nbohat acha,Happy\n"
                              "theek hai,Neutral\ntheek hai,Sad\nghatiya,Anger\n!!!,Sad\n"))
    assert df.values.tolist() == [["bohat acha!", "happy"], ["ghatiya", "angry"]]


@pytest.mark.parametrize("body, message", [("a,b\n1,2\n", "missing"),
                                           ("text,label\nhi,Bored\n", "Unknown label")])
def test_bad_csv_is_rejected(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        load(write(tmp_path, body))


def test_training_reports_a_held_out_test(trained):
    result, _ = trained
    assert result["train"] + result["test"] == result["rows_after_cleaning"] == 60
    assert DEMO_MODEL in result["held_out_test"]
    assert "Always neutral (baseline)" in result["cross_validation"]


def test_each_score_belongs_to_the_right_emotion(client):
    """Guards the bug in the first version, where scores were matched to the wrong names."""
    model = web.model()
    df = load(SAMPLE)
    for text, own_answer in zip(df["text"], model.predict(df["text"])):
        result = predict(model, text)
        assert result["emotion"] == own_answer
        assert max(result["probabilities"], key=result["probabilities"].get) == own_answer


def test_word_effect_is_the_measured_change(client):
    model, text = web.model(), "aaj main bohat khush hun"
    result = predict(model, text)
    index = list(model.classes_).index(result["emotion"])
    without = model.predict_proba(["aaj main bohat hun"])[0][index]
    effect = next(w["effect"] for w in result["words"] if w["word"] == "khush")
    assert effect == pytest.approx(result["probabilities"][result["emotion"]] - without, abs=2e-4)


def test_api(client):
    body = client.post("/predict", json={"text": "mujhe darr lag raha hai"}).json()
    assert set(body["probabilities"]) == set(LABELS)
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert client.get("/").status_code == 200


@pytest.mark.parametrize("text", ["", "   ", "x" * 1001])
def test_api_rejects_bad_text(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


def test_api_without_a_model(monkeypatch, tmp_path):
    monkeypatch.setenv("EMOTION_MODEL", str(tmp_path / "none.joblib"))
    web.model.cache_clear()
    assert TestClient(web.app).post("/predict", json={"text": "hi"}).status_code == 503

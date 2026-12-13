"""Automated checks for the deployed app (Streamlit AppTest, no browser needed).

Run:  python test_app.py
"""
import re
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent / "app.py")


def probability_from(at):
    text = " ".join(m.value for m in at.success) + " " + " ".join(m.value for m in at.error)
    match = re.search(r"(\d+)%", text)
    assert match, f"no probability shown: {text!r}"
    return int(match.group(1))


def run_with(credit_history="Yes", income=5000):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    at.radio[0].set_value(credit_history)
    at.number_input[0].set_value(income)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return probability_from(at)


def test_app_produces_a_prediction():
    assert 0 <= run_with() <= 100


def test_credit_history_affects_prediction():
    assert run_with("Yes") > run_with("No"), "meeting credit guidelines should raise approval odds"


if __name__ == "__main__":
    for fn in [test_app_produces_a_prediction, test_credit_history_affects_prediction]:
        fn()
        print("PASS", fn.__name__)

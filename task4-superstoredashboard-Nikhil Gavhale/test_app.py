"""Automated checks for the dashboard using Streamlit's AppTest (no browser needed).

Run:  python test_app.py
"""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent / "app.py")


def test_default_dashboard_runs_without_errors():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert labels == ["Total sales", "Total profit", "Profit margin", "Orders"], labels


def test_filters_change_the_kpis():
    at = AppTest.from_file(APP, default_timeout=60).run()
    full_sales = at.metric[0].value
    at.multiselect[0].set_value(["West"]).run()  # Region filter
    assert not at.exception
    assert at.metric[0].value != full_sales, "Region filter should change total sales"


def test_chart_types_render():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for label in ["Line", "Scatter", "Histogram", "Bar"]:
        at.radio[0].set_value(label).run()
        assert not at.exception, f"{label} chart raised: {at.exception}"


if __name__ == "__main__":
    for fn in [test_default_dashboard_runs_without_errors, test_filters_change_the_kpis, test_chart_types_render]:
        fn()
        print("PASS", fn.__name__)

"""Smoke-test every dashboard page headlessly with Streamlit's AppTest."""
import datetime as dt
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["views/overview.py", "views/scarcity.py", "views/events.py", "views/risk.py", "views/hedging.py"]


def open_page(page: str, threshold: int = 100) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.segmented_control(key="threshold").set_value(threshold)
    at.switch_page(page)
    at.run()
    return at


def assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    text = " ".join(str(h.proto) for h in at.get("html")) + " ".join(m.value for m in at.markdown)
    assert "$nan" not in text and ">nan<" not in text


@pytest.mark.parametrize("threshold", [100, 200])
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page, threshold):
    assert_clean(open_page(page, threshold))


def test_hedging_extremes():
    at = open_page("views/hedging.py")
    for ratio in (0, 100):
        at.slider[0].set_value(ratio)
        at.run()
        assert_clean(at)


def test_hedging_single_day_period_has_no_nan_text():
    at = open_page("views/hedging.py")
    at.date_input(key="hd_period").set_value((dt.date(2025, 6, 1), dt.date(2025, 6, 1)))
    at.run()
    assert_clean(at)
    text = " ".join(str(h.proto) for h in at.get("html"))
    assert "at least two days" in text


def test_risk_simulator_extreme_inputs_warn():
    at = open_page("views/risk.py")
    at.slider[0].set_value(110.0)
    at.slider[1].set_value(95.0)
    at.run()
    assert_clean(at)
    text = " ".join(str(h.proto) for h in at.get("html"))
    assert "outside the observed range" in text

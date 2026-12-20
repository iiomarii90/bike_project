"""Headless smoke test of every Streamlit page (streamlit.testing)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import pytest
from streamlit.testing.v1 import AppTest
PAGES = ["Overview", "Data exploration", "Single prediction", "Batch prediction (CSV)", "Clusters", "Model comparison & experiments", "Monitoring (drift)"]

@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]

def test_single_prediction_flow():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Single prediction").run()
    at.button[0].click().run()
    assert not at.exception and any("Predicted rentals" in m.label for m in at.metric)

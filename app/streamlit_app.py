"""Entry point for the hosted demo (Streamlit Community Cloud) and `streamlit run app/streamlit_app.py`.

The app itself lives in the package (src/renewal_risk/app.py). On your own computer, `renewal-risk app` starts it.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import renewal_risk  # noqa: F401
except ImportError:  # hosted demo: run from a clone without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from renewal_risk.app import main  # noqa: E402

main()

"""
Streamlit Cloud entrypoint.

This thin launcher keeps deployment simple:
- Streamlit Cloud main file path: streamlit_app.py
- Actual app logic/UI: eml_rewrite_gps_app.py
"""

# Importing this module executes the Streamlit UI.
import eml_rewrite_gps_app  # noqa: F401


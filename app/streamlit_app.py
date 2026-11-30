"""Streamlit entry point for the retail analytics dashboard.

Run from the project root with:

    streamlit run app/streamlit_app.py

Each analytics module gets its own section. For now every section is a
placeholder: no models, data or metrics are implemented yet.
"""

import streamlit as st

from src.config import DATA_DIR, MODELS_DIR

PROJECT_DATES = "25 September 2026 - 15 December 2026"

MODULES = {
    "Overview": "Scope, project status and how the pieces fit together.",
    "Churn Prediction": "Classification model that flags customers likely to stop buying.",
    "Customer Segmentation": "Clustering customers into groups with shared purchase behaviour.",
    "Sales Forecasting": "Regression model that forecasts future sales from historical data.",
    "Retail Assistant": "FAQ chatbot that answers basic retail and store-policy questions.",
}


def render_overview() -> None:
    st.title("Intelligent Retail Customer Experience & Analytics Platform")
    st.caption(f"Academic AI/ML internship project · {PROJECT_DATES}")

    st.info(
        "This dashboard is currently a scaffold. The analytics modules are being "
        "built during the internship, so no models, datasets or metrics are shown yet."
    )

    st.subheader("Planned modules")
    left, right = st.columns(2)
    for index, (name, description) in enumerate(
        list(MODULES.items())[1:]
    ):
        column = left if index % 2 == 0 else right
        with column:
            st.markdown(f"**{name}**")
            st.write(description)
            st.caption("Status: not implemented yet")

    st.subheader("Where things live")
    st.markdown(
        f"""
- Raw datasets: `{DATA_DIR / "raw"}`
- Cleaned datasets: `{DATA_DIR / "processed"}`
- Trained models: `{MODELS_DIR}`
- Figures and reports: `outputs/`
- Analysis notebooks: `notebooks/`
"""
    )


def render_module_placeholder(module_name: str) -> None:
    st.title(module_name)
    st.write(MODULES[module_name])
    st.warning(
        "Not implemented yet. This section will be filled in during the modelling phase."
    )


def main() -> None:
    st.set_page_config(
        page_title="Retail Customer Experience & Analytics",
        page_icon="🛍️",
        layout="wide",
    )

    section = st.sidebar.radio("Section", list(MODULES.keys()))
    st.sidebar.divider()
    st.sidebar.caption(f"Internship period: {PROJECT_DATES}")

    if section == "Overview":
        render_overview()
    else:
        render_module_placeholder(section)


if __name__ == "__main__":
    main()

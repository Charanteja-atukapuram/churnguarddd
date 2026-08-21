from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st

import churnguard


st.set_page_config(
    page_title="ChurnGuard AI 2.1",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner=True)
def load_runtime(data_file: str) -> str:
    churnguard.initialize_churnguard(data_path=data_file, force=False)
    return data_file


def render_customer_section(customer_id: str) -> None:
    profile = churnguard.score_customer_by_id(customer_id)
    if profile is None:
        st.warning(f"No customer found for id: {customer_id}")
        return

    action = churnguard.recommend_action(
        profile["churn_probability"],
        profile["expected_days_to_churn"],
        profile["uplift_score"],
        profile["top_drivers"],
        profile["monthly_charge"],
    )
    roi_result = churnguard.calculate_roi(
        profile["monthly_charge"],
        profile["uplift_score"],
        action["estimated_cost"],
    )

    st.subheader("Customer Detail")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Churn Probability", f"{profile['churn_probability'] * 100:.1f}%")
    metric_cols[1].metric("Expected Days to Churn", f"{profile['expected_days_to_churn']}")
    metric_cols[2].metric("Uplift Score", f"{profile['uplift_score']}")
    metric_cols[3].metric("Urgency", action["urgency"])

    st.write("**Recommended Action**")
    st.info(
        f"{action['recommended_action']} | Estimated cost: ${action['estimated_cost']:.2f}\n\n"
        f"Reason: {action['reason']}"
    )

    st.write("**Top Drivers**")
    st.table(profile["top_drivers"])

    st.write("**ROI Estimate**")
    roi_cols = st.columns(4)
    roi_cols[0].metric("Revenue at Risk", f"${roi_result['revenue_at_risk']:.2f}")
    roi_cols[1].metric("Expected Recovery", f"${roi_result['expected_recovery']:.2f}")
    roi_cols[2].metric("Net Expected Recovery", f"${roi_result['net_expected_recovery']:.2f}")
    roi_cols[3].metric("ROI", "n/a" if roi_result["roi"] is None else f"{roi_result['roi']}")


def resolve_customer_id(typed_customer_id: str, selected_customer_id: str) -> Optional[str]:
    if typed_customer_id.strip():
        return typed_customer_id.strip()
    if selected_customer_id != "None":
        return selected_customer_id
    return None


def main() -> None:
    st.title("ChurnGuard AI 2.1")
    st.write(
        "Predictive churn scoring and retention recommendation dashboard built from your existing project logic."
    )

    data_path = Path(churnguard.DATA_FILE)
    try:
        load_runtime(str(data_path))
    except FileNotFoundError:
        st.error(
            f"Dataset file is missing: {data_path.name}. Add it to the project root and rerun."
        )
        return
    except ValueError as exc:
        st.error(f"Data validation failed: {exc}")
        return
    except Exception:
        st.error("Could not initialize the churn models. Please check requirements and dataset format.")
        return

    if churnguard.feature_df is None:
        st.error("Model runtime is unavailable.")
        return

    st.sidebar.header("Controls")
    top_n = st.sidebar.slider("High-risk customers to display", min_value=5, max_value=30, value=12)

    high_risk_rows = churnguard.get_high_risk_customer_rows(top_n)
    customer_options = ["None"] + high_risk_rows[churnguard.ID_COLUMN].astype(str).tolist()
    selected_customer_id = st.sidebar.selectbox("Pick a high-risk customer", customer_options, index=0)
    typed_customer_id = st.sidebar.text_input("Or enter customerID manually", "")

    selected_id = resolve_customer_id(typed_customer_id, selected_customer_id)
    if st.sidebar.button("Analyze Customer"):
        if selected_id is None:
            st.warning("Please select or enter a customerID.")
        else:
            render_customer_section(selected_id)

    st.header("Portfolio Summary")
    feature_df = churnguard.feature_df
    summary_cols = st.columns(5)
    summary_cols[0].metric("Total Customers", f"{len(feature_df):,}")
    summary_cols[1].metric("Churn Rate", f"{feature_df[churnguard.TARGET_COLUMN].mean() * 100:.2f}%")
    summary_cols[2].metric("Avg Monthly Charges", f"${feature_df['MonthlyCharges'].mean():.2f}")
    summary_cols[3].metric("Avg Tenure", f"{feature_df['tenure'].mean():.1f} months")
    summary_cols[4].metric("Churned Customers", f"{int((feature_df[churnguard.TARGET_COLUMN] == 1).sum()):,}")

    st.subheader("Model Comparison")
    st.dataframe(churnguard.model_comparison, use_container_width=True)

    st.subheader("High-Risk Customers")
    st.dataframe(high_risk_rows, use_container_width=True)
    st.download_button(
        "Download high-risk table (CSV)",
        data=high_risk_rows.to_csv(index=False).encode("utf-8"),
        file_name="high_risk_customers.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()

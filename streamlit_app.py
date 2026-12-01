import json
import pandas as pd
import streamlit as st

from pathlib import Path


st.set_page_config(
    page_title="Agentic AI Data Scientist",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


BASE_DIR = Path(__file__).resolve().parent

OUTPUTS_DIR = BASE_DIR / "outputs"

BANKING_RUNS_DIR = OUTPUTS_DIR / "banking_runs"


SEGMENT_REPORTS = {
    "Geography": (
        "geography_analysis",
        "Geography"
    ),

    "Age Group": (
        "age_group_analysis",
        "AgeGroup"
    ),

    "Gender": (
        "gender_analysis",
        "Gender"
    ),

    "Account Balance": (
        "balance_group_analysis",
        "BalanceGroup"
    ),

    "Credit Score": (
        "credit_score_analysis",
        "CreditScoreGroup"
    ),

    "Customer Tenure": (
        "tenure_analysis",
        "Tenure"
    ),

    "Number of Products": (
        "product_analysis",
        "NumOfProducts"
    ),

    "Membership Status": (
        "membership_analysis",
        "MembershipStatus"
    ),

    "Credit Card Ownership": (
        "credit_card_analysis",
        "CreditCardStatus"
    )
}


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def read_csv(path):

    return pd.read_csv(path)


def find_completed_runs():

    runs = []

    if not BANKING_RUNS_DIR.exists():

        return runs

    for run_dir in BANKING_RUNS_DIR.iterdir():

        if not run_dir.is_dir():
            continue

        summary_path = (
            run_dir / "workflow_summary.json"
        )

        if not summary_path.is_file():
            continue

        try:

            summary = read_json(summary_path)

        except (OSError, ValueError):

            st.sidebar.warning(
                f"Unreadable run: {run_dir.name}"
            )

            continue

        if summary.get("status") == "completed":

            runs.append((
                run_dir,
                summary
            ))

    runs.sort(
        key=lambda item: item[1].get(
            "completed_at", ""
        ),
        reverse=True
    )

    return runs


def download_dataframe(
    df,
    filename,
    key
):

    st.download_button(
        label="Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key
    )


def show_home():

    st.title("Agentic AI Data Scientist")

    st.subheader(
        "Automated Machine Learning and "
        "Business Intelligence Platform"
    )

    st.markdown(
        """
        This platform combines machine learning,
        autonomous optimization decisions,
        explainable AI and business intelligence.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Machine Learning")

        st.write(
            "Binary classification, multiclass "
            "classification, regression and clustering."
        )

    with col2:

        st.subheader("Agentic AI")

        st.write(
            "LangGraph-based iterative model "
            "optimization and automated decision-making."
        )

    with col3:

        st.subheader("Business Intelligence")

        st.write(
            "Banking KPIs, customer risk analysis, "
            "segmentation and SQL analytics."
        )

    st.divider()

    st.subheader("Platform Capabilities")

    capabilities = pd.DataFrame({
        "Feature": [
            "CSV, Excel and MySQL ingestion",
            "Automated data validation",
            "Feature engineering",
            "Model optimization",
            "SHAP explainability",
            "Automated ML reporting",
            "Banking intelligence",
            "Interactive banking dashboard"
        ],

        "Status": [
            "Backend implemented",
            "Backend implemented",
            "Backend implemented",
            "Backend implemented",
            "Backend implemented",
            "Backend implemented",
            "Backend verified",
            "Available"
        ]
    })

    st.dataframe(
        capabilities,
        hide_index=True
    )

    st.info(
        "Select Banking Intelligence from the sidebar "
        "to explore a completed banking workflow."
    )

    st.caption(
        "Additional ML training and prediction "
        "interfaces will be integrated next."
    )


def show_banking_overview(run_dir, summary):

    kpis = read_json(
        run_dir
        / "banking_analytics"
        / "banking_kpis.json"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{kpis['total_customers']:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{kpis['churned_customers']:,}"
    )

    col3.metric(
        "Churn Rate",
        f"{kpis['churn_rate']:.2f}%"
    )

    col4.metric(
        "Retention Rate",
        f"{kpis['retention_rate']:.2f}%"
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Active Customers",
        f"{kpis['active_customers']:,}"
    )

    col6.metric(
        "Business Insights",
        summary["total_business_insights"]
    )

    col7.metric(
        "High Risk (Demo)",
        summary["high_risk_customers"]
    )

    col8.metric(
        "Customer Clusters",
        summary["number_of_clusters"]
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.image(
            str(
                run_dir
                / "banking_visualizations"
                / "customer_retention.png"
            )
        )

    with right:

        st.image(
            str(
                run_dir
                / "banking_visualizations"
                / "geography_analysis.png"
            )
        )

    st.subheader("Financial Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Recorded Balance",
        f"{kpis['total_account_balance']:,.2f}"
    )

    col2.metric(
        "Churned Customer Balance",
        f"{kpis['churned_customer_balance']:,.2f}"
    )

    st.caption(
        "Recorded balances associated with churned "
        "customers are not confirmed financial losses."
    )

    st.subheader("Workflow Verification")

    verification = summary["verification"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Verified Records",
        verification["verified_customers"]
    )

    col2.metric(
        "Verified SQL KPIs",
        verification["verified_sql_kpis"]
    )

    col3.metric(
        "Verified Charts",
        verification["verified_charts"]
    )


def show_churn_analysis(run_dir):

    st.subheader("Customer Churn Analysis")

    selection = st.selectbox(
        "Select customer segment",
        list(SEGMENT_REPORTS.keys())
    )

    report_name, category = (
        SEGMENT_REPORTS[selection]
    )

    report = read_csv(
        run_dir
        / "banking_analytics"
        / f"{report_name}.csv"
    )

    minimum_size = st.number_input(
        "Minimum customers in a segment",
        min_value=1,
        value=30,
        step=10
    )

    filtered = report.loc[
        report["Total_Customers"] >= minimum_size
    ].copy()

    if filtered.empty:

        st.warning(
            "No segments match the selected filter."
        )

        return

    filtered[category] = (
        filtered[category].astype(str)
    )

    st.bar_chart(
        filtered.set_index(category)["Churn_Rate"]
    )

    st.caption(
        "Chart values represent historical churn percentages."
    )

    st.dataframe(
        filtered,
        hide_index=True
    )

    if selection in ["Gender", "Age Group"]:

        st.warning(
            "Demographic analysis is intended for "
            "fairness and service accessibility reviews."
        )

    download_dataframe(
        filtered,
        f"{report_name}_filtered.csv",
        key="segment_download"
    )


def show_risk_analysis(run_dir):

    st.subheader("Customer Risk Analysis")

    risk_dir = run_dir / "risk_analysis"

    summary = read_json(
        risk_dir / "risk_summary.json"
    )

    if summary.get("historical_demo"):

        st.warning(
            "Historical demonstration only. "
            "These scores are not independently "
            "verified future churn probabilities."
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Scored Customers",
        summary["total_scored_customers"]
    )

    col2.metric(
        "High Risk",
        summary["high_risk_customers"]
    )

    col3.metric(
        "Medium Risk",
        summary["medium_risk_customers"]
    )

    col4.metric(
        "Low Risk",
        summary["low_risk_customers"]
    )

    distribution = read_csv(
        risk_dir / "risk_distribution.csv"
    )

    st.bar_chart(
        distribution.set_index(
            "Risk_Level"
        )["Total_Customers"]
    )

    st.dataframe(
        distribution,
        hide_index=True
    )

    st.write(
        "Medium-risk threshold:",
        summary["medium_risk_threshold"]
    )

    st.write(
        "High-risk threshold:",
        summary["high_risk_threshold"]
    )

    st.subheader("Risk Score Explorer")

    scores = read_csv(
        risk_dir / "customer_risk_scores.csv"
    )

    selected_level = st.selectbox(
        "Select risk category",
        ["All", "High", "Medium", "Low"]
    )

    if selected_level != "All":

        scores = scores.loc[
            scores["Risk_Level"] == selected_level
        ].copy()

    minimum_probability = st.slider(
        "Minimum model score",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05
    )

    scores = scores.loc[
        scores["Churn_Probability"]
        >= minimum_probability
    ].copy()

    public_scores = scores[
        [
            "Risk_Rank",
            "Churn_Probability",
            "Risk_Level"
        ]
    ]

    st.write(
        "Matching records:",
        len(public_scores)
    )

    st.dataframe(
        public_scores.head(100),
        hide_index=True
    )

    st.caption(
        "Showing up to 100 records. Customer "
        "identifiers are omitted from the dashboard."
    )

    download_dataframe(
        public_scores,
        "filtered_risk_scores.csv",
        key="risk_download"
    )


def show_segmentation(run_dir):

    st.subheader("Customer Segmentation")

    segment_dir = (
        run_dir / "customer_segmentation"
    )

    summary = read_json(
        segment_dir / "segmentation_summary.json"
    )

    profiles = read_csv(
        segment_dir / "cluster_profiles.csv"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Customers",
        summary["total_customers"]
    )

    col2.metric(
        "Number of Clusters",
        summary["number_of_clusters"]
    )

    profiles["Cluster_Label"] = (
        "Cluster "
        + profiles["Cluster"].astype(str)
    )

    metric = st.selectbox(
        "Select cluster comparison",
        [
            "Total_Customers",
            "Churn_Rate",
            "Average_Balance",
            "Average_Age",
            "Average_Credit_Score",
            "Average_Products",
            "Active_Member_Rate"
        ]
    )

    st.bar_chart(
        profiles.set_index(
            "Cluster_Label"
        )[metric]
    )

    st.dataframe(
        profiles,
        hide_index=True
    )

    insights = read_json(
        segment_dir / "segment_insights.json"
    )

    for insight in insights:

        with st.expander(
            f"Cluster {insight['cluster']} insights"
        ):

            st.write(insight["category"])

            st.write(
                "Historical churn:",
                f"{insight['churn_rate']}%"
            )

            st.write(
                insight["recommendation"]
            )

    st.caption(
        "Cluster profiles are descriptive. "
        "They do not establish causal relationships."
    )

    download_dataframe(
        profiles,
        "cluster_profiles.csv",
        key="cluster_download"
    )


def show_business_insights(run_dir):

    st.subheader(
        "Business Insights and Recommendations"
    )

    insights_dir = (
        run_dir / "business_insights"
    )

    summary = read_json(
        insights_dir / "business_summary.json"
    )

    st.write(summary["summary"])

    insights = read_csv(
        insights_dir / "business_insights.csv"
    )

    priorities = st.multiselect(
        "Filter investigation priorities",
        options=sorted(
            insights["priority"]
            .dropna()
            .unique()
            .tolist()
        )
    )

    if priorities:

        insights = insights.loc[
            insights["priority"].isin(priorities)
        ]

    st.metric(
        "Matching Insights",
        len(insights)
    )

    for _, insight in insights.iterrows():

        with st.expander(
            f"{insight['segment']} — "
            f"{insight['priority']}"
        ):

            st.write(
                "Analysis:",
                insight["analysis"]
            )

            st.write(
                insight["finding"]
            )

            st.write(
                "Recommendation:",
                insight["recommendation"]
            )

            st.caption(
                insight["caution"]
            )

    download_dataframe(
        insights,
        "business_insights_filtered.csv",
        key="insights_download"
    )

    report_path = (
        insights_dir / "business_report.md"
    )

    report = report_path.read_text(
        encoding="utf-8"
    )

    st.download_button(
        "Download Complete Business Report",
        data=report,
        file_name="business_report.md",
        mime="text/markdown"
    )


def show_sql_analytics(run_dir):

    st.subheader("MySQL Business Analytics")

    sql_dir = run_dir / "sql_analytics"

    metadata = read_json(
        sql_dir / "sql_summary.json"
    )

    st.metric(
        "SQL Queries Executed",
        metadata["total_queries"]
    )

    st.success(
        "Showing reports from the completed "
        "and verified MySQL analytics workflow."
    )

    report_name = st.selectbox(
        "Select SQL report",
        metadata["reports"]
    )

    report = read_csv(
        sql_dir / f"{report_name}.csv"
    )

    st.dataframe(
        report,
        hide_index=True
    )

    download_dataframe(
        report,
        f"sql_{report_name}.csv",
        key="sql_download"
    )


def show_reports(run_dir):

    st.subheader("Banking Reports and Visualizations")

    charts_dir = (
        run_dir / "banking_visualizations"
    )

    metadata = read_json(
        charts_dir / "visualization_summary.json"
    )

    st.metric(
        "Available Charts",
        metadata["total_charts"]
    )

    chart_name = st.selectbox(
        "Select a visualization",
        list(metadata["charts"].keys())
    )

    image_path = (
        charts_dir
        / metadata["charts"][chart_name]
    )

    st.image(str(image_path))

    st.download_button(
        "Download Chart",
        data=image_path.read_bytes(),
        file_name=image_path.name,
        mime="image/png"
    )

    st.download_button(
        "Download Workflow Summary",
        data=(
            run_dir / "workflow_summary.json"
        ).read_bytes(),
        file_name="workflow_summary.json",
        mime="application/json"
    )


def show_banking_dashboard():

    st.title("Banking Intelligence Dashboard")

    runs = find_completed_runs()

    if not runs:

        st.warning(
            "No completed banking workflows found."
        )

        st.code(
            "python -m analytics.banking_workflow",
            language="bash"
        )

        return

    run_lookup = {
        run_dir.name: (run_dir, summary)
        for run_dir, summary in runs
    }

    selected_run = st.sidebar.selectbox(
        "Select Completed Banking Run",
        list(run_lookup.keys())
    )

    run_dir, summary = run_lookup[selected_run]

    st.caption(
        f"Run: {selected_run} | "
        "Source: saved verified workflow reports"
    )

    section = st.sidebar.radio(
        "Banking Dashboard",
        [
            "Overview",
            "Churn Analysis",
            "Customer Risk",
            "Customer Segmentation",
            "Business Insights",
            "SQL Analytics",
            "Reports and Charts"
        ]
    )

    if section == "Overview":

        show_banking_overview(run_dir, summary)

    elif section == "Churn Analysis":

        show_churn_analysis(run_dir)

    elif section == "Customer Risk":

        show_risk_analysis(run_dir)

    elif section == "Customer Segmentation":

        show_segmentation(run_dir)

    elif section == "Business Insights":

        show_business_insights(run_dir)

    elif section == "SQL Analytics":

        show_sql_analytics(run_dir)

    elif section == "Reports and Charts":

        show_reports(run_dir)


def main():

    st.sidebar.title("Agentic AI V2")

    st.sidebar.caption(
        "Machine Learning and Business Intelligence"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Data Explorer",
            "Agentic ML",
            "Clustering",
            "Saved Predictions",
            "Model History",
            "Banking Intelligence"
        ]
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Local Development Application"
    )

    try:

        if page == "Home":

            show_home()

        elif page == "Data Explorer":

            from frontend.data_explorer import (
                show_data_explorer
            )

            show_data_explorer()

        elif page == "Agentic ML":

            from frontend.ml_training import (
                show_ml_training
            )

            show_ml_training()

        elif page == "Saved Predictions":

            from frontend.saved_predictions import (
                show_saved_predictions
            )

            show_saved_predictions()

        elif page == "Clustering":

            from frontend.clustering_page import (
                show_clustering_page
            )

            show_clustering_page()

        elif page == "Model History":

            from frontend.model_history import (
                show_model_history
            )

            show_model_history()

        elif page == "Banking Intelligence":

            show_banking_dashboard()

    except (
        OSError,
        KeyError,
        ValueError,
        TypeError
    ) as error:

        st.error(
            f"Unable to load report: {error}"
        )

        st.info(
            "Verify that the selected workflow "
            "contains all required report files."
        )


if __name__ == "__main__":

    main()
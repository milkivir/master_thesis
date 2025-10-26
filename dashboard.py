import dash
from dash import Dash, html, dcc, Input, Output
import dash_bootstrap_components as dbc
import pandas as pd
from sqlalchemy import create_engine
import plotly.express as px
import webbrowser
import numpy as np

DB_PATH = r"D:/US/mgr/praca mgr/db/mgr.db"
engine = create_engine(f"sqlite:///{DB_PATH}")

cv_results = pd.read_sql("SELECT * FROM cv_results", engine)

def detect_family(name):
    n = name.lower()
    if "breast" in n or "bc_" in n:
        return "breast"
    elif "lympho" in n or "ly_" in n:
        return "lympho"
    else:
        return "other"

cv_results["family"] = cv_results["object_name"].apply(detect_family)

for col in [c for c in cv_results.columns if "_mean" in c]:
    cv_results[col] = (
        cv_results[col]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace(["None", "nan", "NaN", ""], np.nan)
    )

    cv_results[col] = pd.to_numeric(cv_results[col], errors="coerce")
    if cv_results[col].max() > 1:
        cv_results[col] = cv_results[col]

metrics = [
    "accuracy_mean", "precision_macro_mean", "recall_macro_mean",
    "f1_macro_mean", "balanced_accuracy_mean"
]


app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Classification models results"


app.layout = dbc.Container([
    html.H2("Dashboard – Comparision of removing incosistency methods", className="mt-3 mb-4 text-center"),

    dbc.Row([
        dbc.Col([
            html.Label("Choose metric:"),
            dcc.Dropdown(
                id="metric-dropdown",
                options=[{"label": m, "value": m} for m in metrics],
                value="accuracy_mean",
                clearable=False
            )
        ], width=4),

        dbc.Col([
            html.Label("Dataset family:"),
            dcc.Dropdown(
                id="family-dropdown",
                options=[
                    {"label": "All", "value": "all"},
                    {"label": "Breast Cancer", "value": "breast"},
                    {"label": "Lymphography", "value": "lympho"},
                ],
                value="all",
                clearable=False
            )
        ], width=4),

        dbc.Col([
            html.Label("Model:"),
            dcc.Dropdown(
                id="model-dropdown",
                options=[
                    {"label": "All (RF i MLP)", "value": "all"},
                    {"label": "Only Random Forest", "value": "RF"},
                    {"label": "Only MLP", "value": "MLP"},
                ],
                value="all",
                clearable=False
            )
        ], width=4),
    ], className="mb-4"),

    html.Div(id="plots-container"),

    html.Hr(),
    html.Div(id="dashboard-link", className="text-center text-muted mb-4")
], fluid=True)

@app.callback(
    Output("plots-container", "children"),
    Output("dashboard-link", "children"),
    Input("metric-dropdown", "value"),
    Input("family-dropdown", "value"),
    Input("model-dropdown", "value")
)
def update_dashboard(metric, family, model_type):
    try:
        df = cv_results.copy()

        if family != "all":
            df = df[df["family"] == family]
        if model_type != "all":
            df = df[df["model_type"] == model_type]

        ranges = {
            "RAW": [2, 3],
            "INCONSISTENT": list(range(4, 10)),
            "M1": list(range(10, 16)),
            "M2": list(range(16, 22)),
            "M3": list(range(22, 28)),
        }

        plots = []

        for fam in ["breast", "lympho"]:
            if family != "all" and fam != family:
                continue

            fam_df = df[df["family"] == fam]
            if fam_df.empty:
                continue

            levels = [20, 25, 30]
            for lvl in levels:
                stage_data = []

                for stage, ids in ranges.items():
                    stage_df = fam_df[fam_df["dataset_id"].isin(ids)]

                    if stage == "RAW":
                        if fam == "breast":
                            stage_lvl = stage_df[stage_df["object_name"].str.contains("breast_cancer_encoded", case=False)]
                        elif fam == "lympho":
                            stage_lvl = stage_df[stage_df["object_name"].str.contains("lymphography", case=False)]
                        else:
                            stage_lvl = stage_df
                    else:
                        stage_lvl = stage_df[stage_df["object_name"].str.contains(str(lvl))]

                    if stage_lvl.empty:
                        continue

                    for _, row in stage_lvl.iterrows():
                        stage_data.append({
                            "Stage": stage,
                            "Model": row["model_type"],
                            "Metric": row[metric]
                        })

                if not stage_data:
                    continue

                plot_df = pd.DataFrame(stage_data)
                plot_df["Stage"] = pd.Categorical(
                    plot_df["Stage"],
                    ["RAW", "INCONSISTENT", "M1", "M2", "M3"]
                )
                plot_df.sort_values(["Stage", "Model"], inplace=True)
                plot_df["x_label"] = plot_df["Stage"].astype(str) + " - " + plot_df["Model"].astype(str)

                fig = px.bar(
                    plot_df,
                    x="x_label",
                    y="Metric",
                    color="Model",
                    text=plot_df["Metric"].apply(lambda x: f"{x*100:.1f}%"),
                    title=f"{'Breast Cancer' if fam=='breast' else 'Lymphography'} ({lvl}%)",
                    color_discrete_sequence=px.colors.qualitative.Set2
                )

                fig.update_traces(
                    textposition="outside",
                    textfont_size=11,
                    cliponaxis=False
                )
                fig.update_layout(
                    yaxis=dict(title=metric, tickformat=".0%", range=[0, 1]),
                    xaxis_title=None,
                    height=350,
                    margin=dict(t=60, b=60),
                    showlegend=True
                )

                plots.append(
                    html.Div([
                        html.H5(fig.layout.title.text, className="mt-4 text-center"),
                        dcc.Graph(figure=fig)
                    ])
                )

        if not plots:
            plots = [html.P("No data for chosen filters.", className="text-muted text-center")]

        link_html = html.A("Open dashboard in browser", href="http://127.0.0.1:8050", target="_blank")
        return plots, link_html

    except Exception as e:
        err_msg = html.Pre(f"Callback error:\n{str(e)}", style={"color": "red", "whiteSpace": "pre-wrap"})
        return [err_msg], None


if __name__ == "__main__":
    port = 8050
    url = f"http://127.0.0.1:{port}"
    print(f"\nDashboard is running: {url}\n")
    webbrowser.open(url)
    app.run(debug=True, port=port)

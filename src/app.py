import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "Sesiune Fizica Luni", "telecomunicatii.csv")

st.set_page_config(page_title="EDA – Telecomunicatii", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["payment_delay"] = df["payment_delay"].map({"yes": 1, "no": 0})
    df["international_plan"] = df["international_plan"].map({"yes": 1, "no": 0})
    df["voice_mail_plan"] = df["voice_mail_plan"].map({"yes": 1, "no": 0})
    return df

df = load_data()

NUMERIC_COLS = [
    "account_length", "number_vmail_messages",
    "total_day_minutes", "total_day_calls", "total_day_charge",
    "total_eve_minutes", "total_eve_calls", "total_eve_charge",
    "total_night_minutes", "total_night_calls", "total_night_charge",
    "total_intl_minutes", "total_intl_calls", "total_intl_charge",
    "number_customer_service_calls",
]
BINARY_COLS = ["international_plan", "voice_mail_plan"]
CAT_COLS = ["state", "area_code"]

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("Navigare")
section = st.sidebar.radio(
    "Sectiune",
    ["Prezentare generala", "Distributia targetului", "Outlieri", "Distributii numerice", "Corelatie", "Analiza categorica"],
)

st.title("Analiza Exploratorie – Risc de Plata (Telecomunicatii)")

# ═══════════════════════════════════════════════════════════════════════════
if section == "Prezentare generala":
    st.header("Prezentare generala a datelor")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Randuri", df.shape[0])
    col2.metric("Coloane", df.shape[1])
    col3.metric("Valori lipsa", int(df.isnull().sum().sum()))
    col4.metric("% payment_delay=yes", f"{df['payment_delay'].mean()*100:.1f}%")

    st.subheader("Primele randuri")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Tipuri si valori lipsa")
    info = pd.DataFrame({
        "Tip": df.dtypes.astype(str),
        "Valori lipsa": df.isnull().sum(),
        "% lipsa": (df.isnull().sum() / len(df) * 100).round(2),
        "Valori unice": df.nunique(),
    })
    st.dataframe(info, use_container_width=True)

    st.subheader("Statistici descriptive (coloane numerice)")
    st.dataframe(df[NUMERIC_COLS].describe().T.round(3), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
elif section == "Distributia targetului":
    st.header("Distributia variabilei tinta: payment_delay")

    counts = df["payment_delay"].value_counts().rename({1: "yes (risc)", 0: "no (ok)"})

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(
            values=counts.values,
            names=counts.index,
            color_discrete_sequence=["#EF553B", "#636EFA"],
            title="Proportie payment_delay",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            x=counts.index,
            y=counts.values,
            color=counts.index,
            color_discrete_sequence=["#EF553B", "#636EFA"],
            labels={"x": "payment_delay", "y": "Numar clienti"},
            title="Numar clienti per clasa",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.info(f"Dataset dezechilibrat: {counts['yes (risc)']:,} cazuri pozitive ({counts['yes (risc)']/len(df)*100:.1f}%) vs {counts['no (ok)']:,} negative.")


# ═══════════════════════════════════════════════════════════════════════════
elif section == "Outlieri":
    st.header("Detectie Outlieri (metoda IQR)")

    def iqr_outliers(series):
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
        return mask, lower, upper

    summary = []
    for col in NUMERIC_COLS:
        mask, low, up = iqr_outliers(df[col])
        summary.append({
            "Coloana": col,
            "Nr outlieri": int(mask.sum()),
            "% outlieri": round(mask.sum() / len(df) * 100, 2),
            "Limita inferioara": round(low, 3),
            "Limita superioara": round(up, 3),
            "Min efectiv": round(df[col].min(), 3),
            "Max efectiv": round(df[col].max(), 3),
        })
    summary_df = pd.DataFrame(summary).sort_values("Nr outlieri", ascending=False)
    st.dataframe(summary_df, use_container_width=True)

    st.subheader("Boxplot per coloana")
    selected = st.selectbox("Alege coloana", NUMERIC_COLS)
    fig = px.box(
        df,
        y=selected,
        color=df["payment_delay"].map({1: "yes", 0: "no"}),
        color_discrete_map={"yes": "#EF553B", "no": "#636EFA"},
        points="outliers",
        labels={"color": "payment_delay"},
        title=f"Boxplot: {selected} (by payment_delay)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Boxplot – toate coloanele numerice")
    fig = make_subplots(rows=3, cols=5, subplot_titles=NUMERIC_COLS)
    for i, col in enumerate(NUMERIC_COLS):
        r, c = divmod(i, 5)
        fig.add_trace(go.Box(y=df[col], name=col, showlegend=False, marker_color="#636EFA"), row=r+1, col=c+1)
    fig.update_layout(height=600, title_text="Boxplots – toate coloanele numerice")
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
elif section == "Distributii numerice":
    st.header("Distributii coloane numerice")

    col_sel = st.selectbox("Alege coloana", NUMERIC_COLS)
    bins = st.slider("Numar bins", 10, 80, 30)

    fig = px.histogram(
        df,
        x=col_sel,
        color=df["payment_delay"].map({1: "yes", 0: "no"}),
        color_discrete_map={"yes": "#EF553B", "no": "#636EFA"},
        barmode="overlay",
        nbins=bins,
        opacity=0.7,
        labels={"color": "payment_delay"},
        title=f"Distributie: {col_sel}",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Histograme – toate coloanele")
    fig = make_subplots(rows=3, cols=5, subplot_titles=NUMERIC_COLS)
    for i, col in enumerate(NUMERIC_COLS):
        r, c = divmod(i, 5)
        for label, color in [(0, "#636EFA"), (1, "#EF553B")]:
            sub = df[df["payment_delay"] == label][col]
            fig.add_trace(go.Histogram(x=sub, name=str(label), showlegend=(i == 0), opacity=0.7,
                                       marker_color=color, nbinsx=25), row=r+1, col=c+1)
    fig.update_layout(height=600, barmode="overlay", title_text="Distributii – toate coloanele numerice")
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
elif section == "Corelatie":
    st.header("Matricea de Corelatie")

    num_df = df[NUMERIC_COLS + BINARY_COLS + ["payment_delay"]]
    corr = num_df.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Heatmap corelatie Pearson",
        aspect="auto",
    )
    fig.update_layout(height=700)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Corelatie cu payment_delay (ranking)")
    corr_target = corr["payment_delay"].drop("payment_delay").sort_values(key=abs, ascending=False)
    fig2 = px.bar(
        x=corr_target.values,
        y=corr_target.index,
        orientation="h",
        color=corr_target.values,
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        labels={"x": "Corelatie", "y": "Feature"},
        title="Corelatie features cu payment_delay",
    )
    st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
elif section == "Analiza categorica":
    st.header("Analiza coloane categorice")

    st.subheader("Rata de risc per state (top 20)")
    state_risk = df.groupby("state")["payment_delay"].agg(["mean", "count"]).reset_index()
    state_risk.columns = ["state", "rata_risc", "nr_clienti"]
    state_risk = state_risk.sort_values("rata_risc", ascending=False).head(20)
    fig = px.bar(
        state_risk, x="state", y="rata_risc",
        color="rata_risc", color_continuous_scale="Reds",
        text=state_risk["nr_clienti"].apply(lambda x: f"n={x}"),
        title="Top 20 state cu cea mai mare rata de risc",
        labels={"rata_risc": "Rata risc (% yes)"},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("International plan vs payment_delay")
    fig = px.histogram(
        df,
        x=df["international_plan"].map({1: "yes", 0: "no"}),
        color=df["payment_delay"].map({1: "yes", 0: "no"}),
        barmode="group",
        color_discrete_map={"yes": "#EF553B", "no": "#636EFA"},
        labels={"x": "international_plan", "color": "payment_delay"},
        title="International plan vs payment_delay",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Voice mail plan vs payment_delay")
    fig = px.histogram(
        df,
        x=df["voice_mail_plan"].map({1: "yes", 0: "no"}),
        color=df["payment_delay"].map({1: "yes", 0: "no"}),
        barmode="group",
        color_discrete_map={"yes": "#EF553B", "no": "#636EFA"},
        labels={"x": "voice_mail_plan", "color": "payment_delay"},
        title="Voice mail plan vs payment_delay",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Area code vs rata risc")
    ac_risk = df.groupby("area_code")["payment_delay"].agg(["mean", "count"]).reset_index()
    ac_risk.columns = ["area_code", "rata_risc", "nr_clienti"]
    fig = px.bar(
        ac_risk, x="area_code", y="rata_risc",
        color="rata_risc", color_continuous_scale="Reds",
        title="Rata de risc per area code",
    )
    st.plotly_chart(fig, use_container_width=True)

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Breast Cancer | Clinical Data Explorer", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
DATA_PATH = Path(__file__).with_name("Breast_Cancer.csv")
PALETTE = {"Alive": "#16A78A", "Dead": "#E66B78"}
NUMERIC = ["Age", "Tumor Size", "Regional Node Examined", "Reginol Node Positive", "Survival Months"]

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#102d3b;--navy2:#173f50;--teal:#137f83;--turquoise:#35c5b2;--ink:#18313b;--muted:#69818a;--line:#e3ecef;--surface:#fff;--alive:#16a78a;--dead:#e66b78}
.stApp{background:linear-gradient(180deg,#f2f7f8 0,#f7fafb 260px,#f6f9fa 100%);color:var(--ink);font-family:'DM Sans',sans-serif}.block-container{padding:1.5rem 2rem 2rem;max-width:1560px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#102d3b 0%,#123b49 55%,#155560 100%);border-right:1px solid #ffffff12;color:#f3fbfc}[data-testid="stSidebar"] *{color:#f3fbfc!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:7px 9px;border-radius:10px;transition:background .2s ease,transform .2s ease}[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff12;transform:translateX(2px)}[data-testid="stSidebar"] hr{border-color:#ffffff24}
h1,h2,h3,h4{font-family:'Manrope',sans-serif;color:var(--ink);letter-spacing:-.025em}h2{margin-top:.35rem!important;margin-bottom:.9rem!important}h3{margin-top:.4rem!important}
.hero{position:relative;overflow:hidden;padding:32px 36px;border-radius:24px;background:linear-gradient(115deg,#102f42 0%,#145c68 57%,#15978d 100%);color:white;margin:0 0 24px;box-shadow:0 15px 38px #123b4b24}.hero:after{content:'';position:absolute;width:280px;height:280px;right:-50px;top:-150px;border:1px solid #ffffff24;border-radius:50%;box-shadow:0 0 0 28px #ffffff08,0 0 0 58px #ffffff06}.hero h1{position:relative;color:white;font-size:clamp(27px,3vw,38px);margin:5px 0 7px;line-height:1.15}.hero p{position:relative;color:#d8eeee;margin:0;font-size:15px;max-width:780px}.eyebrow{position:relative;font-size:10px;letter-spacing:2.2px;text-transform:uppercase;color:#8fe6d7;font-weight:700}
.kpi{height:100%;background:linear-gradient(145deg,#fff,#fbfefe);border:1px solid #e3ecef;border-radius:18px;padding:17px 18px;min-height:125px;box-shadow:0 5px 18px #183b4b0b;transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease}.kpi:hover{transform:translateY(-4px);box-shadow:0 12px 26px #183b4b18;border-color:#b9dcd8}.kpi-top{display:flex;align-items:center;justify-content:space-between;gap:8px}.kpi-icon{display:grid;place-items:center;width:34px;height:34px;border-radius:11px;background:#e5f5f2;color:#137f83;font-size:17px}.kpi-icon.alive{background:#e2f5ef;color:#128b72}.kpi-icon.dead{background:#fff0f1;color:#d75b6a}.kpi-label{font-size:11px;color:#67808a;font-weight:700;letter-spacing:.025em}.kpi-value{font-family:'Manrope',sans-serif;font-size:25px;font-weight:800;color:var(--ink);margin-top:8px;line-height:1.15}.kpi-note{font-size:11px;color:#8ba0a7;margin-top:4px}.insight{background:white;border:1px solid var(--line);border-left:4px solid #24a58f;border-radius:13px;padding:16px 18px;margin:10px 0;color:#38535d;box-shadow:0 3px 12px #183b4b08}.small-note{color:#6c858d;font-size:12px}
[data-testid="stMetric"]{background:white;border:1px solid var(--line);border-radius:15px;padding:14px 18px;box-shadow:0 4px 14px #183b4b08}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #e5edef;border-radius:17px;padding:7px 8px 2px;box-shadow:0 4px 16px #183b4b07;transition:box-shadow .2s ease}[data-testid="stPlotlyChart"]:hover{box-shadow:0 9px 24px #183b4b11}
[data-testid="stTextInput"] input,[data-testid="stMultiSelect"] [data-baseweb="select"],[data-testid="stSelectbox"] [data-baseweb="select"]{border-radius:11px!important}[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border-radius:11px;border:1px solid #cfe1e3;transition:all .2s ease}[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover{border-color:#15978d;color:#116e70;transform:translateY(-1px)}
.section-kicker{color:#188c87;font-size:10px;font-weight:700;letter-spacing:1.7px;text-transform:uppercase;margin:0 0 4px}.footer{border-top:1px solid #dfe9ec;margin-top:34px;padding:16px 4px 0;color:#738991;font-size:11px;display:flex;justify-content:space-between;gap:12px}
@media(max-width:900px){.block-container{padding:1rem 1rem 1.5rem}.hero{padding:25px 23px;border-radius:19px}.kpi{min-height:112px;padding:14px}.kpi-value{font-size:22px}}
@media(max-width:560px){.hero{padding:23px 19px}.hero p{font-size:13px}.kpi-label{font-size:10px}.kpi-icon{width:29px;height:29px}.footer{display:block;line-height:1.7}}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA_PATH.exists(): raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    data.columns = [c.strip() for c in data.columns]
    for col in ["Age", "Tumor Size", "Regional Node Examined", "Reginol Node Positive", "Survival Months"]:
        if col in data: data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in data.select_dtypes(include="object"): data[col] = data[col].astype("string").str.strip()
    return data

try: df = load_data()
except Exception as exc:
    st.error(f"Could not load Breast_Cancer.csv: {exc}"); st.stop()
required = {"Age", "Tumor Size", "Survival Months", "Status"}
if not required.issubset(df.columns): st.error("CSV is missing required columns: " + ", ".join(sorted(required-set(df.columns)))); st.stop()

with st.sidebar:
    st.markdown("### ✦ SEER Explorer")
    st.caption("Breast cancer cohort analytics")
    st.markdown("---")
    section_icons = {"Overview":"\u2302", "Patient Demographics":"\u2659", "Tumor Analysis":"\u25c8", "Survival Analysis":"\u2661", "Multivariate Analysis":"\u2318", "Correlation Analysis":"\u25a6", "Data Explorer":"\u2315", "Key Insights & Recommendations":"\u2726"}
    section = st.radio("DASHBOARD", list(section_icons), format_func=lambda item: f"{section_icons[item]}  {item}", label_visibility="visible")
    st.markdown("---")
    st.markdown("#### Cohort filters")
    if st.button("↺ Reset filters", use_container_width=True):
        for key in list(st.session_state):
            if key.startswith("filter_"): del st.session_state[key]
        st.rerun()
    age_lo, age_hi = int(df.Age.min()), int(df.Age.max())
    age_range = st.slider("Age range", age_lo, age_hi, (age_lo, age_hi), key="filter_age")
    def multi(label, col):
        vals = sorted(df[col].dropna().astype(str).unique()) if col in df else []
        return st.multiselect(label, vals, default=vals, key="filter_"+col)
    selections = {c: multi(label,c) for label,c in [("Patient status","Status"),("Race","Race"),("Marital status","Marital Status"),("Tumor stage","T Stage"),("Estrogen status","Estrogen Status"),("Progesterone status","Progesterone Status")] if c in df}
    st.caption(f"Source: {DATA_PATH.name} · {len(df):,} rows")

filtered = df[df.Age.between(*age_range)].copy()
for col, vals in selections.items():
    if vals: filtered = filtered[filtered[col].astype(str).isin(vals)]

def card(label, value, note):
    icons = {"Total Patients":"\u2659", "Average Patient Age":"\u25f7", "Average Tumor Size":"\u25c8", "Average Survival Months":"\u231b", "Alive Patients":"\u2665", "Dead Patients":"\uff0b"}
    icon = icons.get(label, "\u2022")
    tone = "alive" if label == "Alive Patients" else "dead" if label == "Dead Patients" else ""
    st.markdown(f'<div class="kpi"><div class="kpi-top"><div class="kpi-label">{label}</div><div class="kpi-icon {tone}">{icon}</div></div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)
def figure(fig, height=380):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=18,r=18,t=58,b=20), font=dict(family="DM Sans",color="#38535d",size=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", legend_title_text="", title_font=dict(family="Manrope",size=15,color="#18313b"), hoverlabel=dict(bgcolor="#102d3b",font_color="white",font_family="DM Sans",bordercolor="#102d3b"), legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1,bgcolor="rgba(255,255,255,0)"))
    fig.update_xaxes(showgrid=False,zeroline=False,linecolor="#dce7e9",ticks="outside",tickcolor="#dce7e9")
    fig.update_yaxes(showgrid=True,gridcolor="#edf2f3",zeroline=False,linecolor="#dce7e9",ticks="outside",tickcolor="#dce7e9")
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})
def status_color(): return PALETTE

st.markdown('<div class="hero"><div class="eyebrow">Clinical cohort intelligence</div><h1>Breast Cancer Data Analysis</h1><p>Explore patient demographics, tumor characteristics and recorded survival outcomes across the filtered cohort.</p></div>', unsafe_allow_html=True)
n=len(filtered)
if n:
    alive=int((filtered.Status=="Alive").sum()); dead=int((filtered.Status=="Dead").sum())
else: alive=dead=0
cols=st.columns(6)
metrics=[("Total Patients",f"{n:,}","records in current cohort"),("Average Patient Age",f"{filtered.Age.mean():.1f}" if n else "—","years"),("Average Tumor Size",f"{filtered['Tumor Size'].mean():.1f}" if n else "—","dataset measurement units"),("Average Survival Months",f"{filtered['Survival Months'].mean():.1f}" if n else "—","recorded months"),("Alive Patients",f"{alive:,}",f"{alive/n:.1%} of cohort" if n else "no records"),("Dead Patients",f"{dead:,}",f"{dead/n:.1%} of cohort" if n else "no records")]
for col,(label,val,note) in zip(cols,metrics):
    with col: card(label,val,note)
if not n: st.warning("No records match the selected filters. Use the sidebar to widen the cohort.")

st.markdown("")
if section == "Overview":
    st.subheader("Cohort overview")
    a,b=st.columns(2)
    with a: figure(px.histogram(filtered,x="Age",nbins=18,color_discrete_sequence=["#399f9a"],title="Age distribution",labels={"Age":"Age (years)","count":"Patients"}))
    with b: figure(px.histogram(filtered,x="Tumor Size",nbins=20,color_discrete_sequence=["#e6a15c"],title="Tumor size distribution",labels={"Tumor Size":"Tumor size","count":"Patients"}))
    a,b=st.columns(2)
    with a: figure(px.histogram(filtered,x="Status",color="Status",color_discrete_map=status_color(),title="Patient status distribution",labels={"Status":"Recorded status","count":"Patients"}))
    with b: figure(px.scatter(filtered,x="Age",y="Tumor Size",color="Status",color_discrete_map=status_color(),hover_data=[c for c in ["Race","T Stage","Survival Months"] if c in filtered],title="Age vs tumor size",labels={"Age":"Age (years)","Tumor Size":"Tumor size"}))
elif section == "Patient Demographics":
    st.subheader("Patient demographics")
    f=filtered.copy(); f["Age group"]=pd.cut(f.Age,[0,39,49,59,69,79,120],labels=["≤39","40–49","50–59","60–69","70–79","80+"])
    for col,title in [("Age group","Patients by age group"),("Race","Patients by race"),("Marital Status","Patients by marital status")]:
        if col in f: figure(px.histogram(f,x=col,color="Status" if "Status" in f else None,barmode="group",color_discrete_map=status_color(),title=title,labels={col:col,"count":"Patients"}),330)
elif section == "Tumor Analysis":
    st.subheader("Tumor characteristics")
    a,b=st.columns(2)
    if "T Stage" in filtered:
        with a: figure(px.histogram(filtered,x="T Stage",color="Status",barmode="group",color_discrete_map=status_color(),title="Tumor stage distribution",labels={"T Stage":"Tumor stage","count":"Patients"}))
    with b: figure(px.box(filtered,x="Status",y="Tumor Size",color="Status",color_discrete_map=status_color(),points="outliers",title="Tumor size across status groups",labels={"Status":"Recorded status","Tumor Size":"Tumor size"}))
    a,b=st.columns(2)
    for col,title in [("Estrogen Status","Estrogen status"),("Progesterone Status","Progesterone status")]:
        if col in filtered:
            target=a if col.startswith("Estrogen") else b
            with target: figure(px.histogram(filtered,x=col,color="Status",barmode="group",color_discrete_map=status_color(),title=title,labels={col:"Status","count":"Patients"}),320)
    if {"Regional Node Examined","Reginol Node Positive"}.issubset(filtered.columns):
        figure(px.scatter(filtered,x="Regional Node Examined",y="Reginol Node Positive",color="Status",color_discrete_map=status_color(),hover_data=["Age","Tumor Size"],title="Nodes examined vs positive nodes",labels={"Regional Node Examined":"Regional nodes examined","Reginol Node Positive":"Regional nodes positive"}))
elif section == "Survival Analysis":
    st.subheader("Recorded survival")
    a,b=st.columns(2)
    with a: figure(px.box(filtered,x="Status",y="Survival Months",color="Status",color_discrete_map=status_color(),points="all",title="Survival months by recorded status",labels={"Status":"Recorded status","Survival Months":"Survival (months)"}))
    with b: figure(px.scatter(filtered,x="Tumor Size",y="Survival Months",color="Status",color_discrete_map=status_color(),hover_data=["Age","T Stage"] if "T Stage" in filtered else ["Age"],title="Tumor size vs recorded survival",labels={"Tumor Size":"Tumor size","Survival Months":"Survival (months)"}))
    if n and filtered.groupby("Status",observed=True)["Survival Months"].median().size:
        med=filtered.groupby("Status",observed=True)["Survival Months"].median().to_dict()
        st.markdown('<div class="small-note">Survival duration is descriptive in this dataset. Status groups should not be interpreted as causal comparisons.</div>',unsafe_allow_html=True)
elif section == "Multivariate Analysis":
    st.subheader("Multivariate relationships")
    a,b=st.columns(2)
    with a: figure(px.scatter(filtered,x="Age",y="Tumor Size",color="Status",color_discrete_map=status_color(),hover_data=[c for c in ["Race","T Stage","Survival Months"] if c in filtered],title="Age vs tumor size by status",labels={"Age":"Age (years)","Tumor Size":"Tumor size"}))
    with b: figure(px.scatter(filtered,x="Tumor Size",y="Survival Months",color="Status",color_discrete_map=status_color(),hover_data=["Age"],title="Tumor size vs survival by status",labels={"Tumor Size":"Tumor size","Survival Months":"Survival (months)"}))
elif section == "Correlation Analysis":
    st.subheader("Numeric correlation")
    nums=[c for c in NUMERIC if c in filtered and filtered[c].nunique(dropna=True)>1]
    if len(nums)>1:
        corr=filtered[nums].corr(); fig=px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",aspect="auto",title="Pearson correlation heatmap",labels=dict(color="Correlation")); figure(fig,500)
        st.caption("Pearson correlation describes linear association, not causation. Correlations use the currently filtered complete pairs.")
    else: st.info("At least two varying numeric fields are needed for a correlation heatmap.")
elif section == "Data Explorer":
    st.subheader("Interactive data explorer")
    q=st.text_input("Search visible row values",placeholder="Search across columns…")
    work=filtered.copy()
    if q:
        mask=work.astype("string").apply(lambda s:s.str.contains(q,case=False,na=False,regex=False)).any(axis=1); work=work[mask]
    chosen=st.multiselect("Choose columns",list(df.columns),default=list(df.columns),key="explorer_columns")
    st.caption(f"Showing {len(work):,} of {len(filtered):,} filtered records")
    st.dataframe(work[chosen],use_container_width=True,height=480,hide_index=True)
    st.download_button("⬇ Download displayed rows (CSV)",work[chosen].to_csv(index=False).encode("utf-8-sig"),file_name="breast_cancer_filtered.csv",mime="text/csv",use_container_width=False)
else:
    st.subheader("Key insights & recommendations")
    st.caption("Statistical observations describe this dataset and are not medical conclusions.")
    if n:
        alive_med=filtered.loc[filtered.Status=="Alive","Survival Months"].median(); dead_med=filtered.loc[filtered.Status=="Dead","Survival Months"].median()
        tumor_corr=filtered[["Tumor Size","Survival Months"]].corr().iloc[0,1] if filtered[["Tumor Size","Survival Months"]].dropna().shape[0]>1 else np.nan
        age_tumor=filtered[["Age","Tumor Size"]].corr().iloc[0,1] if filtered[["Age","Tumor Size"]].dropna().shape[0]>1 else np.nan
        insights=[f"**Cohort size:** {n:,} records match the current filters; average age is {filtered.Age.mean():.1f} years.",f"**Status mix:** Alive {alive:,} ({alive/n:.1%}) · Dead {dead:,} ({dead/n:.1%}) based on recorded status.",f"**Median recorded survival:** Alive {alive_med:.0f} months · Dead {dead_med:.0f} months. This describes groups and does not establish a treatment or prognostic effect.",f"**Tumor size and survival:** Pearson r = {tumor_corr:.3f} for available filtered records." if pd.notna(tumor_corr) else "**Tumor size and survival:** insufficient complete pairs for a correlation.",f"**Age and tumor size:** Pearson r = {age_tumor:.3f} for available filtered records." if pd.notna(age_tumor) else "**Age and tumor size:** insufficient complete pairs for a correlation."]
        for item in insights: st.markdown(f'<div class="insight">{item}</div>',unsafe_allow_html=True)
        recs=["Compare multiple demographic and clinical variables together; most pairwise correlations alone may not capture useful patterns.","Check the Alive/Dead class balance before fitting predictive models and report metrics that account for imbalance.","Explore regional nodes examined alongside positive nodes, and document missingness and cohort selection.","For time-to-event questions, use methods that account for censoring and study design; avoid interpreting raw survival-month differences causally."]
        st.markdown("#### Further analysis recommendations")
        for x in recs: st.markdown(f"- {x}")
    else: st.info("No matching records to summarize. Widen the filters to generate insights.")

st.markdown("<div class='footer'><span>&#10022; &nbsp; SEER Breast Cancer Cohort Explorer</span><span>Data source: Breast_Cancer.csv &middot; Loaded read-only for analysis</span></div>",unsafe_allow_html=True)

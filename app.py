from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
TEAL, GOLD, CLAY, BLUE = '#42666E', '#C5A653', '#AB674C', '#5478A3'
COLORS = {'Elastic Net': TEAL, 'Recursive Elastic Net': TEAL, 'Seasonal Naive': GOLD, 'XGBoost': CLAY, 'XM': BLUE}
st.set_page_config(page_title='Colombia Electricity Demand Forecasting', page_icon='⚡', layout='wide')

@st.cache_data
def load(name):
    path = ROOT / (name + '.csv')
    if not path.exists():
        path = ROOT / 'results' / (name + '.csv')
    return pd.read_csv(path, index_col=0)

def chart(fig):
    fig.update_layout(template='plotly_white', margin=dict(l=15,r=15,t=45,b=15), legend_title_text='', height=330)
    st.plotly_chart(fig, use_container_width=True)

def score_table(scores):
    st.dataframe(scores[['MAE (GWh)', 'RMSE (GWh)', 'WAPE (%)', 'Bias (%)']].round(3), use_container_width=True)

st.caption('INDEPENDENT PROJECT  /  ENERGY ECONOMICS & MACHINE LEARNING')
page = st.sidebar.radio('Navigation', ['Project & Results', 'About Me'])
st.sidebar.caption('Paula Montañez · Economist')

if page == 'Project & Results':
    st.title('Colombia Electricity Demand Forecasting')
    st.write('Can a parsimonious machine learning model improve short-term electricity demand forecasts using historical demand and calendar information?')
    st.caption('Python · Google Colab · Scikit-learn · XGBoost · Statsmodels · Plotly · Streamlit')
    annual = load('annual_demand')
    test = load('test_scores')
    en = test.loc['Elastic Net']
    cols = st.columns(3)
    cols[0].metric('Daily observations', f'{int(annual["count"].sum()):,}')
    cols[1].metric('Daily forecast WAPE', f'{en["WAPE (%)"]:.2f}%')
    cols[2].metric('MAE reduction vs. baseline', f'{en["Forecast Skill (%)"]:.2f}%')
    st.caption('Forecast metrics: one-day-ahead test, January–October 2026.')
    st.header('1. Data & energy market context')
    st.write('Accurate demand forecasts support generation planning and commercial decisions in electricity markets. This study uses daily national electricity demand from XM, covering Colombia’s National Interconnected System (SIN) from January 2020 to October 2026, measured in GWh/day.')
    monthly = load('monthly_demand'); monthly.index = pd.to_datetime(monthly.index)
    chart(px.line(monthly, y='mean', title='Monthly average daily electricity demand', labels={'mean':'GWh/day','Date':'Month'}, color_discrete_sequence=[TEAL]))
    left,right = st.columns(2)
    with left:
        chart(px.bar(annual, y='mean', text_auto='.1f', title='Average daily demand by year', labels={'mean':'GWh/day','Date':'Year'}, color_discrete_sequence=[TEAL]))
        st.caption('2026 includes January–October only.')
    with right:
        days = load('day_type').reindex(['Working Day','Weekend','Public Holiday'])
        chart(px.bar(days,y='mean',text_auto='.1f',title='Demand by type of day',labels={'mean':'GWh/day','DayType':'Day type'},color_discrete_sequence=[TEAL]))
    st.write('Demand shows an upward trend and distinct weekly and holiday patterns. These observations motivate lagged demand, rolling statistics and Colombian calendar features; they do not establish causal effects.')
    st.header('2. Modeling in Python')
    st.markdown('''I used Python in Google Colab to clean the data with Pandas and NumPy, create 14 predictive features, train models and evaluate forecasts on unseen periods.

| Model | Why it was included |
|---|---|
| Seasonal Naive | A transparent benchmark based on the same weekday of the previous week. |
| Elastic Net | Combines L1 and L2 regularization to control complexity and handle correlated predictors. |
| XGBoost | Tests whether nonlinear relationships and interactions improve predictions. |

**Validation design:** expanding-window cross-validation within 2020–2024, validation in 2025, then refitting through December 2025 and testing on January–October 2026 (304 days). Lagged features and rolling statistics use past demand only. The daily evaluation assumes prior-day observations are available.''')
    st.header('3. Results & model selection')
    period = st.radio('Evaluation period', ['Test 2026','Validation 2025'], horizontal=True)
    scores = test if period == 'Test 2026' else load('validation_scores')
    chart(px.bar(scores.rename_axis('Model').reset_index(),x='Model',y='MAE (GWh)',color='Model',color_discrete_map=COLORS,text_auto='.3f',title='Mean absolute error — '+period).update_layout(showlegend=False))
    score_table(scores)
    st.caption('MAE: average absolute error; RMSE: penalizes large errors; WAPE: absolute error relative to total demand; Bias: signed aggregate error (negative = underprediction).')
    st.subheader('Why Elastic Net?')
    st.write('Elastic Net was selected because it generalized better, not because it was the most complex algorithm. In the 2026 test it achieved the lowest MAE, RMSE and WAPE, reducing MAE by 40.26% against Seasonal Naive. XGBoost performed similarly in 2025 but deteriorated in 2026. Rolling demand averages exceeded training maxima, consistent with the extrapolation limitations of tree models, although this does not prove the cause.')
    st.write('The absolute-loss Diebold–Mariano-style test with HAC standard errors supported the daily accuracy advantage over both alternatives (p < 0.001). Holiday MAE fell by 77.08% against the seasonal benchmark.')
    st.header('4. Weekly forecasts & industry benchmark')
    weekly = load('weekly_scores'); xm = load('xm_scores')
    a,b = st.columns(2)
    a.metric('Seven-day recursive WAPE', f'{weekly.loc["Recursive Elastic Net","WAPE (%)"]:.2f}%')
    b.metric('Weekly MAE reduction', f'{weekly.loc["Recursive Elastic Net","Forecast Skill (%)"]:.2f}%')
    st.caption('42 complete weeks, 294 target dates in 2026; fixed model with Sunday forecast origins.')
    score_table(weekly)
    st.subheader('Comparison with XM')
    chart(px.bar(xm.rename_axis('Model').reset_index(),x='Model',y='WAPE (%)',color='Model',color_discrete_map=COLORS,text_auto='.3f',title='External benchmark | October 5–31, 2026').update_layout(showlegend=False))
    score_table(xm)
    st.write('XM achieved the lowest error (1.30% WAPE), followed by Elastic Net (1.69%) and Seasonal Naive (2.66%). This is a preliminary comparison of 27 dates, using an assumed Thursday information cutoff for the independent models; XM publication times and real-time data availability were not verified.')
    with st.expander('Technical references & limitations'):
        st.markdown('''The study excludes weather, macroeconomic and other sectoral predictors. It is retrospective, not a live operational forecast. Statistical inference is asymptotic and exploratory. Only derived summaries are displayed.

- [XM / Sinergox](https://sinergox.xm.com.co/) — data source
- [XM definitive demand forecast](https://www.xm.com.co/corto-plazo/demandas-operativas/pronostico-oficial-de-demanda-definitivo)
- [Hyndman & Athanasopoulos — Forecasting: Principles and Practice](https://otexts.com/fpp3/)
- [Zou & Hastie (2005) — Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x)
- [Chen & Guestrin (2016) — XGBoost](https://doi.org/10.1145/2939672.2939785)
- [Diebold & Mariano (1995) — Comparing Predictive Accuracy](https://doi.org/10.1080/07350015.1995.10524599)''')
else:
    st.title('About me')
    st.subheader('Paula Montañez | Economist')
    st.markdown('''I’m an economist from the National University of Colombia, with professional experience in economic and financial analysis, consulting, energy and business analytics. I’m naturally curious and enjoy understanding what drives markets, exploring data and turning complex questions into useful insights.

I am currently developing my skills in machine learning, building on my background in economics and econometrics. I have also been admitted to the Master’s in Applied Economics at Universidad de los Andes, starting in 2027, with an interest in energy and natural resource economics.

**Why I developed this project**

Having worked on energy transition analysis at Colombia’s Ministry of Mines and Energy, I wanted to explore how machine learning could be applied to a practical challenge in the electricity market: forecasting demand. This independent project allowed me to combine my sector knowledge with Python, statistical learning and model evaluation.

What I found particularly interesting was that the more complex algorithm was not necessarily the better choice. Elastic Net delivered more reliable predictions in the test period, highlighting the importance of understanding the data, questioning assumptions and selecting models based on evidence rather than complexity.

I’m interested in opportunities where I can combine economic reasoning, data analytics and sector knowledge to support investment, strategy and business decisions. I enjoy learning new tools, investigating problems in depth and communicating findings in a way that helps people make better decisions.''')
    st.subheader('Skills applied in this project')
    st.markdown('''| Skill | Practical application |
|---|---|
| Python | Data preparation, feature engineering and reusable forecasting functions |
| Machine learning | Regularized regression, gradient boosting and hyperparameter tuning |
| Econometrics & statistics | Temporal validation, forecast error analysis and HAC-based statistical tests |
| Energy economics | Electricity demand patterns, calendar effects and industry benchmarking |
| Data visualization | Interactive charts with Plotly and deployment with Streamlit |''')
    st.markdown('[Explore the GitHub repository](https://github.com/paulams0240-commits/Colombia-Electricity-Demand-Forecasting)')

st.divider()
st.caption('Independent analysis by Paula Montañez · Data source: XM · Not affiliated with XM')

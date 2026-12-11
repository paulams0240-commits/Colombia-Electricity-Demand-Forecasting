from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import holidays

ROOT = Path(__file__).parent
st.set_page_config(page_title='Colombia Electricity Demand Forecasting', layout='wide', page_icon='⚡')
TEAL, GOLD, CLAY, BLUE = '#42666E', '#C5A653', '#AB674C', '#5478A3'
COLORS = {'Elastic Net': TEAL, 'Recursive Elastic Net': TEAL, 'Seasonal Naive': GOLD, 'XGBoost': CLAY, 'XM': BLUE}
@st.cache_data
def load(name):
    return pd.read_csv(ROOT / 'results' / (name + '.csv'), index_col=0)
def plot(fig):
    fig.update_layout(template='plotly_white', margin=dict(l=20,r=20,t=55,b=20), legend_title_text='')
    st.plotly_chart(fig, use_container_width=True)
def bars(df, metric, title):
    x=df.rename_axis('Model').reset_index()
    plot(px.bar(x,x='Model',y=metric,color='Model',color_discrete_map=COLORS,text_auto='.3f',title=title))
def lines(df,title,y):
    plot(px.line(df,markers=True,title=title,labels={'value':y,'index':'Date'},color_discrete_map=COLORS))
def table(df):
    st.dataframe(df.style.format(precision=3),use_container_width=True)

def forecast(history, days):
    cfg=json.loads((ROOT/'model.json').read_text()); h=history.copy(); out={}
    cal=holidays.country_holidays('CO', years=range(h.index[-1].year,h.index[-1].year+2))
    for _ in range(days):
        d=h.index[-1]+pd.Timedelta(days=1); m=d.month; w=d.dayofweek
        row={'Month_sin':np.sin(2*np.pi*(m-1)/12),'Month_cos':np.cos(2*np.pi*(m-1)/12),'Weekday_sin':np.sin(2*np.pi*w/7),'Weekday_cos':np.cos(2*np.pi*w/7),'IsWeekend':int(w>=5),'IsHoliday':int(d.date() in cal),'RollingMean_7':h.iloc[-7:].mean(),'RollingMean_30':h.iloc[-30:].mean(),'RollingStd_7':h.iloc[-7:].std()}
        row.update({f'Lag_{lag}':h.iloc[-lag] for lag in [1,2,7,14,28]})
        y=cfg['intercept']+sum(cfg['coefficients'][k]*v for k,v in row.items()); h.loc[d]=y; out[d]=y
    return pd.Series(out,name='Elastic Net')

st.caption('INDEPENDENT RESEARCH / ENERGY MARKET INTELLIGENCE')
st.title('Colombia Electricity Demand Forecasting')
st.write('Paula Montañez | Economist · Statistical learning & energy analytics')
st.caption('Historical study: January 2020 – October 2026 · Not a live operational forecast')
page=st.sidebar.radio('Explore the study',['Market overview','Model performance','Forecasting & XM','Research methodology'])
test=load('test_scores'); weekly=load('weekly_scores'); xm=load('xm_scores')
if page=='Market overview':
    a=load('annual_demand'); m=load('monthly_demand'); m.index=pd.to_datetime(m.index)
    cols=st.columns(4); cols[0].metric('Daily observations',f'{int(a["count"].sum()):,}'); cols[1].metric('2026 mean demand',f'{a.iloc[-1]["mean"]:.2f} GWh'); cols[2].metric('Daily forecast WAPE',f'{test.loc["Elastic Net","WAPE (%)"]:.2f}%'); cols[3].metric('Daily MAE reduction',f'{test.loc["Elastic Net","Forecast Skill (%)"]:.2f}%')
    years=st.slider('Historical period',2020,2026,(2020,2026)); subset=m.loc[str(years[0]):str(years[1])]
    plot(px.line(subset,y='mean',markers=True,title='Monthly average daily electricity demand',labels={'mean':'GWh/day','Date':'Month'},color_discrete_sequence=[TEAL]))
    plot(px.bar(a,y='mean',text_auto='.2f',title='Average daily demand by year',labels={'mean':'GWh/day'},color_discrete_sequence=[TEAL])); st.caption('2026 covers January–October only; annual means are not like-for-like growth rates.')
    l,r=st.columns(2)
    with l:
        d=load('weekday'); d.index=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']; plot(px.bar(d,y='Demand_GWh',title='Weekly demand pattern',labels={'Demand_GWh':'GWh/day'},color_discrete_sequence=[TEAL]))
    with r:
        d=load('day_type'); plot(px.bar(d,y='mean',title='Demand by day type',labels={'mean':'GWh/day'},color_discrete_sequence=[GOLD]))
    st.info('Calendar patterns and recent demand provide predictive information. These descriptive relationships are not causal estimates.')
elif page=='Model performance':
    period=st.radio('Evaluation period',['Test 2026','Validation 2025'],horizontal=True); scores=test if period=='Test 2026' else load('validation_scores')
    metric=st.selectbox('Metric',['MAE (GWh)','RMSE (GWh)','WAPE (%)','Bias (%)']); bars(scores,metric,period+' | Model comparison'); table(scores)
    lines(load('monthly_mae'),'Monthly forecast error | 2026','MAE (GWh)')
    plot(px.bar(load('day_performance'),barmode='group',title='Error by day type | 2026',labels={'value':'MAE (GWh)'},color_discrete_map=COLORS))
    st.subheader('Distribution shift'); table(load('distribution_shift')); st.write('Rolling demand averages in 2026 exceeded training maxima. This is consistent with limited tree extrapolation, not proof of its sole cause.')
    st.subheader('Elastic Net interpretability'); c=load('coefficients'); plot(px.bar(c,x='Coefficient',orientation='h',title='Standardized regression coefficients',color_discrete_sequence=[TEAL])); st.caption('Conditional predictive associations in GWh per standard deviation; not causal effects.')
    st.subheader('Statistical forecast evaluation'); dm=load('dm_results'); st.dataframe(dm.style.format({'P-value':'{:.3e}','DM Statistic':'{:.3f}','Loss Difference (GWh)':'{:.3f}'}),use_container_width=True); st.caption('Asymptotic two-sided Diebold–Mariano-style test using absolute loss and HAC(7).'); st.dataframe(load('robustness').style.format({'P-value':'{:.3e}','DM Statistic':'{:.3f}','Loss Difference (GWh)':'{:.3f}'}),use_container_width=True)
elif page=='Forecasting & XM':
    a,b,c=st.columns(3); a.metric('Weekly WAPE',f'{weekly.loc["Recursive Elastic Net","WAPE (%)"]:.2f}%'); b.metric('Weekly MAE reduction',f'{weekly.loc["Recursive Elastic Net","Forecast Skill (%)"]:.2f}%'); c.metric('Complete weeks','42')
    table(weekly); lines(load('horizon_mae'),'Accuracy by forecast horizon (days)','MAE (GWh)'); st.caption('Horizon 1 = Monday; horizon 7 = Sunday. Day-of-week and horizon effects cannot be separated in this design.')
    lines(load('weekly_errors'),'Weekly average absolute error','MAE (GWh)')
    st.subheader('External industry benchmark | October 5–31, 2026'); bars(xm,'MAE (GWh)','XM vs. independent models'); table(xm); st.caption('Preliminary comparison: 27 dates; Thursday cutoff assumed, publication timestamps and real-time availability not verified. XM had the lowest error.')
    st.subheader('Generate a forecast from your own data'); st.write('Upload a daily CSV with Date and Demand_GWh (or fecha and demanda_sin_gwh). At least 30 consecutive days, in GWh. The fixed model was fitted through December 2025.')
    upload=st.file_uploader('Daily electricity demand CSV',type=['csv']); days=st.slider('Forecast horizon (days)',1,7,7)
    if upload is not None:
        try:
            d=pd.read_csv(upload).rename(columns={'fecha':'Date','demanda_sin_gwh':'Demand_GWh'}); d['Date']=pd.to_datetime(d.Date,errors='raise').dt.normalize(); d['Demand_GWh']=pd.to_numeric(d.Demand_GWh,errors='raise'); h=d.set_index('Date').Demand_GWh.sort_index(); assert h.index.is_unique and len(h)>=30 and np.isfinite(h).all() and (h>0).all() and (h.index.to_series().diff().dropna()==pd.Timedelta(days=1)).all(), 'Use positive finite demand and at least 30 consecutive unique daily dates.'; assert h.index[-1]>=pd.Timestamp('2025-12-31'), 'Use a cutoff on or after the model training end (2025-12-31).'
            future=forecast(h,days); st.caption(f'Information cutoff: {h.index[-1].date()} | Fixed model, no live data feed'); lines(pd.concat([h.tail(30).rename('Observed'),future],axis=1),'Historical demand and recursive forecast','GWh'); st.dataframe(future.to_frame(),use_container_width=True); st.download_button('Download forecast CSV',future.to_csv(),file_name='forecast.csv',mime='text/csv')
        except Exception as e: st.error(str(e))
else:
    st.subheader('Research design'); st.markdown('''**Objective:** compare daily national SIN electricity demand forecasts using historical demand and calendar information.\n\n**Models:** seasonal naive (lag 7), Elastic Net, XGBoost. Fourteen predictors include calendar encodings, holidays, weekends, lags and shifted rolling statistics.\n\n**Validation:** 2020–2024 training with five expanding-window folds of 90 days; 2025 validation; refit through 2025 and test January–October 2026. Daily evaluation assumes prior-day observations are available. Weekly backtesting uses fixed parameters and Sunday origins.\n\n**Limitations:** no weather or macroeconomic covariates; retrospective observations may differ from real-time vintages; external XM comparison uses an assumed Thursday cutoff and only 27 dates. Statistical tests are asymptotic and exploratory. The dashboard does not provide operational advice.\n\n**Data:** XM, national electricity demand and weekly forecast files. Only derived summaries and model parameters are bundled here; raw series are not included pending confirmation of redistribution terms.''')
    st.markdown('''**References**\n- [Hyndman & Athanasopoulos (2021), Forecasting: Principles and Practice](https://otexts.com/fpp3/)\n- [Zou & Hastie (2005), Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x)\n- [Chen & Guestrin (2016), XGBoost](https://doi.org/10.1145/2939672.2939785)\n- [Diebold & Mariano (1995), Comparing Predictive Accuracy](https://doi.org/10.1080/07350015.1995.10524599)\n- [XM – Sinergox](https://sinergox.xm.com.co/) · [XM definitive forecast](https://www.xm.com.co/corto-plazo/demandas-operativas/pronostico-oficial-de-demanda-definitivo)''')
    st.download_button('Download test metrics',test.to_csv(),file_name='test_scores.csv',mime='text/csv')
st.divider(); st.caption('Independent analysis by Paula Montañez · Source: XM · Not affiliated with XM')

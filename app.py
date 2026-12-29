import os, requests
import streamlit as st, pandas as pd, numpy as np, plotly.express as px
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline
from scipy.optimize import minimize
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

st.set_page_config(page_title='Customer Intelligence', page_icon='📊', layout='wide')
st.title('📊 Customer Intelligence & Personalized Marketing')
st.caption('RFM segmentation • Behavioural clustering • Inactivity prediction • Product intelligence • Budget decisions')

CATS=['Electronics','Fashion','Grocery','Home','Beauty','Sports','Accessories']
LOCS=['Kolkata','Delhi','Mumbai','Bengaluru','Pune','Chennai','Hyderabad']
CHANNELS=['Online','Offline','App']

def synth(n=1000,nc=300,avg_disc=.1,avg_freq=4,seed=42,start='2025-01-01',end='2026-12-01'):
    rng=np.random.default_rng(seed); nc=max(10,min(nc,n)); start=pd.Timestamp(start); end=pd.Timestamp(end); span=max(1,(end-start).days)
    typ=rng.choice(['champion','loyal','potential','new','atrisk','lost','discount'],nc,p=[.12,.22,.18,.14,.12,.10,.12]); ids=[f'C{i+1:04d}' for i in range(nc)]
    ages=rng.integers(18,66,nc); loc=rng.choice(LOCS,nc); acq=rng.choice(['Advertisement','Referral','Social Media','Search','Walk-in'],nc)
    rows=[]
    for i,t in enumerate(typ):
        mult={'champion':2.2,'loyal':1.5,'potential':1,'new':.35,'atrisk':1.2,'lost':1.1,'discount':1}[t]
        count=max(1,int(rng.poisson(avg_freq*mult)))
        if t=='new': offs=rng.integers(max(0,span-45),span+1,count)
        elif t=='atrisk': offs=rng.integers(0,max(1,span-90),count) if span>90 else rng.integers(0,span+1,count)
        elif t=='lost': offs=rng.integers(0,max(1,span-180),count) if span>180 else rng.integers(0,span+1,count)
        else: offs=rng.integers(0,span+1,count)
        for off in offs: rows.append((i,start+pd.Timedelta(days=int(off)),t))
    rng.shuffle(rows); rows=rows[:n]
    while len(rows)<n: rows.append((int(rng.integers(nc)),start+pd.Timedelta(days=int(rng.integers(span+1))),typ[0]))
    out=[]
    for j,(i,dt,t) in enumerate(rows):
        cat=rng.choice(CATS); price={'Electronics':8500,'Fashion':1500,'Grocery':400,'Home':3000,'Beauty':850,'Sports':2000,'Accessories':650}[cat]
        qty=int(rng.choice([1,2,3,4],p=[.58,.25,.12,.05])); disc=float(np.clip(rng.normal(avg_disc+(.2 if t=='discount' else 0),.07),0,.55))
        out.append([ids[i],f'T{j+1:06d}',dt,cat,qty,round(max(50,rng.lognormal(np.log(price),.45)),2),round(disc,3),rng.choice(CHANNELS),loc[i],int(ages[i]),acq[i]])
    return pd.DataFrame(out,columns=['Customer ID','Transaction ID','Transaction Date','Product Category','Quantity','Unit Price','Discount','Channel','Customer Location','Customer Age','Customer Acquisition Channel'])

REQ=['Customer ID','Transaction ID','Transaction Date','Product Category','Quantity','Unit Price','Discount','Channel','Customer Location','Customer Age','Customer Acquisition Channel']
def clean(df):
    missing=[c for c in REQ if c not in df.columns]
    if missing: raise ValueError('Missing columns: '+', '.join(missing))
    x=df.copy(); x['Transaction Date']=pd.to_datetime(x['Transaction Date'],errors='coerce')
    for c in ['Quantity','Unit Price','Discount','Customer Age']: x[c]=pd.to_numeric(x[c],errors='coerce')
    bad=len(x); x=x.dropna(subset=['Customer ID','Transaction ID','Transaction Date','Quantity','Unit Price','Discount'])
    x=x[(x.Quantity>0)&(x['Unit Price']>0)&x.Discount.between(0,1)].drop_duplicates('Transaction ID')
    x['Revenue']=x.Quantity*x['Unit Price']*(1-x.Discount)
    return x,bad-len(x)

def aggregate(x,ref):
    g=x.groupby('Customer ID').agg(Total_Revenue=('Revenue','sum'),Frequency=('Transaction ID','nunique'),Total_Quantity=('Quantity','sum'),Last_Purchase=('Transaction Date','max'),Average_Discount=('Discount','mean'),Customer_Age=('Customer Age','first'),Location=('Customer Location',lambda s:s.mode().iat[0] if len(s.mode()) else 'Unknown'),Acquisition_Channel=('Customer Acquisition Channel',lambda s:s.mode().iat[0] if len(s.mode()) else 'Unknown')).reset_index()
    g['Recency']=(pd.Timestamp(ref)-g.Last_Purchase).dt.days.clip(lower=0); g['Monetary']=g.Total_Revenue; g['Average_Order_Value']=g.Total_Revenue/g.Frequency.clip(lower=1)
    gaps=x.sort_values('Transaction Date').groupby('Customer ID')['Transaction Date'].diff().dt.days.groupby(x['Customer ID']).mean()
    g['Average_Purchase_Interval']=g['Customer ID'].map(gaps).fillna(0); g['Category_Diversity']=g['Customer ID'].map(x.groupby('Customer ID')['Product Category'].nunique()).fillna(1)
    for ch in CHANNELS: g[ch+'_Share']=g['Customer ID'].map(x.assign(flag=(x.Channel==ch).astype(int)).groupby('Customer ID').flag.mean()).fillna(0)
    g['Preferred_Channel']=g['Customer ID'].map(x.groupby('Customer ID').Channel.agg(lambda s:s.mode().iat[0] if len(s.mode()) else 'Unknown'))
    g['Preferred_Category']=g['Customer ID'].map(x.groupby('Customer ID')['Product Category'].agg(lambda s:s.mode().iat[0] if len(s.mode()) else 'Unknown'))
    return g

def rfm(g,champ=30,risk=90,lost=180,newfreq=1):
    z=g.copy(); z['R_Score']=pd.qcut(z.Recency.rank(method='first'),5,labels=[5,4,3,2,1]).astype(int); z['F_Score']=pd.qcut(z.Frequency.rank(method='first'),5,labels=[1,2,3,4,5]).astype(int); z['M_Score']=pd.qcut(z.Monetary.rank(method='first'),5,labels=[1,2,3,4,5]).astype(int)
    def label(a):
        if a.Recency>=lost:return 'Lost customers'
        if a.Recency>=risk:return 'At-risk customers'
        if a.Frequency<=newfreq and a.Recency<=champ:return 'New customers'
        if a.R_Score>=4 and a.F_Score>=4 and a.M_Score>=4:return 'Champions'
        if a.F_Score>=3 and a.M_Score>=3:return 'Loyal customers'
        return 'Potential loyalists'
    z['RFM_Segment']=z.apply(label,axis=1); z['RFM_Score']=z[['R_Score','F_Score','M_Score']].astype(str).agg(''.join,axis=1); return z

def churn_examples(x,horizon):
    start=x['Transaction Date'].min()+pd.Timedelta(days=90); end=x['Transaction Date'].max()-pd.Timedelta(days=horizon); frames=[]
    if end<=start:return pd.DataFrame()
    for obs in pd.date_range(start,end,freq='30D'):
        hist=x[x['Transaction Date']<=obs]; future=x[(x['Transaction Date']>obs)&(x['Transaction Date']<=obs+pd.Timedelta(days=horizon))]
        g=hist.groupby('Customer ID').agg(Frequency=('Transaction ID','nunique'),Monetary=('Revenue','sum'),Last=('Transaction Date','max'),Average_Discount=('Discount','mean'),Average_Order_Value=('Revenue','mean')).reset_index()
        g['Recency']=(obs-g.Last).dt.days; g['Inactive_Next_Period']=(~g['Customer ID'].isin(future['Customer ID'].unique())).astype(int); g['Observation_Date']=obs; frames.append(g.drop(columns='Last'))
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()

def summarize(g): return g.groupby('RFM_Segment').agg(Customers=('Customer ID','nunique'),Revenue=('Total_Revenue','sum'),Avg_Spend=('Total_Revenue','mean'),Avg_Frequency=('Frequency','mean'),Avg_Recency=('Recency','mean'),Avg_Discount=('Average_Discount','mean')).reset_index()

with st.sidebar:
    st.header('Data source'); source=st.radio('Select source',['Synthetic data','Upload CSV'])
    if source=='Synthetic data':
        n=st.slider('Transaction records',500,1500,1000,50); nc=st.slider('Unique customers',50,1000,300,10); freq=st.slider('Avg purchase frequency',1,12,4); disc=st.slider('Average discount',0.,.5,.1,.01); seed=st.number_input('Random seed',0,99999,42)
        if st.button('Generate new synthetic data'): st.session_state.raw=synth(n,nc,disc,freq,seed)
    else:
        up=st.file_uploader('Upload CSV',type='csv')
        if up is not None: st.session_state.raw=pd.read_csv(up)
    st.divider(); st.header('Analysis settings')
    ref=st.date_input('Analysis date',value=pd.Timestamp.today().date())
if 'raw' not in st.session_state: st.session_state.raw=synth()
try:
    data,removed=clean(st.session_state.raw); cust=aggregate(data,ref); st.success(f'{len(data):,} valid transactions loaded; {removed} rows removed during cleaning.')
except Exception as e: st.error(str(e)); st.stop()

tabs=st.tabs(['Executive Dashboard','Data Management','RFM Segmentation','K-means','Predictive Analytics','Product Intelligence','Marketing & Budget','Reports'])
with tabs[0]:
    s=summarize(rfm(cust)); a,b,c,d=st.columns(4); a.metric('Customers',f'{len(cust):,}'); b.metric('Transactions',f'{data["Transaction ID"].nunique():,}'); c.metric('Revenue',f'₹{data.Revenue.sum():,.0f}'); d.metric('Avg order value',f'₹{data.groupby("Transaction ID").Revenue.sum().mean():,.0f}')
    x,y=st.columns(2); x.plotly_chart(px.pie(s,names='RFM_Segment',values='Customers',title='Customer segment distribution'),use_container_width=True); y.plotly_chart(px.bar(s,x='RFM_Segment',y='Revenue',title='Revenue by segment'),use_container_width=True); st.dataframe(s,use_container_width=True,hide_index=True)
    x,y=st.columns(2); x.plotly_chart(px.box(rfm(cust),x='RFM_Segment',y='Total_Revenue',title='Spending by segment'),use_container_width=True); y.plotly_chart(px.box(rfm(cust),x='RFM_Segment',y='Frequency',title='Purchase frequency by segment'),use_container_width=True)
with tabs[1]:
    st.subheader('Data preview and validation'); st.write('Discount is a decimal between 0 and 1. Revenue is calculated after discount.'); st.dataframe(data.head(50),use_container_width=True); st.download_button('Download transactions CSV',data.to_csv(index=False).encode(),'transactions.csv'); st.dataframe(cust,use_container_width=True); st.download_button('Download customer aggregation',cust.to_csv(index=False).encode(),'customer_profiles.csv')
with tabs[2]:
    st.subheader('RFM segmentation — primary assignment method'); st.info('RFM defines the six required business segments. K-means is additional and does not replace them.')
    q1,q2,q3,q4=st.columns(4); champ=q1.number_input('Champion recency max',1,180,30); risk=q2.number_input('At-risk recency min',2,365,90); lost=q3.number_input('Lost recency min',3,730,180); newf=q4.number_input('New max frequency',1,5,1)
    z=rfm(cust,champ,risk,lost,newf); seg=st.selectbox('Select segment',sorted(z.RFM_Segment.unique())); chosen=z[z.RFM_Segment==seg]; st.metric(f'{seg} customers',len(chosen),f'₹{chosen.Total_Revenue.sum():,.0f} revenue'); st.dataframe(chosen,use_container_width=True); st.download_button('Download selected segment',chosen.to_csv(index=False).encode(),'selected_segment.csv'); st.plotly_chart(px.scatter(z,x='Recency',y='Monetary',color='RFM_Segment',size='Frequency',hover_name='Customer ID'),use_container_width=True)
with tabs[3]:
    st.subheader('K-means behavioural clustering'); default=['Recency','Frequency','Monetary','Average_Order_Value','Average_Discount','Average_Purchase_Interval','Category_Diversity','Online_Share']; feats=st.multiselect('Numeric features',default,default=default[:5]); k=st.slider('Clusters (K)',2,min(10,max(2,len(cust)-1)),4); scaler_name=st.selectbox('Scaling',['StandardScaler','MinMaxScaler'])
    if len(feats)>=2:
        try:
            xx=cust[feats].replace([np.inf,-np.inf],np.nan); arr=SimpleImputer(strategy='median').fit_transform(xx); arr=(StandardScaler() if scaler_name=='StandardScaler' else MinMaxScaler()).fit_transform(arr); km=KMeans(n_clusters=k,random_state=42,n_init=10); labels=km.fit_predict(arr); score=__import__('sklearn.metrics').metrics.silhouette_score(arr,labels); out=cust.copy(); out['Cluster']=labels.astype(str); st.metric('Silhouette score',f'{score:.3f}'); st.plotly_chart(px.scatter(out,x=feats[0],y=feats[1],color='Cluster',hover_name='Customer ID'),use_container_width=True); st.dataframe(out.groupby('Cluster')[feats].mean().round(2)); st.dataframe(out[['Customer ID','Cluster','Total_Revenue','Frequency','Recency']])
        except Exception as e: st.warning(f'Clustering unavailable: {e}')
    else: st.info('Select at least two features.')
with tabs[4]:
    st.subheader('Predictive inactivity analytics'); horizon=st.selectbox('Future inactivity horizon (days)',[30,60,90],index=2); model_choice=st.selectbox('Model',['Logistic Regression','Decision Tree']); threshold=st.slider('Probability threshold',.1,.9,.5,.05)
    if st.button('Train and evaluate model'):
        try:
            ex=churn_examples(data,horizon)
            if ex.empty: raise ValueError('Insufficient date history for the selected horizon. Extend the dataset period or reduce the horizon.')
            dates=sorted(ex.Observation_Date.unique()); cut=dates[max(0,int(len(dates)*.75)-1)]; train=ex[ex.Observation_Date<=cut]; test=ex[ex.Observation_Date>cut]; features=['Recency','Frequency','Monetary','Average_Discount','Average_Order_Value']
            if train.empty or test.empty or train.Inactive_Next_Period.nunique()<2: raise ValueError('Insufficient chronological observations or target class variation.')
            model=DecisionTreeClassifier(max_depth=4,min_samples_leaf=5,class_weight='balanced',random_state=42) if model_choice=='Decision Tree' else Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=1000,class_weight='balanced'))])
            model.fit(train[features],train.Inactive_Next_Period); prob=model.predict_proba(test[features])[:,1]; pred=(prob>=threshold).astype(int); yy=test.Inactive_Next_Period
            metrics={'Precision':precision_score(yy,pred,zero_division=0),'Recall':recall_score(yy,pred,zero_division=0),'F1':f1_score(yy,pred,zero_division=0),'ROC-AUC':roc_auc_score(yy,prob) if yy.nunique()>1 else np.nan}; scored=ex.sort_values('Observation_Date').groupby('Customer ID').tail(1).copy(); scored['Inactivity_Probability']=model.predict_proba(scored[features])[:,1]; scored['Risk_Level']=pd.cut(scored.Inactivity_Probability,[-.001,.3,.6,1.001],labels=['Low','Medium','High']).astype(str); st.session_state.predictions=scored; st.session_state.churn_metrics=metrics; st.session_state.cm=confusion_matrix(yy,pred)
        except Exception as e: st.warning(str(e))
    if 'churn_metrics' in st.session_state: st.json(st.session_state.churn_metrics); st.write('Confusion matrix (actual rows, predicted columns)'); st.dataframe(pd.DataFrame(st.session_state.cm,index=['Actual active','Actual inactive'],columns=['Predicted active','Predicted inactive'])); st.dataframe(st.session_state.predictions,use_container_width=True); st.download_button('Download predictions',st.session_state.predictions.to_csv(index=False).encode(),'inactivity_predictions.csv')
    else: st.info('Train the model. It requires multiple historical observation dates and future outcome windows. Predicted inactivity is distinct from RFM At-risk/Lost classification.')
with tabs[5]:
    st.subheader('Market basket analysis'); c1,c2,c3=st.columns(3); support=c1.slider('Minimum support',.01,.5,.03,.01); confidence=c2.slider('Minimum confidence',.05,1.,.2,.05); lift=c3.slider('Minimum lift',1.,5.,1.,.1); algo=st.radio('Algorithm',['Apriori','FP-Growth'],horizontal=True)
    basket=data.pivot_table(index='Transaction ID',columns='Product Category',values='Revenue',aggfunc='count',fill_value=0).astype(bool)
    try:
        freq=(fpgrowth if algo=='FP-Growth' else apriori)(basket,min_support=support,use_colnames=True)
        if len(freq):
            rules=association_rules(freq,metric='confidence',min_threshold=confidence); rules=rules[rules.lift>=lift].copy()
            for col in ['antecedents','consequents']: rules[col]=rules[col].apply(lambda s:', '.join(sorted(s)))
            freq['itemsets']=freq.itemsets.apply(lambda s:', '.join(sorted(s))); st.write('Frequent itemsets'); st.dataframe(freq,use_container_width=True); st.write('Association rules'); st.dataframe(rules.sort_values('lift',ascending=False),use_container_width=True)
        else: st.info('No frequent itemsets at these thresholds. Try lowering support.')
    except Exception as e: st.warning(f'Association mining issue: {e}')
with tabs[6]:
    st.subheader('Marketing strategy and budget'); z=rfm(cust,champ,risk,lost,newf); summary=summarize(z); segment=st.selectbox('Campaign segment',summary.RFM_Segment.tolist()); row=summary[summary.RFM_Segment==segment].iloc[0]
    st.write(row.to_frame('Segment facts')); objective=st.text_input('Campaign objective','Increase repeat purchases'); tone=st.selectbox('Tone',['Friendly','Premium','Informative','Urgent but respectful']); channel=st.selectbox('Channel',['Use segment preference','Email','SMS','App notification','Social media']); cap=st.number_input('Campaign budget ceiling (₹)',0,10000000,20000,1000); key=st.text_input('OpenRouter API key', value=os.getenv('OPENROUTER_API_KEY', ''), type='password', help='Set OPENROUTER_API_KEY as an environment variable or paste your key here.')
    if st.button('Generate GenAI campaign'):
        if not key: st.warning('Enter an API key. Static templates are not presented as AI-generated output.')
        else:
            try:
                prompt=f"Act as a retail marketing strategist. Facts: {row.to_dict()}. Objective: {objective}. Tone: {tone}. Channel: {channel}. Budget ceiling: {cap}. Provide campaign name, audience, strategy, channel, offer, duration, sample message, evidence-based rationale, KPIs and assumptions. Do not claim causal ROI."
                response=requests.post(
                    'https://openrouter.ai/api/v1/chat/completions',
                    headers={
                        'Authorization': f'Bearer {key}',
                        'Content-Type': 'application/json',
                        'HTTP-Referer': 'http://localhost:8501',
                        'X-Title': 'Customer Intelligence & Personalized Marketing'
                    },
                    json={
                        'model': 'openai/gpt-4o-mini',
                        'messages': [
                            {'role': 'system', 'content': 'Use only supplied facts; do not invent metrics.'},
                            {'role': 'user', 'content': prompt}
                        ],
                        'temperature': 0.7
                    },
                    timeout=60
                )
                response.raise_for_status()
                result=response.json()
                st.session_state.campaign=result['choices'][0]['message']['content']
            except Exception as e: st.error(f'GenAI call failed: {e}')
    if 'campaign' in st.session_state: st.markdown(st.session_state.campaign)
    st.divider(); st.subheader('Budget prioritization simulator'); total=st.number_input('Total marketing budget (₹)',1000,100000000,100000,5000); c1,c2,c3,c4=st.columns(4); wr=c1.slider('Revenue weight',0.,1.,.35); wv=c2.slider('Customer value weight',0.,1.,.25); wk=c3.slider('Inactivity risk weight',0.,1.,.25); wo=c4.slider('Opportunity weight',0.,1.,.15); lo=st.number_input('Minimum allocation per segment (%)',0.,30.,0.); hi=st.number_input('Maximum allocation per segment (%)',10.,100.,50.)
    if st.button('Calculate suggested allocation'):
        cols={}
        for col in ['Revenue','Avg_Spend','Avg_Recency','Customers']:
            v=summary[col].astype(float); cols[col]=(v-v.min())/(v.max()-v.min()) if v.max()>v.min() else pd.Series(.5,index=v.index)
        priority=wr*cols['Revenue']+wv*cols['Avg_Spend']+wk*cols['Avg_Recency']+wo*cols['Customers']; target=(priority/priority.sum()).to_numpy() if priority.sum()>0 else np.ones(len(summary))/len(summary)
        if len(summary)*lo/100>1 or len(summary)*hi/100<1: st.error('Allocation bounds are infeasible.')
        else:
            res=minimize(lambda v:np.sum((v-target)**2),target,method='SLSQP',bounds=[(lo/100,hi/100)]*len(target),constraints=[{'type':'eq','fun':lambda v:v.sum()-1}]); alloc=summary.copy(); alloc['Priority_Score']=priority; alloc['Allocation_Percentage']=(res.x if res.success else target)*100; alloc['Recommended_Budget']=alloc.Allocation_Percentage/100*total; st.session_state.alloc=alloc
    if 'alloc' in st.session_state: st.dataframe(st.session_state.alloc,use_container_width=True); st.plotly_chart(px.bar(st.session_state.alloc,x='RFM_Segment',y='Recommended_Budget'),use_container_width=True); st.caption('Heuristic prioritization, not proven incremental ROI. Synthetic response assumptions would be required for simulated return projections.')
with tabs[7]:
    st.subheader('Download reports'); st.download_button('Transactions CSV',data.to_csv(index=False).encode(),'transactions.csv'); st.download_button('Customer profiles CSV',cust.to_csv(index=False).encode(),'customer_profiles.csv'); st.download_button('RFM segmentation CSV',rfm(cust).to_csv(index=False).encode(),'rfm_segments.csv')
    if 'predictions' in st.session_state: st.download_button('Inactivity predictions CSV',st.session_state.predictions.to_csv(index=False).encode(),'inactivity_predictions.csv')
    if 'alloc' in st.session_state: st.download_button('Budget allocation CSV',st.session_state.alloc.to_csv(index=False).encode(),'budget_allocation.csv')
    if 'campaign' in st.session_state: st.download_button('Campaign plan TXT',st.session_state.campaign.encode(),'campaign_plan.txt')

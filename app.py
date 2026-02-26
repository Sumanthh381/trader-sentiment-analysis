"""
Primetrade.ai — Trader Sentiment Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trader Sentiment Dashboard | Primetrade.ai",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark theme CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f0f1a; color: #ccccee; }
    .block-container { padding-top: 1rem; }
    .metric-card {
        background: #1a1a2e; border: 1px solid #333355;
        border-radius: 10px; padding: 16px 20px; margin: 4px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: bold; color: #7b8cde; }
    .metric-label { font-size: 0.85rem; color: #aaaacc; margin-top: 4px; }
    h1, h2, h3 { color: #e0e0ff !important; }
    .insight-box {
        background: #1e1e3a; border-left: 4px solid #7b8cde;
        padding: 12px 16px; border-radius: 4px; margin: 8px 0;
    }
    .fear-tag { color: #e05252; font-weight: bold; }
    .greed-tag { color: #52c07a; font-weight: bold; }
    div[data-testid="stSidebar"] { background-color: #12122a; }
    .stSelectbox label, .stSlider label { color: #aaaacc; }
</style>
""", unsafe_allow_html=True)

FEAR_COLOR   = '#e05252'
GREED_COLOR  = '#52c07a'
NEUTRAL_COLOR = '#8888aa'
ACCENT       = '#7b8cde'

plt.rcParams.update({
    'figure.facecolor': '#0f0f1a', 'axes.facecolor': '#1a1a2e',
    'axes.edgecolor': '#333355', 'axes.labelcolor': '#ccccee',
    'xtick.color': '#aaaacc', 'ytick.color': '#aaaacc',
    'text.color': '#ccccee', 'grid.color': '#222244',
    'grid.alpha': 0.5, 'font.size': 10,
})

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    sentiment_df = pd.read_csv('data/fear_greed.csv')
    trader_df    = pd.read_csv('data/hyperliquid_trades.csv')
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
    trader_df['time']    = pd.to_datetime(trader_df['time'])
    trader_df['date']    = trader_df['time'].dt.normalize()
    merged = trader_df.merge(
        sentiment_df[['date','classification','sentiment_binary']], on='date', how='inner')
    merged['is_win'] = (merged['closedPnL'] > 0).astype(int)
    merged['long']   = (merged['side'] == 'BUY').astype(int)

    daily_mkt = merged.groupby(['date','sentiment_binary']).agg(
        avg_pnl=('closedPnL','mean'), win_rate=('is_win','mean'),
        trade_count=('closedPnL','count'), avg_leverage=('leverage','mean'),
        long_ratio=('long','mean'), avg_size=('size','mean'),
    ).reset_index()

    daily_acc = merged.groupby(['date','account','sentiment_binary']).agg(
        daily_pnl=('closedPnL','sum'), trade_count=('closedPnL','count'),
        win_rate=('is_win','mean'), avg_size=('size','mean'),
        avg_leverage=('leverage','mean'), long_ratio=('long','mean'),
    ).reset_index()

    trader_stats = merged.groupby('account').agg(
        total_pnl=('closedPnL','sum'), trade_count=('closedPnL','count'),
        win_rate=('is_win','mean'), avg_size=('size','mean'),
        avg_leverage=('leverage','mean'), pnl_std=('closedPnL','std'),
        long_ratio=('long','mean'),
    ).reset_index()
    trader_stats['pnl_per_trade'] = trader_stats['total_pnl'] / trader_stats['trade_count']
    lev_med = trader_stats['avg_leverage'].median()
    tc_med  = trader_stats['trade_count'].median()
    trader_stats['lev_segment']   = trader_stats['avg_leverage'].apply(lambda x: 'High Leverage' if x >= lev_med else 'Low Leverage')
    trader_stats['freq_segment']  = trader_stats['trade_count'].apply(lambda x: 'Frequent' if x >= tc_med else 'Infrequent')
    trader_stats['consistency_score'] = trader_stats['win_rate'] / (trader_stats['pnl_std'] + 1e-6)
    cs_thr = trader_stats['consistency_score'].quantile(0.7)
    trader_stats['perf_segment'] = trader_stats['consistency_score'].apply(
        lambda x: 'Consistent Winners' if x >= cs_thr else 'Inconsistent')

    merged2 = merged.merge(trader_stats[['account','lev_segment','freq_segment','perf_segment']], on='account', how='left')
    return merged, merged2, daily_mkt, daily_acc, trader_stats, sentiment_df

merged, merged2, daily_mkt, daily_acc, trader_stats, sentiment_df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    sentiment_filter = st.multiselect(
        "Sentiment Days", ['Fear', 'Neutral', 'Greed'], default=['Fear', 'Neutral', 'Greed'])
    symbol_filter = st.multiselect(
        "Symbols", sorted(merged['symbol'].unique()),
        default=sorted(merged['symbol'].unique()))
    lev_range = st.slider("Leverage Range", 1, 50, (1, 50))
    st.markdown("---")
    st.markdown("**📌 Key Stats**")
    st.metric("Total Trades", f"{len(merged):,}")
    st.metric("Unique Traders", f"{merged['account'].nunique():,}")
    st.metric("Date Range",
              f"{merged['date'].min().date()} →\n{merged['date'].max().date()}")

# ── Filter data ───────────────────────────────────────────────────────────────
filtered = merged[
    merged['sentiment_binary'].isin(sentiment_filter) &
    merged['symbol'].isin(symbol_filter) &
    merged['leverage'].between(lev_range[0], lev_range[1])
]
filtered2 = merged2[
    merged2['sentiment_binary'].isin(sentiment_filter) &
    merged2['symbol'].isin(symbol_filter) &
    merged2['leverage'].between(lev_range[0], lev_range[1])
]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 📊 Trader Performance vs Market Sentiment")
st.markdown("*Hyperliquid × Fear/Greed Index — Primetrade.ai Round-0 Dashboard*")
st.markdown("---")

# ── KPI row ───────────────────────────────────────────────────────────────────
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
order = ['Fear','Neutral','Greed']
colors = [FEAR_COLOR, NEUTRAL_COLOR, GREED_COLOR]

avg_pnl    = filtered['closedPnL'].mean()
win_rate   = filtered['is_win'].mean() * 100
avg_lev    = filtered['leverage'].mean()
long_ratio = filtered['long'].mean() * 100
n_trades   = len(filtered)

def kpi_card(col, label, value, fmt=None):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)

kpi_card(kpi1, "Avg PnL / Trade", f"${avg_pnl:.4f}")
kpi_card(kpi2, "Win Rate", f"{win_rate:.1f}%")
kpi_card(kpi3, "Avg Leverage", f"{avg_lev:.1f}x")
kpi_card(kpi4, "Long Bias", f"{long_ratio:.1f}%")
kpi_card(kpi5, "Filtered Trades", f"{n_trades:,}")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📈 Performance", "🧠 Behavior", "👥 Segments", "📅 Timeline", "🤖 Prediction"])

# ────────────────────────────────────────────────────────────────────────────
# TAB 1: Performance
# ────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Performance Metrics by Sentiment")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sent_data = [filtered[filtered['sentiment_binary']==s]['closedPnL'].clip(-50,50)
                     for s in order if s in sentiment_filter]
        labels = [s for s in order if s in sentiment_filter]
        col_map = {'Fear': FEAR_COLOR, 'Neutral': NEUTRAL_COLOR, 'Greed': GREED_COLOR}
        bp = ax.boxplot(sent_data, labels=labels, patch_artist=True,
                       medianprops=dict(color='white', linewidth=2),
                       flierprops=dict(marker='.', color='gray', alpha=0.2, markersize=2))
        for patch, label in zip(bp['boxes'], labels):
            patch.set_facecolor(col_map[label]); patch.set_alpha(0.75)
        ax.axhline(0, color='white', linewidth=0.6, linestyle='--', alpha=0.5)
        ax.set_title('PnL Distribution by Sentiment'); ax.set_ylabel('PnL (USD)')
        ax.grid(axis='y', alpha=0.4)
        st.pyplot(fig, use_container_width=True)

    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        wr = {s: filtered[filtered['sentiment_binary']==s]['is_win'].mean()*100
              for s in order if s in sentiment_filter}
        ax.bar(list(wr.keys()), list(wr.values()),
               color=[col_map[s] for s in wr.keys()], edgecolor='white', linewidth=0.4, width=0.5)
        for i,(s,v) in enumerate(wr.items()):
            ax.text(i, v+0.3, f'{v:.1f}%', ha='center', fontsize=11, color='white', fontweight='bold')
        ax.axhline(50, color='yellow', linewidth=0.8, linestyle='--', alpha=0.6)
        ax.set_title('Win Rate by Sentiment'); ax.set_ylabel('%')
        ax.set_ylim(0, 80); ax.grid(axis='y', alpha=0.4)
        st.pyplot(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    💡 <b>Insight 1:</b> <span class="greed-tag">Greed days</span> produce higher average PnL and win rates.
    <span class="fear-tag">Fear days</span> see more negative median PnL — the market punishes emotional decisions.
    </div>""", unsafe_allow_html=True)

    # Summary table
    summary = filtered.groupby('sentiment_binary').agg(
        Trades=('closedPnL','count'),
        Avg_PnL=('closedPnL','mean'),
        Median_PnL=('closedPnL','median'),
        Win_Rate=('is_win','mean'),
        PnL_Std=('closedPnL','std'),
    ).round(4)
    summary['Win_Rate'] = (summary['Win_Rate']*100).round(2).astype(str) + '%'
    st.dataframe(summary, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 2: Behavior
# ────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### How Traders Behave Under Different Sentiment")

    filt_daily = daily_mkt[daily_mkt['sentiment_binary'].isin(sentiment_filter)]
    metrics = {
        'avg_leverage':  ('Avg Leverage', 'Leverage (x)'),
        'long_ratio':    ('Long Bias', '% Long'),
        'trade_count':   ('Trade Frequency', 'Trades/Day'),
        'avg_size':      ('Avg Position Size', 'Size'),
    }

    cols = st.columns(2)
    for i, (metric, (title, ylabel)) in enumerate(metrics.items()):
        ax_col = cols[i % 2]
        with ax_col:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            grp = filt_daily.groupby('sentiment_binary')[metric].mean()
            grp = grp.reindex([s for s in order if s in sentiment_filter])
            multiplier = 100 if metric == 'long_ratio' else 1
            bar_colors = [col_map[s] for s in grp.index]
            ax.bar(grp.index, grp.values * multiplier, color=bar_colors,
                   edgecolor='white', linewidth=0.4, width=0.5)
            for j, v in enumerate(grp.values * multiplier):
                ax.text(j, v * 1.01, f'{v:.1f}{"%" if metric=="long_ratio" else ""}',
                        ha='center', fontsize=10, color='white', fontweight='bold')
            ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis='y', alpha=0.4)
            if metric == 'long_ratio':
                ax.axhline(50, color='yellow', linewidth=0.8, linestyle='--', alpha=0.5)
            st.pyplot(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    💡 <b>Insight 2:</b> Leverage spikes on <span class="fear-tag">Fear days</span> — traders over-risk when panicking.
    Trade frequency drops during Fear, suggesting hesitation and indecision.
    </div>""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 3: Segments
# ────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### Trader Segmentation Analysis")

    seg_choice = st.selectbox("Segment by:", ['Leverage', 'Frequency', 'Performance'])
    seg_col = {'Leverage': 'lev_segment', 'Frequency': 'freq_segment', 'Performance': 'perf_segment'}[seg_choice]

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6,4))
        segs = sorted(filtered2[seg_col].dropna().unique())
        data = [filtered2[filtered2[seg_col]==s]['closedPnL'].clip(-100,100) for s in segs]
        bp = ax.boxplot(data, labels=segs, patch_artist=True,
                       medianprops=dict(color='white', linewidth=2),
                       flierprops=dict(marker='.', color='gray', alpha=0.2, markersize=2))
        seg_colors = ['#7b8cde','#e07b5c','#52c07a']
        for patch, color in zip(bp['boxes'], seg_colors):
            patch.set_facecolor(color); patch.set_alpha(0.75)
        ax.axhline(0, color='white', linewidth=0.6, linestyle='--', alpha=0.5)
        ax.set_title(f'PnL by {seg_choice} Segment'); ax.set_ylabel('PnL (USD)')
        ax.grid(axis='y', alpha=0.4)
        st.pyplot(fig, use_container_width=True)

    with c2:
        fig, ax = plt.subplots(figsize=(6,4))
        cross = filtered2.groupby(['sentiment_binary', seg_col])['closedPnL'].mean().unstack()
        cross = cross.reindex([s for s in order if s in cross.index])
        sns.heatmap(cross, annot=True, fmt='.4f', cmap='RdYlGn', center=0, ax=ax,
                    linewidths=0.5, linecolor='#333355', annot_kws={'size':10,'fontweight':'bold'})
        ax.set_title(f'Avg PnL: Sentiment × {seg_choice}')
        ax.set_xlabel(''); ax.set_ylabel('Sentiment')
        st.pyplot(fig, use_container_width=True)

    # Segment stats table
    st.markdown(f"**Segment Summary — {seg_choice}**")
    seg_summary = trader_stats.groupby(seg_col).agg(
        Traders=('account','count'),
        Avg_Total_PnL=('total_pnl','mean'),
        Avg_Win_Rate=('win_rate','mean'),
        Avg_Leverage=('avg_leverage','mean'),
        Avg_Trades=('trade_count','mean'),
    ).round(3)
    seg_summary['Avg_Win_Rate'] = (seg_summary['Avg_Win_Rate']*100).round(1).astype(str)+'%'
    st.dataframe(seg_summary, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    💡 <b>Insight 3:</b> Consistent Winners maintain a 55%+ win rate even on Fear days.
    High-leverage traders are disproportionately hurt during Fear — likely from liquidations and forced exits.
    </div>""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 4: Timeline
# ────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("### Sentiment Timeline vs Trader Activity")

    ts = daily_mkt[daily_mkt['sentiment_binary'].isin(sentiment_filter)].set_index('date').sort_index()

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('Sentiment × Performance Timeline', fontsize=13, fontweight='bold')

    ts_colors = [col_map.get(s, NEUTRAL_COLOR) for s in ts['sentiment_binary']]

    axes[0].bar(ts.index, ts['avg_pnl'], color=ts_colors, width=0.8, alpha=0.85)
    axes[0].axhline(0, color='white', linewidth=0.5, alpha=0.5)
    axes[0].set_ylabel('Avg PnL/Trade'); axes[0].set_title('Daily Avg PnL')
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].plot(ts.index, ts['avg_leverage'].rolling(7).mean(), color=ACCENT, linewidth=1.5)
    for idx, row in ts.iterrows():
        c = col_map.get(row['sentiment_binary'], NEUTRAL_COLOR)
        axes[1].axvspan(idx, idx + pd.Timedelta(days=1), alpha=0.06, color=c)
    axes[1].set_ylabel('Avg Leverage'); axes[1].set_title('7-Day Rolling Avg Leverage')
    axes[1].grid(axis='y', alpha=0.3)

    axes[2].plot(ts.index, ts['win_rate'].rolling(7).mean()*100, color=GREED_COLOR, linewidth=1.5)
    axes[2].axhline(50, color='yellow', linewidth=0.8, linestyle='--', alpha=0.5)
    for idx, row in ts.iterrows():
        c = col_map.get(row['sentiment_binary'], NEUTRAL_COLOR)
        axes[2].axvspan(idx, idx + pd.Timedelta(days=1), alpha=0.06, color=c)
    axes[2].set_ylabel('Win Rate (%)'); axes[2].set_title('7-Day Rolling Win Rate')
    axes[2].grid(axis='y', alpha=0.3)

    fear_p   = mpatches.Patch(color=FEAR_COLOR,    label='Fear')
    greed_p  = mpatches.Patch(color=GREED_COLOR,   label='Greed')
    neutral_p= mpatches.Patch(color=NEUTRAL_COLOR, label='Neutral')
    axes[0].legend(handles=[fear_p, greed_p, neutral_p], loc='upper right', fontsize=8)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 5: Prediction
# ────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown("### 🤖 Next-Day Profitability Predictor")
    st.markdown("*GradientBoosting model trained on sentiment + behavior features*")

    @st.cache_resource
    def train_model():
        daily_acc = merged.groupby(['date','account','sentiment_binary']).agg(
            daily_pnl=('closedPnL','sum'), trade_count=('closedPnL','count'),
            win_rate=('is_win','mean'), avg_leverage=('leverage','mean'),
            long_ratio=('long','mean'),
        ).reset_index().sort_values(['account','date'])
        daily_acc['lag1_pnl']      = daily_acc.groupby('account')['daily_pnl'].shift(1)
        daily_acc['lag1_trades']   = daily_acc.groupby('account')['trade_count'].shift(1)
        daily_acc['lag1_win_rate'] = daily_acc.groupby('account')['win_rate'].shift(1)
        daily_acc['lag1_leverage'] = daily_acc.groupby('account')['avg_leverage'].shift(1)
        le = LabelEncoder()
        daily_acc['sentiment_enc'] = le.fit_transform(daily_acc['sentiment_binary'])
        daily_acc['next_pnl'] = daily_acc.groupby('account')['daily_pnl'].shift(-1)
        daily_acc['target'] = pd.cut(daily_acc['next_pnl'],
            bins=[-np.inf,-0.01,2.0,np.inf], labels=[0,1,2]).astype(float)
        features = ['lag1_pnl','lag1_trades','lag1_win_rate','lag1_leverage',
                    'avg_leverage','trade_count','long_ratio','sentiment_enc']
        df = daily_acc[features+['target']].dropna()
        X, y = df[features], df['target'].astype(int)
        clf = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
        clf.fit(X, y)
        return clf, features, le

    clf, features, le = train_model()

    st.markdown("#### Predict a Trader's Next Day")
    c1, c2, c3 = st.columns(3)
    with c1:
        sentiment_input = st.selectbox("Tomorrow's Sentiment", ['Fear','Neutral','Greed'])
        lag_pnl = st.number_input("Yesterday's PnL", value=5.0, step=0.5)
    with c2:
        lag_trades = st.number_input("Yesterday's Trade Count", value=10, step=1)
        lag_wr     = st.slider("Yesterday's Win Rate", 0.0, 1.0, 0.5)
    with c3:
        lag_lev    = st.slider("Yesterday's Avg Leverage", 1, 50, 5)
        curr_lev   = st.slider("Current Leverage", 1, 50, 5)
        curr_lr    = st.slider("Long Ratio", 0.0, 1.0, 0.55)
        curr_tc    = st.number_input("Trade Count Today", value=10, step=1)

    sent_enc = {'Fear': 0, 'Greed': 2, 'Neutral': 1}[sentiment_input]
    X_input = pd.DataFrame([[lag_pnl, lag_trades, lag_wr, lag_lev,
                              curr_lev, curr_tc, curr_lr, sent_enc]], columns=features)
    pred = clf.predict(X_input)[0]
    proba = clf.predict_proba(X_input)[0]
    labels = ['Loss', 'Small Gain', 'Big Gain']
    label_colors = ['#e05252','#8888cc','#52c07a']

    st.markdown("#### Prediction Result")
    res_col1, res_col2 = st.columns([1,2])
    with res_col1:
        pred_label = labels[pred]
        pred_color = label_colors[pred]
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{pred_color}">{pred_label}</div>
            <div class="metric-label">Predicted Outcome</div>
            <div style="font-size:0.8rem; color:#8888aa; margin-top:8px">
            Confidence: {proba[pred]*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)

    with res_col2:
        fig, ax = plt.subplots(figsize=(6,2.5))
        bars = ax.barh(labels, proba*100, color=label_colors, edgecolor='white', linewidth=0.4)
        for bar, v in zip(bars, proba*100):
            ax.text(v+0.5, bar.get_y()+bar.get_height()/2, f'{v:.1f}%',
                    va='center', fontsize=10, color='white', fontweight='bold')
        ax.set_xlabel('Probability (%)')
        ax.set_title('Class Probabilities')
        ax.set_xlim(0, 100); ax.grid(axis='x', alpha=0.4)
        st.pyplot(fig, use_container_width=True)

    # Feature importance
    st.markdown("#### Model Feature Importances")
    fig, ax = plt.subplots(figsize=(9, 3))
    imp = pd.Series(clf.feature_importances_, index=features).sort_values()
    colors_fi = [ACCENT if 'sentiment' in f else '#aaaacc' for f in imp.index]
    ax.barh(imp.index, imp.values, color=colors_fi, edgecolor='none')
    ax.set_xlabel('Importance')
    ax.grid(axis='x', alpha=0.4)
    accent_p = mpatches.Patch(color=ACCENT, label='Sentiment feature')
    ax.legend(handles=[accent_p], fontsize=8)
    st.pyplot(fig, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#555577; font-size:0.8rem;">
    Primetrade.ai — Round-0 Data Science Internship Assignment<br>
    Trader Performance × Market Sentiment Analysis
</div>""", unsafe_allow_html=True)

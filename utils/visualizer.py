import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats

def create_numeric_plots_detailed(df, col, log_scale=False):
    clean = df[col].dropna()
    if log_scale and np.issubdtype(clean.dtype, np.number): clean = clean[clean > 0]; prefix = f"Log({col})"
    else: prefix = col
    f1 = px.histogram(clean, x=clean, log_x=log_scale, marginal="box", title=f"Dist: {prefix}", opacity=0.7)
    f2 = px.ecdf(clean, x=clean, log_x=log_scale, title="ECDF")
    try:
        if log_scale: clean = np.log1p(clean)
        (osm, osr), (slope, intercept, r) = stats.probplot(clean, dist="norm")
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=osm, y=osr, mode='markers', name='Data'))
        f3.add_trace(go.Scatter(x=osm, y=slope*osm+intercept, mode='lines', name='Normal', line=dict(color='red')))
        f3.update_layout(title="QQ-Plot")
    except: f3 = px.scatter(title="QQ Error")
    return f1, f2, f3

def create_categorical_plots_detailed(df, col):
    c = df[col].value_counts(); 
    if len(c)>10: c = pd.concat([c.head(10), pd.Series([c.iloc[10:].sum()], index=['Others'])])
    d = c.reset_index(); d.columns = [col, 'Count']
    return px.bar(d, x=col, y='Count', title=f"Top 10: {col}"), px.pie(d, values='Count', names=col, title=f"Pie: {col}")

def create_missing_bar(df):
    m = df.isnull().sum(); m = m[m>0]
    if m.empty: return px.bar(title="No Missing")
    return px.bar(pd.DataFrame({'C':m.index,'V':m.values}), x='V', y='C', orientation='h', title="Missing Count")

def create_missing_matrix(df):
    d = df.sample(min(2000, len(df))) if len(df)>2000 else df
    f = px.imshow(d.isnull(), aspect="auto", color_continuous_scale=[[0,'black'],[1,'#f1c40f']], title="Матрица пропусков (сэмпл)")
    f.update_yaxes(visible=False); return f

def create_nullity_heatmap(corr):
    if corr.empty: return px.imshow([[0]], title="No Data")
    return px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1, title="Nullity Correlation")

# --- OUTLIER PLOTS (MODIFIED) ---
def create_outlier_plots(df, col, mask, lower, upper):
    # Создаем временный DF для покраски
    temp = df[[col]].copy()
    temp['Type'] = np.where(mask, 'Outlier', 'Normal')
    temp['Index'] = temp.index
    
    # Цвета
    colors = {'Normal': '#1f77b4', 'Outlier': '#d62728'}
    
    # 1. Histogram (с покраской) - Оставляем как есть, это удобно
    fig_hist = px.histogram(temp, x=col, color='Type', color_discrete_map=colors, 
                            title="Распределение", opacity=0.7)
    fig_hist.add_vline(x=lower, line_dash="dash", line_color="black")
    fig_hist.add_vline(x=upper, line_dash="dash", line_color="black")
    
    # 2. Scatter vs Index - Оставляем как есть
    fig_scatter = px.scatter(temp, x='Index', y=col, color='Type', color_discrete_map=colors,
                             title="Значение vs Индекс")
    fig_scatter.add_hline(y=lower, line_dash="dash", line_color="black")
    fig_scatter.add_hline(y=upper, line_dash="dash", line_color="black")

    # 3. Boxplot (UPDATED) - Обычный, без разделения по цветам
    # Используем оригинальный df, чтобы показать честный ящик с усами
    fig_box = px.box(df, y=col, title="Boxplot (Standard)")
    
    # Собираем в subplot
    fig = make_subplots(rows=2, cols=2, 
                        specs=[[{"colspan": 2}, None], [{}, {}]],
                        subplot_titles=("Гистограмма (Красный = Выброс)", "Классический Boxplot", "Динамика по индексу"))
    
    # Добавляем трейсы
    for t in fig_hist.data: fig.add_trace(t, row=1, col=1)
    
    # Boxplot trace
    for t in fig_box.data: 
        t.marker.color = '#2c3e50' # Делаем нейтральным цветом
        fig.add_trace(t, row=2, col=1)
        
    for t in fig_scatter.data: fig.add_trace(t, row=2, col=2)
    
    fig.update_layout(height=700, showlegend=True)
    return fig

def create_global_correlation_plot(df):
    num_df = df.select_dtypes(include=['number'])
    if num_df.shape[1] < 2: return px.imshow([[0]], title="Need >1 numeric")
    corr = num_df.corr()
    n_vars = len(corr)
    dynamic_height = max(500, n_vars * 30 + 150)
    cols = corr.columns.tolist()
    short_cols = [c[:20] + '...' if len(str(c)) > 20 else str(c) for c in cols]
    
    fig = px.imshow(corr, x=cols, y=cols, text_auto=".2f" if n_vars < 20 else False, 
                    aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                    title="Глобальная корреляционная матрица")
    fig.update_layout(height=dynamic_height, margin=dict(l=200, b=150, t=50, r=50),
        xaxis=dict(tickmode='array', tickvals=np.arange(n_vars), ticktext=short_cols, tickangle=45),
        yaxis=dict(tickmode='array', tickvals=np.arange(n_vars), ticktext=short_cols))
    return fig

def create_target_corr_plot(corr):
    if corr.empty: return px.bar(title="No Data")
    return px.bar(corr, x='Correlation', y='Feature', orientation='h', title="Top Correlations")

def create_bivariate_plot(df, x_col, y_col, color_col=None):
    if x_col == y_col: return px.histogram(df, x=x_col, color=color_col, title=f"Dist: {x_col}")
    cols = [c for c in [x_col, y_col, color_col] if c]; d = df[cols].dropna()
    if len(d)>5000: d = d.sample(5000)
    xn, yn = pd.api.types.is_numeric_dtype(d[x_col]), pd.api.types.is_numeric_dtype(d[y_col])
    if xn and yn: return px.scatter(d, x=x_col, y=y_col, color=color_col, trendline="ols" if not color_col else None, marginal_x="histogram", marginal_y="histogram", title=f"{y_col} vs {x_col}", opacity=0.7)
    if (xn and not yn) or (not xn and yn): return px.box(d, x=x_col, y=y_col, color=color_col, title=f"Boxplot")
    return px.imshow(pd.crosstab(d[x_col], d[y_col]), text_auto=True, aspect="auto", title="Heatmap")

def create_dim_reduction_plot(res_df, hue_col=None):
    return px.scatter(res_df, x='Component 1', y='Component 2', color=hue_col if hue_col in res_df.columns else None, title="Проекция (2D)", opacity=0.7, template="plotly_white")

def create_scree_plot(var, n_95):
    cum = np.cumsum(var); x = [f"PC{i+1}" for i in range(len(var))]
    f = go.Figure()
    f.add_trace(go.Bar(x=x, y=var, name='Individual'))
    f.add_trace(go.Scatter(x=x, y=cum, name='Cumulative', mode='lines+markers'))
    f.add_hline(y=0.95, line_dash="dash", line_color="green", annotation_text="95%")
    if n_95 <= len(x): f.add_vline(x=n_95-1, line_dash="dash", line_color="green", annotation_text=f"{n_95} Comps")
    f.update_layout(title="Scree Plot", height=350); return f

def create_loadings_plot(load):
    f = px.imshow(load[['PC1','PC2']].T, text_auto=".2f", aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1, title="PCA Loadings")
    f.update_layout(height=350); return f

def create_ts_plots(res):
    if "error" in res: return px.line(title=res['error']), px.line()
    f1 = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=("Dynamics", "Trend", "Seasonal", "Resid"))
    f1.add_trace(go.Scatter(x=res['original'].index, y=res['original'], name='Orig', opacity=0.5), row=1, col=1)
    f1.add_trace(go.Scatter(x=res['rolling_mean'].index, y=res['rolling_mean'], name='Roll', line=dict(color='orange')), row=1, col=1)
    f1.add_trace(go.Scatter(x=res['anomalies'].index, y=res['anomalies'], name='Anom', mode='markers', marker=dict(color='red', symbol='x')), row=1, col=1)
    f1.add_trace(go.Scatter(x=res['trend'].index, y=res['trend'], name='Trend', line=dict(color='green')), row=2, col=1)
    f1.add_trace(go.Scatter(x=res['seasonal'].index, y=res['seasonal'], name='Season', line=dict(color='purple')), row=3, col=1)
    f1.add_trace(go.Scatter(x=res['resid'].index, y=res['resid'], name='Resid', mode='markers'), row=4, col=1)
    f1.update_layout(height=800, title="STL Decomposition")
    f2 = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
    f2.add_trace(go.Bar(y=res['acf'], name='ACF'), row=1, col=1)
    f2.add_trace(go.Bar(y=res['pacf'], name='PACF'), row=1, col=2)
    return f1, f2
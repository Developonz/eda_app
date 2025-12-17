import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats
import textwrap

def _truncate(text, length=30):
    s = str(text)
    return s[:length] + "..." if len(s) > length else s

def _wrap_text(text, width=40):
    """Разбивает текст на строки для тултипа"""
    return "<br>".join(textwrap.wrap(str(text), width=width))

# --- PLOTS ---

def create_numeric_plots_detailed(df, col): # Аргумент log_scale убран
    clean_original = df[col].dropna()
    template = "plotly_white"
    
    # Гистограмма (без log_x)
    f1 = px.histogram(clean_original, x=clean_original, marginal="box", 
                      title=col, opacity=0.8, template=template)
    f1.update_layout(xaxis_title=col, yaxis_title="Count", height=400, margin=dict(l=40, r=40, t=60, b=40))
    
    # ECDF (без log_x)
    f2 = px.ecdf(clean_original, x=clean_original, title="<b>Кумулятивная функция (ECDF)</b>", template=template)
    f2.update_layout(xaxis_title=col, yaxis_title="Probability", height=400, margin=dict(l=40, r=40, t=60, b=40))

    # QQ-Plot
    try:
        data_for_qq = clean_original.copy()
        # Убрана логика логарифмирования (np.log1p)
        
        data_for_qq.replace([np.inf, -np.inf], np.nan, inplace=True)
        data_for_qq.dropna(inplace=True)

        if data_for_qq.nunique() < 2:
            raise ValueError("Недостаточно данных для построения QQ-plot")

        (osm, osr), (slope, intercept, r) = stats.probplot(data_for_qq, dist="norm")
        
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=osm, y=osr, mode='markers', name='Данные', marker=dict(color='#3498db')))
        f3.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode='lines', name='Линия нормы', line=dict(color='red')))
        
        f3.update_layout(title="<b>QQ-Plot</b>",
                        xaxis_title="Теоретические квантили", 
                        yaxis_title="Квантили данных", 
                        template=template, height=400, margin=dict(l=40, r=40, t=60, b=40))

    except Exception as e: 
        f3 = go.Figure()
        f3.update_layout(
            title="<b>QQ-Plot Ошибка</b>", template=template,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{
                "text": f"Не удалось построить график:<br><i>{str(e)}</i>",
                "xref": "paper", "yref": "paper", "showarrow": False, "font": {"size": 12, "color": "red"}
            }]
        )
        
    return f1, f2, f3

def create_categorical_plots_detailed(df, col):
    c = df[col].value_counts()
    if len(c) > 10: 
        c = pd.concat([c.head(10), pd.Series([c.iloc[10:].sum()], index=['Others'])])
    d = c.reset_index()
    d.columns = [col, 'Count']
    
    f1 = px.bar(d, x=col, y='Count', title=f"<b>Top 10:</b> {col}", text_auto=True, template="plotly_white")
    f1.update_traces(marker_color='#3498db')
    f1.update_layout(height=400)
    
    f2 = px.pie(d, values='Count', names=col, title=f"<b>Structure:</b> {col}", template="plotly_white")
    f2.update_traces(textposition='inside', textinfo='percent+label')
    f2.update_layout(height=400)
    
    return f1, f2

def create_missing_bar(df):
    m = df.isnull().sum()
    m = m[m > 0].sort_values()
    if m.empty: return px.bar(title="Пропусков нет", template="plotly_white")
    
    f = px.bar(x=m.values, y=m.index, orientation='h', title="<b>Количество пропусков</b>", text_auto=True, template="plotly_white")
    f.update_traces(marker_color='#e74c3c')
    f.update_layout(xaxis_title="Count", yaxis_title=None, margin=dict(l=150))
    return f

def create_missing_matrix(df):
    d = df.sample(min(3000, len(df))) if len(df) > 3000 else df
    d = d.loc[:, d.isnull().any()]
    
    if d.empty: return px.imshow([[0]], title="Нет пропусков (Clean)")
    
    matrix = d.isnull().astype(int)
    
    f = px.imshow(matrix, aspect="auto", color_continuous_scale=[[0,'#ffffff'],[1,'#2c3e50']], title="<b>Карта пропусков</b> (Черный = NaN)")
    f.update_layout(
        template="plotly_white", 
        coloraxis_showscale=False,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    f.update_yaxes(visible=False, showticklabels=False)
    f.update_xaxes(side="bottom")
    return f

def create_nullity_heatmap(corr):
    if corr.empty: return px.imshow([[0]], title="Нет данных")
    
    cols = corr.columns.tolist()
    short_cols = [_truncate(c, 15) for c in cols]
    n_vars = len(corr)
    
    f = px.imshow(corr, x=cols, y=cols, text_auto=".2f",
                  aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                  title="<b>Корреляция пропусков</b>")
    
    f.update_layout(
        template="plotly_white",
        height=max(400, n_vars * 40),
        margin=dict(l=150, b=150),
        xaxis=dict(tickmode='array', tickvals=np.arange(n_vars), ticktext=short_cols, tickangle=45),
        yaxis=dict(tickmode='array', tickvals=np.arange(n_vars), ticktext=short_cols)
    )
    return f

def create_global_correlation_plot(df):
    num_df = df.select_dtypes(include=['number'])
    if num_df.shape[1] < 2: return px.imshow([[0]], title="Нужно >1 числовой колонки")
    
    corr = num_df.corr()
    cols = corr.columns.tolist()
    short_cols = [_truncate(c, 18) for c in cols]
    n_vars = len(corr)
    
    f = px.imshow(corr, x=cols, y=cols, text_auto=".2f" if n_vars < 15 else False, 
                  aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                  title="<b>Глобальная корреляция</b>")
    
    f.update_layout(
        template="plotly_white",
        height=max(600, n_vars * 35),
        margin=dict(l=200, b=200),
        xaxis=dict(tickmode='array', tickvals=np.arange(n_vars), ticktext=short_cols, tickangle=45),
        yaxis=dict(tickmode='array', tickvals=np.arange(n_vars), ticktext=short_cols)
    )
    return f

def create_target_corr_plot(corr):
    if corr.empty: return px.bar(title="Нет корреляций")
    
    corr = corr.sort_values('Correlation', ascending=True) 
    
    # 1. Подготовка данных
    full_names = corr['Feature'].tolist()
    # Агрессивное сокращение до 15 символов
    short_names = [_truncate(c, 15) for c in full_names]
    # Перенос строк для тултипа
    wrapped_names = [_wrap_text(c, 40) for c in full_names]
    
    f = px.bar(corr, x='Correlation', y='Feature', orientation='h', 
               title="<b>Топ корреляций с Target</b>", text_auto=".2f", 
               template="plotly_white")
    
    f.update_traces(
        marker_color='#34495e',
        customdata=wrapped_names, 
        # Тултип показывает полное имя и точное значение
        hovertemplate='<b>%{customdata}</b><br>Corr: %{x:.4f}<extra></extra>'
    )
    
    f.update_layout(
        yaxis=dict(
            tickmode='array', 
            tickvals=np.arange(len(full_names)), 
            ticktext=short_names,
            title=None, # Убрали подпись Feature
            automargin=True
        ),
        xaxis=dict(
            title=None # Убрали подпись Correlation Coefficient
        ),
        # Фиксируем отступы, чтобы текст точно влез, но график не сжался в нитку
        margin=dict(l=120, r=20, t=40, b=20),
        height=max(400, len(full_names)*45)
    )
    
    return f

def create_bivariate_plot(df, x_col, y_col, color_col=None):
    # Если переменные совпадают — просто строим гистограмму распределения
    if x_col == y_col: 
        return px.histogram(df, x=x_col, color=color_col, title=f"Dist: {x_col}")
    
    # --- ИСПРАВЛЕНИЕ: Убираем дубликаты колонок через set() ---
    # Это предотвращает ошибку, если x_col и color_col совпадают
    cols = list(set([c for c in [x_col, y_col, color_col] if c]))
    
    d = df[cols].dropna()
    
    if len(d) > 5000: 
        d = d.sample(5000)
    
    template = "plotly_white"
    
    # Проверяем типы данных
    xn = pd.api.types.is_numeric_dtype(d[x_col])
    yn = pd.api.types.is_numeric_dtype(d[y_col])
    
    # 1. Число vs Число -> Scatter Plot
    if xn and yn: 
        return px.scatter(d, x=x_col, y=y_col, color=color_col, 
                          trendline="ols" if not color_col else None, 
                          marginal_x="histogram", marginal_y="histogram", 
                          title=f"<b>Scatter:</b> {y_col} vs {x_col}", 
                          opacity=0.7, template=template)
    
    # 2. Число vs Категория -> Boxplot
    if (xn and not yn) or (not xn and yn): 
        return px.box(d, x=x_col, y=y_col, color=color_col, 
                      title=f"<b>Boxplot:</b> {y_col} by {x_col}", 
                      template=template)
    
    # 3. Категория vs Категория -> Heatmap (Crosstab)
    return px.imshow(pd.crosstab(d[x_col], d[y_col]), text_auto=True, aspect="auto", 
                     title=f"<b>Heatmap:</b> {y_col} vs {x_col}", 
                     template=template)

def create_outlier_plots(df, col, mask, lower, upper):
    temp = df[[col]].copy()
    temp['Type'] = np.where(mask, 'Outlier', 'Normal')
    temp['Index'] = temp.index
    colors = {'Normal': '#3498db', 'Outlier': '#e74c3c'}
    template = "plotly_white"
    
    fig_hist = px.histogram(temp, x=col, color='Type', color_discrete_map=colors, title="<b>Распределение</b>", opacity=0.7, template=template)
    fig_hist.add_vline(x=lower, line_dash="dash", line_color="#2c3e50")
    fig_hist.add_vline(x=upper, line_dash="dash", line_color="#2c3e50")
    
    fig_scatter = px.scatter(temp, x='Index', y=col, color='Type', color_discrete_map=colors, title="<b>Значение vs Индекс</b>", template=template)
    fig_scatter.add_hline(y=lower, line_dash="dash", line_color="#2c3e50")
    fig_scatter.add_hline(y=upper, line_dash="dash", line_color="#2c3e50")

    fig_box = px.box(df, y=col, title="<b>Boxplot (Общий)</b>", template=template)
    fig_box.update_traces(marker_color='#34495e') 
    
    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]],
                        subplot_titles=("Гистограмма", "Boxplot", "Динамика"))
    
    for t in fig_hist.data: fig.add_trace(t, row=1, col=1)
    for t in fig_box.data: fig.add_trace(t, row=2, col=1)
    for t in fig_scatter.data: fig.add_trace(t, row=2, col=2)
    
    fig.update_layout(height=700, showlegend=True, template=template)
    return fig

# Functions below remain unchanged but included for completeness
def create_dim_reduction_plot(res_df, hue_col=None):
    return px.scatter(res_df, x='Component 1', y='Component 2', color=hue_col if hue_col in res_df.columns else None, title="<b>Проекция (2D)</b>", opacity=0.8, template="plotly_white")
def create_scree_plot(var, n_95):
    f = go.Figure()
    f.add_trace(go.Bar(y=var, name='Individual', marker_color='#3498db'))
    f.add_trace(go.Scatter(y=np.cumsum(var), name='Cumulative', mode='lines+markers', line_color='#e67e22'))
    f.update_layout(title="<b>Scree Plot</b>", height=350, template="plotly_white")
    return f
def create_loadings_plot(load):
    f = px.imshow(load[['PC1','PC2']].T, text_auto=".2f", aspect="auto", color_continuous_scale='RdBu_r', title="<b>PCA Loadings</b>")
    f.update_layout(height=350, template="plotly_white")
    return f
def create_ts_plots(res):
    if "error" in res: return px.line(title=res['error']), px.line()
    f1 = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=("Dynamics", "Trend", "Seasonal", "Resid"))
    f1.add_trace(go.Scatter(x=res['original'].index, y=res['original'], name='Orig', opacity=0.5, line_color='#3498db'), row=1, col=1)
    f1.add_trace(go.Scatter(x=res['rolling_mean'].index, y=res['rolling_mean'], name='Roll', line=dict(color='#e67e22')), row=1, col=1)
    f1.add_trace(go.Scatter(x=res['anomalies'].index, y=res['anomalies'], name='Anom', mode='markers', marker=dict(color='red', symbol='x')), row=1, col=1)
    f1.add_trace(go.Scatter(x=res['trend'].index, y=res['trend'], name='Trend', line=dict(color='#2ecc71')), row=2, col=1)
    f1.add_trace(go.Scatter(x=res['seasonal'].index, y=res['seasonal'], name='Season', line=dict(color='#9b59b6')), row=3, col=1)
    f1.add_trace(go.Scatter(x=res['resid'].index, y=res['resid'], name='Resid', mode='markers', marker_color='#95a5a6'), row=4, col=1)
    f1.update_layout(height=800, title="<b>STL Decomposition</b>", template="plotly_white")
    f2 = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
    f2.add_trace(go.Bar(y=res['acf'], name='ACF', marker_color='#34495e'), row=1, col=1)
    f2.add_trace(go.Bar(y=res['pacf'], name='PACF', marker_color='#34495e'), row=1, col=2)
    f2.update_layout(template="plotly_white")
    return f1, f2
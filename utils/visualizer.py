import plotly.express as px
import plotly.figure_factory as ff # Нужен для KDE
import plotly.graph_objects as go
import pandas as pd
from dash import dash_table

# --- 1. ГРАФИКИ ДЛЯ ОДНОМЕРНОГО АНАЛИЗА ---

def create_numeric_plots(df, col):
    """
    Строит:
    1. Distplot (Гистограмма + KDE линия)
    2. Boxplot
    """
    # Удаляем NaN для построения графика, иначе distplot упадет
    clean_data = df[col].dropna()
    
    # 1. Histogram + KDE
    # Используем figure_factory, так как это самый надежный способ сделать KDE в Plotly
    hist_data = [clean_data]
    group_labels = ['Распределение']
    
    # Создаем distplot (curve_type='kde' рисует плавную линию)
    fig_hist = ff.create_distplot(hist_data, group_labels, show_hist=True, show_rug=False, 
                                  colors=['#3498db'])
    
    fig_hist.update_layout(title=f"Распределение + KDE: {col}", showlegend=False)
    fig_hist.update_yaxes(title_text="Плотность")
    
    # 2. Box Plot
    fig_box = px.box(df, x=col, title=f"Boxplot: {col}", points="outliers",
                     color_discrete_sequence=['#e74c3c'])
    
    return fig_hist, fig_box

def create_categorical_plots(df, col):
    # (Оставляем как было, код рабочий)
    val_counts = df[col].value_counts().nlargest(20).reset_index()
    val_counts.columns = [col, 'Count']
    fig_bar = px.bar(val_counts, x=col, y='Count', title=f"Частоты: {col}",
                     text='Count', color='Count', color_continuous_scale='Blues')
    fig_pie = px.pie(val_counts, values='Count', names=col, title=f"Доли: {col}", hole=0.3)
    return fig_bar, fig_pie

def calculate_numeric_stats(df, col):
    # (Оставляем как было)
    desc = df[col].describe()
    skew = df[col].skew()
    kurt = df[col].kurt()
    stats_data = [
        {"Metric": "Count", "Value": round(desc['count'], 0)},
        {"Metric": "Mean", "Value": round(desc['mean'], 2)},
        {"Metric": "Median", "Value": round(desc['50%'], 2)},
        {"Metric": "Std Dev", "Value": round(desc['std'], 2)},
        {"Metric": "Min", "Value": desc['min']},
        {"Metric": "Max", "Value": desc['max']},
        {"Metric": "Skewness", "Value": round(skew, 2)},
        {"Metric": "Kurtosis", "Value": round(kurt, 2)},
    ]
    return dash_table.DataTable(
        data=stats_data,
        columns=[{"name": i, "id": i} for i in ["Metric", "Value"]],
        style_cell={'textAlign': 'left'},
        style_header={'fontWeight': 'bold', 'backgroundColor': '#f8f9fa'}
    )

# --- 2. ГРАФИКИ ДЛЯ ОБЗОРА (НОВЫЕ) ---

def create_missing_matrix(df):
    """
    Строит матрицу пропусков (аналог missingno.matrix).
    Черный цвет = данные есть, Белый = пропуск.
    """
    # Создаем бинарную матрицу (0 - пропуск, 1 - значение)
    # Используем slice, если строк слишком много (>1000), чтобы браузер не завис
    display_df = df if len(df) < 2000 else df.sample(2000)
    
    binary_matrix = display_df.isnull()
    
    fig = px.imshow(binary_matrix, 
                    title="Матрица пропущенных значений (Желтый = Пропуск)",
                    labels=dict(x="Переменные", y="Строки", color="Пропуск"),
                    color_continuous_scale=[[0, 'black'], [1, 'yellow']], # Черный - есть данные, Желтый - нет
                    aspect="auto")
    
    # Убираем подписи оси Y, так как строк может быть много
    fig.update_yaxes(visible=False)
    return fig

# --- 3. ГРАФИКИ ДЛЯ ВЗАИМОСВЯЗЕЙ (ОБНОВЛЕННЫЕ) ---

def create_correlation_heatmap(df):
    # (Оставляем как было)
    df_numeric = df.select_dtypes(include=['number'])
    if df_numeric.shape[1] < 2:
        return px.imshow([[0]], title="Мало данных")
    corr_matrix = df_numeric.corr(numeric_only=True).round(2)
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                    color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                    title="Матрица корреляций")
    return fig

def create_scatter_plot(df, x_col, y_col):
    # (Оставляем как было, можно добавить color)
    if x_col not in df.columns or y_col not in df.columns:
        return px.scatter(title="Выберите переменные")
    
    # Авто-определение цвета
    color_col = None
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        if df[col].nunique() <= 10:
            color_col = col
            break
            
    fig = px.scatter(df, x=x_col, y=y_col, color=color_col,
                     title=f"{x_col} vs {y_col}", template="plotly_white")
    return fig

def create_pairplot(df):
    """
    Строит Pairplot (Scatter Matrix) для числовых переменных.
    Ограничиваем 5-ю переменными, чтобы не повесить браузер.
    """
    num_cols = df.select_dtypes(include=['number']).columns
    
    # Берем топ-5 числовых колонок для pairplot
    cols_to_plot = num_cols[:5]
    
    # Пытаемся найти колонку для цвета (целевую переменную), например 'Survived' или 'target'
    color_col = None
    if 'Survived' in df.columns: color_col = 'Survived'
    elif 'target' in df.columns: color_col = 'target'
    elif 'class' in df.columns: color_col = 'class'
    
    fig = px.scatter_matrix(df, dimensions=cols_to_plot, color=color_col,
                            title="Pairplot (Первые 5 числовых признаков)",
                            height=800) # Делаем повыше
    fig.update_traces(diagonal_visible=False) # Убираем диагональ, чтобы не дублировать инфу
    return fig
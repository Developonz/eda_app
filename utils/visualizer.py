import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from dash import html, dash_table

def create_numeric_plots(df, col):
    """Строит графики для числовой переменной"""
    
    # 1. Гистограмма с KDE (распределение)
    fig_hist = px.histogram(df, x=col, marginal="box", title=f"Распределение: {col}",
                            color_discrete_sequence=['#3498db'])
    
    # 2. Box Plot (для поиска выбросов) - делаем вертикальным для разнообразия
    fig_box = px.box(df, y=col, title=f"Boxplot: {col}", points="outliers",
                     color_discrete_sequence=['#e74c3c'])
    
    return fig_hist, fig_box

def create_categorical_plots(df, col):
    """Строит графики для категориальной переменной"""
    
    # Считаем частоты (берем топ 20 значений, чтобы график не ломался на уникальных ID)
    val_counts = df[col].value_counts().nlargest(20).reset_index()
    val_counts.columns = [col, 'Count']
    
    # 1. Bar Chart
    fig_bar = px.bar(val_counts, x=col, y='Count', title=f"Частоты: {col}",
                     text='Count', color='Count', color_continuous_scale='Blues')
    
    # 2. Pie Chart
    fig_pie = px.pie(val_counts, values='Count', names=col, title=f"Доли: {col}",
                     hole=0.3)
    
    return fig_bar, fig_pie

def calculate_numeric_stats(df, col):
    """Возвращает карточку со статистикой для числа"""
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


def create_correlation_heatmap(df):
    """Строит тепловую карту корреляций Пирсона"""
    # Оставляем только числовые колонки
    df_numeric = df.select_dtypes(include=['number'])
    
    if df_numeric.shape[1] < 2:
        return px.imshow([[0]], title="Недостаточно числовых данных для корреляции")

    # Считаем корреляцию
    corr_matrix = df_numeric.corr(numeric_only=True).round(2)
    
    # Рисуем Heatmap
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                    color_continuous_scale='RdBu_r', # Красный-Синий (Red-Blue reverse)
                    zmin=-1, zmax=1, # Фиксируем шкалу от -1 до 1
                    title="Матрица корреляций (Pearson)")
    return fig

def create_scatter_plot(df, x_col, y_col, color_col=None):
    """Строит диаграмму рассеяния"""
    if x_col not in df.columns or y_col not in df.columns:
        return px.scatter(title="Выберите переменные")
    
    # Пытаемся автоматически определить, раскрашивать ли точки
    # Если color_col не передан, попробуем найти категориальную колонку с < 10 уник. значениями (напр. Sex/Survived)
    if color_col is None:
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            if df[col].nunique() <= 10:
                color_col = col
                break
    
    fig = px.scatter(df, x=x_col, y=y_col, color=color_col,
                     title=f"Зависимость {x_col} от {y_col}",
                     trendline="ols" if pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col]) else None, # Линия тренда
                     template="plotly_white")
    return fig
from dash import html, dcc
import dash_bootstrap_components as dbc
from utils.visualizer import create_correlation_heatmap

def render_interactions_tab(df):
    """
    Макет вкладки взаимосвязей:
    1. Heatmap (сверху)
    2. Controls для Scatter Plot (выбор осей X и Y)
    3. Сам Scatter Plot
    """
    
    # 1. Готовим Heatmap сразу (он статичен для датасета)
    heatmap_fig = create_correlation_heatmap(df)
    
    # 2. Опции для выпадающих списков (все колонки)
    all_columns = [{'label': col, 'value': col} for col in df.columns]
    
    # Попробуем найти разумные дефолтные значения (первые две числовые колонки)
    numeric_cols = df.select_dtypes(include=['number']).columns
    default_x = numeric_cols[0] if len(numeric_cols) > 0 else df.columns[0]
    default_y = numeric_cols[1] if len(numeric_cols) > 1 else df.columns[1]

    layout = html.Div([
        # Блок Корреляции
        dbc.Row([
            dbc.Col(html.H4("Матрица корреляций"), width=12),
            dbc.Col(dcc.Graph(figure=heatmap_fig), width=12)
        ], className="mb-5"),
        
        html.Hr(),
        
        # Блок Диаграммы рассеяния
        dbc.Row([
            dbc.Col(html.H4("Анализ зависимостей (Scatter Plot)"), width=12),
        ], className="mb-3"),
        
        dbc.Row([
            # Контролы слева
            dbc.Col([
                html.Label("Выберите ось X:"),
                dcc.Dropdown(id='scatter-x', options=all_columns, value=default_x, clearable=False),
                
                html.Br(),
                
                html.Label("Выберите ось Y:"),
                dcc.Dropdown(id='scatter-y', options=all_columns, value=default_y, clearable=False),
            ], width=3),
            
            # График справа
            dbc.Col([
                dcc.Graph(id='scatter-plot')
            ], width=9)
        ])
    ])
    
    return layout
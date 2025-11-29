from dash import html, dcc
import dash_bootstrap_components as dbc
from utils.analyzer import check_normality

def render_analysis_tab(df):
    """
    Генерирует макет вкладки анализа.
    Содержит Dropdown для выбора колонки и пустой контейнер для графиков.
    """
    columns = [{'label': col, 'value': col} for col in df.columns]
    
    layout = html.Div([
        dbc.Row([
            dbc.Col([
                html.H5("Выберите переменную для анализа:"),
                dcc.Dropdown(
                    id='column-selector',
                    options=columns,
                    value=df.columns[0], # Значение по умолчанию — первая колонка
                    clearable=False,
                    style={'color': 'black'} 
                )
            ], width=6),
        ], className="mb-4"),
        
        # Сюда callback будет вставлять графики
        html.Div(id='analysis-content-area')
    ])
    
    return layout
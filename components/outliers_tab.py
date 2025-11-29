from dash import html, dcc
import dash_bootstrap_components as dbc

def render_outliers_tab(df):
    """
    Макет вкладки работы с выбросами.
    """
    # Только числовые колонки подходят для выбросов
    numeric_cols = df.select_dtypes(include=['number']).columns
    
    if len(numeric_cols) == 0:
        return dbc.Alert("В датасете нет числовых колонок для анализа выбросов.", color="warning")

    options = [{'label': col, 'value': col} for col in numeric_cols]

    layout = html.Div([
        dbc.Row([
            # Левая колонка: Управление
            dbc.Col([
                html.H4("Поиск и удаление выбросов"),
                html.P("Используется метод межквартильного размаха (IQR). Значения за пределами 1.5 IQR считаются аномалиями.", className="text-muted small"),
                
                html.Label("Выберите колонку:"),
                dcc.Dropdown(
                    id='outlier-column-selector',
                    options=options,
                    value=numeric_cols[0],
                    clearable=False,
                    className="mb-3"
                ),
                
                # Карточка с информацией
                dbc.Card([
                    dbc.CardHeader("Статистика выбросов"),
                    dbc.CardBody([
                        html.Div(id='outlier-stats-content'), # Сюда прилетят цифры через callback
                    ])
                ], color="light", className="mb-3"),
                
                # Кнопка удаления
                dbc.Button(
                    "🗑 Удалить выбросы", 
                    id="btn-remove-outliers", 
                    color="danger", 
                    outline=True, 
                    className="w-100",
                    n_clicks=0
                ),
                html.Div(id='removal-status', className="mt-2") # Сообщение об успехе
                
            ], width=4),
            
            # Правая колонка: График
            dbc.Col([
                dcc.Graph(id='outlier-graph')
            ], width=8)
        ])
    ])
    
    return layout
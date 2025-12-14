from dash import html, dcc
import dash_bootstrap_components as dbc

def render_univariate_tab(df):
    cols = [{'label': c, 'value': c} for c in df.columns]
    
    return html.Div([
        # Панель управления
        dbc.Card([dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Выберите переменную", className="fw-bold"), 
                    dcc.Dropdown(id='uni-col', options=cols, value=cols[0]['value'] if cols else None, clearable=False)
                ], width=6),
                
                dbc.Col([
                    html.Div([
                        html.Label("Опции отображения", className="fw-bold me-2"),
                        # Info Tooltip
                        html.Span("ℹ️", id="log-info", style={"cursor": "pointer", "fontSize": "1.2rem"}),
                        dbc.Tooltip(
                            "Логарифмирование 'сжимает' большие значения. Полезно для данных с сильным разбросом (зарплаты, цены). Внимание: значения <= 0 будут скрыты.",
                            target="log-info",
                        ),
                    ]),
                    dbc.Checklist(options=[{"label":"Log Scale (Логарифмическая шкала)","value":"log"}], value=[], id="uni-log-switch", switch=True, className="mt-2")
                ], width=6)
            ])
        ])], className="mb-4 shadow-sm border-0"),
        
        dcc.Loading(html.Div(id='uni-content'))
    ])
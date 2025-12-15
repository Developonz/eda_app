from dash import html, dcc
import dash_bootstrap_components as dbc

# Хелпер для создания заголовка с подсказкой
def make_title_with_info(title, info_id, tooltip_text):
    return html.Div([
        html.Span(title, className="fw-bold me-2"),
        html.Span("ℹ️", id=info_id, style={"cursor": "pointer", "fontSize": "1rem", "color": "#17a2b8"}),
        dbc.Tooltip(tooltip_text, target=info_id, placement="right"),
    ], className="d-flex align-items-center mb-2")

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
                        make_title_with_info("Опции отображения", "log-info", "Логарифмирование 'сжимает' большие значения. Полезно для данных с сильным разбросом (зарплаты, цены).")
                    ]),
                    dbc.Checklist(options=[{"label":"Log Scale (Логарифмическая шкала)","value":"log"}], value=[], id="uni-log-switch", switch=True, className="mt-2")
                ], width=6)
            ])
        ])], className="mb-4 shadow-sm border-0"),
        
        # Блок автоматических выводов (Новый!)
        dbc.Card([
            dbc.CardHeader("🤖 Анализ распределения (AI Assistant)"),
            dbc.CardBody(
                # Сюда callback будет писать текст
                dcc.Markdown(id='uni-insight-text', children="Выберите колонку для анализа...")
            )
        ], className="mb-4 shadow-sm border-primary", inverse=False),

        dcc.Loading(html.Div(id='uni-content'))
    ])
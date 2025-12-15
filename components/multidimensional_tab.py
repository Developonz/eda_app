from dash import html, dcc
import dash_bootstrap_components as dbc
from components.univariate_tab import make_title_with_info # Импортируем хелпер

def render_multidimensional_tab(df):
    cat = [{'label':c,'value':c} for c in df.select_dtypes(include=['object','category','bool']).columns]
    
    return html.Div([
        # 1. GLOBAL CORRELATION
        dbc.Card([
            dbc.CardHeader(
                make_title_with_info("🌐 Глобальная корреляция", "corr-info", "Показывает, как сильно связаны числовые переменные. Красный = сильная прямая связь, Синий = сильная обратная. Кликните на ячейку, чтобы увидеть детали!")
            ),
            dbc.CardBody([
                dcc.Loading(
                    # Важно: clickData позволит ловить клики
                    dcc.Graph(id='global-corr-graph') 
                ),
                html.Hr(),
                html.H5("Детальный анализ связи (Кликните на карту выше)", className="text-muted mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Loading(dcc.Graph(id='corr-detail-plot')), width=8),
                    dbc.Col(dbc.Card([
                        dbc.CardHeader("🤖 AI Insight"),
                        dbc.CardBody(dcc.Markdown(id='corr-detail-text', children="Жду вашего выбора..."))
                    ], color="light", inverse=False), width=4)
                ])
            ])
        ], className="mb-4 shadow-sm"),

        # 2. PCA / t-SNE (Оставляем как было, добавляем только тултип)
        html.H4("🧬 Проекция (PCA / t-SNE)"),
        dbc.Card([dbc.CardHeader(make_title_with_info("Параметры проекции", "pca-info", "Методы снижения размерности. Помогают увидеть кластеры (группы) похожих объектов на плоскости.")),
            dbc.CardBody([
            dbc.Row([
                dbc.Col([html.Label("Method"), dbc.RadioItems(id='multi-method', options=[{'label':'PCA','value':'PCA'},{'label':'t-SNE','value':'t-SNE'}], value='PCA', inline=True)], width=4),
                dbc.Col([html.Label("Color"), dcc.Dropdown(id='multi-hue', options=cat, placeholder="Select...")], width=4),
                dbc.Col(dbc.Button("Run Projection", id='btn-multi-run', color="primary", className="mt-4"), width=4)
            ])
        ])], className="mb-3"),
        
        dcc.Loading(html.Div(id='multi-res-area'))
    ])
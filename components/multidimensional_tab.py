from dash import html, dcc
import dash_bootstrap_components as dbc

# Вспомогательная функция для подсказок (дублируем для надежности)
def make_title_with_info(title, info_id, tooltip_text):
    return html.Div([
        html.Span(title, className="fw-bold me-2"),
        html.Span("ℹ️", id=info_id, style={"cursor": "pointer", "fontSize": "1rem", "color": "#17a2b8"}),
        dbc.Tooltip(tooltip_text, target=info_id, placement="right"),
    ], className="d-flex align-items-center mb-2")

def render_multidimensional_tab(df):
    cat = [{'label':c,'value':c} for c in df.select_dtypes(include=['object','category','bool']).columns]
    
    return html.Div([
        # 1. GLOBAL CORRELATION
        dbc.Card([
            dbc.CardHeader(
                make_title_with_info(
                    "🌐 Глобальная корреляция", 
                    "corr-help", 
                    "Тепловая карта Пирсона. Показывает линейную связь. Красный = прямая, Синий = обратная. Белый = нет связи. Мультиколлинеарность (красные квадраты вне диагонали) вредна для линейных моделей."
                )
            ),
            dbc.CardBody([
                dcc.Loading(
                    # ID используется в callback для clickData
                    dcc.Graph(id='global-corr-graph') 
                ),
                html.Hr(),
                html.H5("🔍 Детальный анализ связи (Кликните на ячейку карты)", className="text-muted mb-3"),
                dbc.Row([
                    dbc.Col(dcc.Loading(dcc.Graph(id='corr-detail-plot')), width=8),
                    dbc.Col(dbc.Card([
                        dbc.CardHeader("🤖 AI Insight"),
                        dbc.CardBody(dcc.Markdown(id='corr-detail-text', children="Выберите пару переменных на карте выше..."))
                    ], color="light", inverse=False, className="h-100"), width=4)
                ])
            ])
        ], className="mb-4 shadow-sm"),

        # 2. PCA / t-SNE
        html.H4("🧬 Проекция (PCA / t-SNE)"),
        dbc.Card([
            dbc.CardHeader(
                make_title_with_info(
                    "Параметры проекции", 
                    "proj-help", 
                    "Методы снижения размерности сжимают все ваши колонки в 2D точки. PCA сохраняет глобальную структуру (дисперсию), t-SNE — локальную (соседей). Полезно для поиска кластеров."
                )
            ),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([html.Label("Method"), dbc.RadioItems(id='multi-method', options=[{'label':'PCA','value':'PCA'},{'label':'t-SNE','value':'t-SNE'}], value='PCA', inline=True)], width=4),
                    dbc.Col([html.Label("Color (Раскрасить по...)"), dcc.Dropdown(id='multi-hue', options=cat, placeholder="Select...")], width=4),
                    dbc.Col(dbc.Button("Run Projection", id='btn-multi-run', color="primary", className="mt-4 w-100"), width=4)
                ])
            ])
        ], className="mb-3"),
        
        dcc.Loading(html.Div(id='multi-res-area'))
    ])
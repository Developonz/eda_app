from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
from utils.analyzer import get_dataset_overview, get_variables_summary, generate_quick_observations

def render_overview_tab(df):
    metrics = get_dataset_overview(df)
    summary_df = get_variables_summary(df)
    
    # Генерация умных наблюдений
    raw_obs = generate_quick_observations(df)
    
    # Превращаем словарь наблюдений в красивые Alert'ы
    obs_elements = []
    for o in raw_obs:
        color = o['type'] # danger, warning, info, success
        obs_elements.append(
            dbc.Alert(o['msg'], color=color, className="mb-2 p-2", style={"fontSize": "0.9rem"})
        )

    def create_kpi(title, value, color, icon):
        return dbc.Col(dbc.Card([dbc.CardBody([dbc.Row([
            dbc.Col(html.I(className=icon), width=3, style={'fontSize': '2rem', 'color': color}),
            dbc.Col([html.H4(value, className="mb-0"), html.Small(title, className="text-muted")], width=9)
        ], align="center")])], className="shadow-sm h-100"), width=12, sm=6, md=4, lg=4, className="mb-3")

    kpi = dbc.Row([
        create_kpi("Строк", f"{metrics['rows']:,}", "#0d6efd", "bi bi-table"),
        create_kpi("Столбцов", metrics['cols'], "#0d6efd", "bi bi-columns"),
        create_kpi("Дубликаты", metrics['duplicates'], "#ffc107" if metrics['duplicates'] > 0 else "#198754", "bi bi-files"),
    ], className="mb-2")

    # --- НОВЫЙ БЛОК: Тип данных ---
    dataset_type_card = dbc.Card([
        dbc.CardHeader("⚙️ Настройки контекста"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Тип данных (влияет на подсказки):", className="fw-bold"),
                    dcc.Dropdown(
                        id='dataset-type-selector',
                        options=[
                            {'label': '📋 Стандартный (Cross-sectional)', 'value': 'standard'},
                            {'label': '⏳ Временной ряд (Time Series)', 'value': 'ts'},
                            {'label': '🏭 Панельные данные (Multi-entity)', 'value': 'panel'}
                        ],
                        value='standard',
                        clearable=False
                    )
                ], width=6),
                dbc.Col([
                    html.Div(id='ts-col-selector-container', style={'display': 'none'}, children=[
                        html.Label("Колонка времени:", className="fw-bold"),
                        dcc.Dropdown(id='global-time-col', options=[{'label': c, 'value': c} for c in df.columns], placeholder="Выберите дату...")
                    ])
                ], width=6)
            ])
        ])
    ], className="mb-4 shadow-sm")

    obs_card = dbc.Card([
        dbc.CardHeader("💡 Автоматические наблюдения"), 
        dbc.CardBody(obs_elements) # Теперь тут цветные алерты
    ], className="mb-4 shadow-sm")

    # (Старый код: Изменение типов, Пример данных, Словарь - оставляем без изменений)
    type_change = dbc.Card([dbc.CardHeader("🛠 Изменение типов"), dbc.CardBody([
        dbc.Row([
            dbc.Col([html.Label("Колонка"), dcc.Dropdown(id='ov-type-col', options=[{'label':c,'value':c} for c in df.columns])], width=4),
            dbc.Col([html.Label("Новый тип"), dcc.Dropdown(id='ov-type-target', options=[{'label':k,'value':v} for k,v in [('Int','int'),('Float','float'),('String','str'),('Datetime','datetime'),('Bool','bool')]])], width=4),
            dbc.Col([html.Label("Действие"), dbc.Button("Применить", id='btn-ov-type-apply', color="primary", className="w-100")], width=4)
        ], align="end"), html.Div(id='ov-type-msg', className="mt-2 small")
    ])], className="mb-4 shadow-sm")

    head = dbc.Card([dbc.CardHeader("Пример данных"), dbc.CardBody(dbc.Table.from_dataframe(df.head(), striped=True, bordered=True, hover=True, responsive=True))], className="mb-4 shadow-sm")

    dic = dbc.Card([dbc.CardHeader("Словарь"), dbc.CardBody([
        dash_table.DataTable(data=summary_df.to_dict('records'), columns=[{"name": i, "id": i} for i in summary_df.columns],
                             page_action='none', fixed_rows={'headers': True}, style_table={'height': '500px', 'overflowY': 'auto'},
                             style_cell={'textAlign': 'left', 'padding': '10px'}, style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold'})
    ])], className="mb-4 shadow-sm")

    return html.Div([kpi, dataset_type_card, obs_card, type_change, head, dic])
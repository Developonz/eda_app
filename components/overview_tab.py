from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
from utils.analyzer import get_dataset_overview, get_variables_summary, generate_quick_observations

def render_overview_tab(df):
    metrics = get_dataset_overview(df)
    summary_df = get_variables_summary(df)
    all_cols_options = [{'label': c, 'value': c} for c in df.columns]

    # --- KPI и Наблюдения (без изменений) ---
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

    raw_obs = generate_quick_observations(df)
    obs_elements = [dbc.Alert(o['msg'], color=o['type'], className="mb-2 p-2", style={"fontSize": "0.9rem"}) for o in raw_obs]
    obs_card = dbc.Card([dbc.CardHeader("💡 Автоматические наблюдения"), dbc.CardBody(obs_elements)], className="mb-4 shadow-sm")

    # --- Настройки контекста (без изменений) ---
    dataset_type_card = dbc.Card([dbc.CardHeader("⚙️ Настройки контекста"), dbc.CardBody([
        dbc.Row([
            dbc.Col([html.Label("Тип данных:", className="fw-bold"), dcc.Dropdown(id='dataset-type-selector', options=[{'label': '📋 Стандартный', 'value': 'standard'}, {'label': '⏳ Временной ряд', 'value': 'ts'}, {'label': '🏭 Панельные', 'value': 'panel'}], value='standard', clearable=False)], width=6),
            dbc.Col([html.Div(id='ts-col-selector-container', style={'display': 'none'}, children=[html.Label("Колонка времени:", className="fw-bold"), dcc.Dropdown(id='global-time-col', options=all_cols_options, placeholder="Выберите дату...")])], width=6)
        ])
    ])], className="mb-4 shadow-sm")

    # --- ВОЗВРАЩАЕМ ОТДЕЛЬНУЮ КАРТОЧКУ "ИЗМЕНЕНИЕ ТИПОВ" ---
    type_change_card = dbc.Card([
        dbc.CardHeader("🛠 Изменение типов данных"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Колонка", className="fw-bold"),
                    dcc.Dropdown(id='ov-type-col', options=all_cols_options)
                ], width=4),
                dbc.Col([
                    html.Label("Новый тип", className="fw-bold"),
                    dcc.Dropdown(id='ov-type-target', options=[
                        {'label': 'Целое (Int)', 'value': 'int'},
                        {'label': 'Дробное (Float)', 'value': 'float'},
                        {'label': 'Текст (String)', 'value': 'str'},
                        {'label': 'Дата/Время (Datetime)', 'value': 'datetime'},
                        {'label': 'Логическое (Bool)', 'value': 'bool'}
                    ])
                ], width=4),
                dbc.Col([
                    html.Label("Действие", className="fw-bold text-white"), # Пустой label для выравнивания
                    dbc.Button("Применить", id='btn-ov-type-apply', color="primary", className="w-100")
                ], width=4, className="d-flex flex-column justify-content-end")
            ], align="end"),
            html.Div(id='ov-type-msg', className="mt-2 small")
        ])
    ], className="mb-4 shadow-sm")

    # --- СЛОВАРЬ (ПРОСТО ТАБЛИЦА ДЛЯ ЧТЕНИЯ) ---
    dictionary_card = dbc.Card([
        dbc.CardHeader("📖 Словарь переменных"),
        dbc.CardBody([
            dash_table.DataTable(
                data=summary_df.to_dict('records'),
                columns=[{"name": i, "id": i} for i in summary_df.columns],
                page_action='none',
                fixed_rows={'headers': True},
                style_table={'height': '500px', 'overflowY': 'auto'},
                style_cell={'textAlign': 'left', 'padding': '10px'},
                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold'},
            )
        ])
    ], className="mb-4 shadow-sm")

    # --- Пример данных (без изменений) ---
    head = dbc.Card([dbc.CardHeader("Пример данных"), dbc.CardBody(dbc.Table.from_dataframe(df.head(), striped=True, bordered=True, hover=True, responsive=True))], className="mb-4 shadow-sm")

    return html.Div([kpi, dataset_type_card, obs_card, type_change_card, dictionary_card, head])
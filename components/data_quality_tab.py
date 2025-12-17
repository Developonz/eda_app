from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
from utils.visualizer import create_missing_bar, create_missing_matrix, create_nullity_heatmap
from utils.analyzer import get_nullity_correlation

def make_title_with_info(title, info_id, tooltip_text):
    return html.Div([
        html.Span(title, className="fw-bold me-2"),
        html.Span("(i)", id=info_id, style={"cursor": "pointer", "fontSize": "0.9rem", "color": "#17a2b8"}),
        dbc.Tooltip(tooltip_text, target=info_id, placement="right"),
    ], className="d-flex align-items-center mb-2")

def render_data_quality_tab(df):
    all_cols = [{'label': c, 'value': c} for c in df.columns]
    num_cols = [{'label': c, 'value': c} for c in df.select_dtypes(include=['number']).columns]
    mis_s = df.isnull().sum()
    mis_list = [{'label': c, 'value': c} for c in mis_s[mis_s > 0].index]
    has_mis = len(mis_list) > 0
    def_mis = mis_list[0]['value'] if has_mis else None

    dedup_modal = dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle("Обнаружены дубликаты")),
        dbc.ModalBody([
            html.Div(id='dedup-msg-body', className="mb-3"),
            dash_table.DataTable(
                id='dedup-preview-table',
                page_size=10,
                style_table={'overflowX': 'auto', 'maxHeight': '400px', 'overflowY': 'auto'},
                style_cell={'textAlign': 'left', 'padding': '5px', 'fontSize': '12px'},
                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold'},
                data=[], columns=[]
            ),
            dbc.Alert("Внимание: Это действие удалит выбранные строки из набора данных.", color="warning", className="mt-3")
        ]),
        dbc.ModalFooter([
            dbc.Button("Отмена", id="btn-dedup-cancel", className="ms-auto", n_clicks=0),
            dbc.Button("Удалить дубликаты", id="btn-dedup-confirm", color="danger", className="ms-2", n_clicks=0)
        ])
    ], id="modal-dedup", size="lg", is_open=False)

    struct = dbc.Card([
        dbc.CardHeader("Структура и управление"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Div([
                        html.H6("Переименовать столбец", className="fw-bold"),
                        dcc.Dropdown(id='mgmt-rename-col', options=all_cols, placeholder="Выберите столбец..."),
                        dbc.Input(id='mgmt-new-name', placeholder="Новое имя...", className="mt-2"),
                    ]),
                    dbc.Button("Переименовать", id='btn-rename', color="dark", className="mt-3 w-100")
                ], width=4, className="d-flex flex-column justify-content-between"),

                dbc.Col([
                    html.Div([
                        html.H6(f"Всего дублей: {df.duplicated().sum()}", className="fw-bold", id='dup-count-header'),
                        html.Small("Искать совпадения по столбцам:"),
                        dcc.Dropdown(id='dup-cols', options=all_cols, multi=True, placeholder="По всем (default)..."),
                    ]),
                    dbc.Button("Найти и просмотреть", id='btn-dedup-check', color="warning", className="mt-3 w-100"),
                    dedup_modal
                ], width=4, className="d-flex flex-column justify-content-between border-start border-end"),

                dbc.Col([
                    html.Div([
                        html.H6("Массовое удаление", className="fw-bold"),
                        dcc.Dropdown(id='mgmt-drop-col', options=all_cols, multi=True, placeholder="Выберите столбцы..."),
                    ]),
                    dbc.Button("Удалить выбранные", id='btn-drop', color="danger", className="mt-3 w-100")
                ], width=4, className="d-flex flex-column justify-content-between"),
            ])
        ])
    ], className="mb-4 shadow-sm border-0")

    mis_ui = dbc.Card([
        dbc.CardHeader(
            make_title_with_info("Анализ пропусков", "miss-help", "Nullity Correlation показывает связь факта пропуска в одной колонке с другой.")
        ),
        dbc.CardBody([
            dbc.Row([
                dbc.Col(dcc.Graph(figure=create_missing_bar(df), style={'height':'300px'}), width=6),
                dbc.Col(dcc.Graph(figure=create_nullity_heatmap(get_nullity_correlation(df)), style={'height':'300px'}), width=6)
            ], className="mb-3"),

            html.H6("Матрица пропусков", className="mt-3 fw-bold text-muted"),
            dcc.Graph(figure=create_missing_matrix(df), style={'height':'250px'}, id='missing-matrix-graph'),
            html.Hr(),

            dbc.Tabs([
                dbc.Tab(label="Простое заполнение", children=[
                    dbc.Row([
                        dbc.Col(dcc.Dropdown(id='imp-s-col', options=mis_list, value=def_mis, placeholder="Столбец..."), width=4),
                        dbc.Col(dcc.Dropdown(id='imp-s-strat', options=[{'label':k,'value':v} for k,v in [('Удалить строки (Drop)','drop'),('Заполнить Средним','mean'),('Заполнить Медианой','median'),('Заполнить Константой','value')]], value='mean'), width=4),
                        dbc.Col(dbc.Input(id='imp-s-val', placeholder="Значение...", disabled=True), width=4)
                    ], className="mt-3"),
                    dbc.Button("Применить", id='btn-imp-s', color="primary", className="mt-3")
                ]),

                dbc.Tab(label="Групповое заполнение", children=[
                    dbc.Row([
                        dbc.Col(dcc.Dropdown(id='imp-g-tgt', options=mis_list, value=def_mis, placeholder="Где заполнять (Target)"), width=4),
                        dbc.Col(dcc.Dropdown(id='imp-g-by', options=all_cols, placeholder="По чему группировать (Group By)"), width=4),
                        dbc.Col(dcc.Dropdown(id='imp-g-st', options=[{'label':'Среднее','value':'mean'},{'label':'Медиана','value':'median'}], value='mean'), width=4)
                    ], className="mt-3"),
                    dbc.Button("Применить (Группировка)", id='btn-imp-g', color="info", className="mt-3 text-white")
                ])
            ], className="mt-2")
        ])
    ], className="mb-4 shadow-sm border-0", style={'display':'block' if has_mis else 'none'})

    hid = html.Div(style={'display':'none'}, children=[dcc.Dropdown(id='imp-s-col'), dcc.Dropdown(id='imp-s-strat'), dbc.Input(id='imp-s-val'), dbc.Button(id='btn-imp-s'), dcc.Dropdown(id='imp-g-tgt'), dcc.Dropdown(id='imp-g-by'), dcc.Dropdown(id='imp-g-st'), dbc.Button(id='btn-imp-g')]) if not has_mis else html.Div()

    out_ui = dbc.Card([
        dbc.CardHeader(
            make_title_with_info("Диагностика и Лечение Выбросов", "out-help", "IQR (1.5 размаха) подходит для большинства данных. Z-Score (3 сигмы) — только для нормальных распределений.")
        ),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("1. Выберите колонку", className="fw-bold"),
                    dcc.Dropdown(id='out-col', options=num_cols, value=num_cols[0]['value'] if num_cols else None, clearable=False),

                    html.Label("2. Параметры поиска", className="mt-3 fw-bold"),
                    dbc.RadioItems(id='out-method', options=[{'label':'IQR (1.5)','value':'iqr'},{'label':'Z-Score (3.0)','value':'zscore'}], value='iqr', inline=True, className="mb-2"),
                    dbc.InputGroup([
                        dbc.InputGroupText("Порог"),
                        dbc.Input(id='out-threshold', type='number', value=3.0, step=0.1)
                    ]),

                    dbc.Alert(id='out-stats', color="light", className="mt-3 border text-center", style={"fontSize": "0.9rem"}),

                    html.Label("3. Метод исправления", className="mt-3 fw-bold"),
                    dbc.RadioItems(id='out-action', options=[
                        {'label':'Винзоризация (Сжатие)','value':'clip'},
                        {'label':'Замена Медианой','value':'median'},
                        {'label':'В NaN','value':'nan'},
                        {'label':'Удалить строки','value':'drop'}
                    ], value='clip', className="mb-3"),

                    dbc.Button("Применить исправление", id='btn-out-apply', color="danger", className="w-100 shadow-sm")
                ], width=3, className="border-end"),

                dbc.Col([
                    dcc.Loading(dcc.Graph(id='out-graph', style={'height':'650px'}))
                ], width=9)
            ]),

            html.Hr(),
            html.H6("Предпросмотр выбросов (Топ 50 строк)", className="mb-3"),
            dash_table.DataTable(
                id='out-table-preview',
                page_size=10,
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'left', 'padding': '8px', 'fontFamily': 'sans-serif'},
                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold', 'borderBottom': '2px solid #dee2e6'}
            )
        ])
    ], style={'display':'block' if num_cols else 'none'}, className="mb-4 shadow-sm border-0")

    return html.Div([
        html.H4("Управление качеством данных", className="mb-3"),
        struct,
        dbc.Alert("Пропусков в данных не найдено.", color="success", className="shadow-sm", style={'display':'none' if has_mis else 'block'}),
        mis_ui, hid, out_ui
    ])
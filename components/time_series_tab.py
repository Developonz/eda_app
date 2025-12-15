from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
from components.univariate_tab import make_title_with_info 

def render_time_series_tab(df, default_date_col=None): # <--- Принимаем аргумент
    cols = [{'label':c,'value':c} for c in df.columns]
    num = [{'label':c,'value':c} for c in df.select_dtypes(include=['number']).columns]
    
    # Авто-выбор, если не задан, но есть что-то похожее на дату
    if not default_date_col:
        # Эвристика: ищем колонку с 'date' или 'time' в названии
        candidates = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
        if candidates: default_date_col = candidates[0]

    return html.Div([
        html.H4("⏳ Лаборатория Времени"),
        
        # --- BATCH SCANNER ---
        dbc.Card([
            dbc.CardHeader(
                make_title_with_info("🔍 Сканер Стационарности (Batch)", "stat-info", "Тест Дики-Фуллера для множества колонок. Ищет ряды, свойства которых (среднее, дисперсия) не меняются со временем.")
            ),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Label("Колонка даты"), 
                        dcc.Dropdown(id='ts-scan-date', options=cols, value=default_date_col, placeholder="Date Column...") # <--- DEFAULT
                    ], width=4),
                    
                    dbc.Col([
                        make_title_with_info("Частота (Freq)", "freq-info-scan", "Как часто сняты данные? Day, Week, Month. 'Original' - без изменений."),
                        dcc.Dropdown(id='ts-scan-freq', options=[{'label':'Original','value':'ORIG'},{'label':'Day','value':'D'},{'label':'Week','value':'W'},{'label':'Month','value':'ME'}], value='ORIG', clearable=False)
                    ], width=4),
                    
                    dbc.Col(dbc.Button("Сканировать", id='btn-ts-scan', color="info", className="mt-4 w-100"), width=4)
                ]),
                html.Hr(),
                dash_table.DataTable(id='ts-scan-table', page_size=5, style_table={'overflowX': 'auto'}, style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold'})
            ])
        ], className="mb-4 shadow-sm"),

        # --- DEEP ANALYSIS ---
        dbc.Card([
            dbc.CardHeader(
                make_title_with_info("🔬 Глубокий анализ одного ряда", "decomp-info", "STL Декомпозиция: разделяет ряд на Тренд, Сезонность и Остаток (шум). Помогает найти аномалии в остатках.")
            ),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([html.Label("Date"), dcc.Dropdown(id='ts-date', options=cols, value=default_date_col)], width=3), # <--- DEFAULT
                    dbc.Col([html.Label("Value"), dcc.Dropdown(id='ts-val', options=num)], width=3),
                    
                    dbc.Col([
                        html.Label("Freq"), 
                        dcc.Dropdown(id='ts-freq', options=[{'label':'Original','value':'ORIG'},{'label':'Day','value':'D'},{'label':'Week','value':'W'},{'label':'Month','value':'ME'}], value='ORIG', clearable=False)
                    ], width=2),
                    
                    dbc.Col([
                        make_title_with_info("Diff (d)", "diff-info", "Порядок дифференцирования. 1 = используем (X_t - X_t-1). Превращает растущий тренд в плоский шум."),
                        dbc.Input(id='ts-diff', type='number', value=0, min=0, max=2)
                    ], width=2),
                    
                    dbc.Col([
                        make_title_with_info("Window", "win-info", "Окно сглаживания (Rolling Mean). Сколько соседних точек усреднять, чтобы увидеть тренд."), # <--- ТУЛТИП
                        dbc.Input(id='ts-window', type='number', value=7, min=2)
                    ], width=2)
                ]), 
                dbc.Button("Запустить анализ", id='btn-ts-run', color="primary", className="mt-3 w-100")
            ])
        ], className="mb-3"),
        
        html.Div(id='ts-insight-area', className="mb-3"),
        dcc.Loading(html.Div(id='ts-res-area'))
    ])
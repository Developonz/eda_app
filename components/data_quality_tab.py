from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
from utils.visualizer import create_missing_bar, create_missing_matrix, create_nullity_heatmap
from utils.analyzer import get_nullity_correlation

def render_data_quality_tab(df):
    all = [{'label': c, 'value': c} for c in df.columns]
    num = [{'label': c, 'value': c} for c in df.select_dtypes(include=['number']).columns]
    mis_s = df.isnull().sum(); mis_list = [{'label': c, 'value': c} for c in mis_s[mis_s > 0].index]
    has_mis = len(mis_list) > 0; def_mis = mis_list[0]['value'] if has_mis else None

    # 1. STRUCTURE
    struct = dbc.Card([dbc.CardHeader("🏗 Структура и Дубликаты"), dbc.CardBody([
        dbc.Row([
            dbc.Col([html.H6("Переименовать"), dcc.Dropdown(id='mgmt-rename-col', options=all), dbc.Input(id='mgmt-new-name', className="mt-2"), dbc.Button("OK", id='btn-rename', size="sm", className="mt-2", outline=True)], width=4),
            dbc.Col([html.H6("Удалить столбцы"), dcc.Dropdown(id='mgmt-drop-col', options=all, multi=True), dbc.Button("Delete", id='btn-drop', color="danger", size="sm", className="mt-2", outline=True)], width=4),
            dbc.Col([html.H6(f"Дубликатов: {df.duplicated().sum()}"), html.Small("По колонкам:"), dcc.Dropdown(id='dup-cols', options=all, multi=True), dbc.Button("Clean Duplicates", id='btn-dedup', color="warning", size="sm", className="mt-2")], width=4, className="border-start")
        ])
    ])], className="mb-3")

    # 2. MISSING (Matrix moved here)
    mis_ui = dbc.Card([dbc.CardHeader("🧩 Пропуски"), dbc.CardBody([
        dbc.Row([dbc.Col(dcc.Graph(figure=create_missing_bar(df), style={'height':'300px'}), width=6), dbc.Col(dcc.Graph(figure=create_nullity_heatmap(get_nullity_correlation(df)), style={'height':'300px'}), width=6)], className="mb-3"),
        
        # MOVED: Matrix is now here
        html.H6("Матрица пропусков (визуализация паттернов)", className="mt-3"),
        dcc.Graph(figure=create_missing_matrix(df), style={'height':'300px'}),
        html.Hr(),
        
        dbc.Tabs([
            dbc.Tab(label="Simple", children=[dbc.Row([dbc.Col(dcc.Dropdown(id='imp-s-col', options=mis_list, value=def_mis), width=4), dbc.Col(dcc.Dropdown(id='imp-s-strat', options=[{'label':k,'value':v} for k,v in [('Drop','drop'),('Mean','mean'),('Median','median'),('Value','value')]], value='mean'), width=4), dbc.Col(dbc.Input(id='imp-s-val', disabled=True), width=4)], className="mt-2"), dbc.Button("Apply", id='btn-imp-s', color="success", className="mt-2")]),
            dbc.Tab(label="Grouped", children=[dbc.Row([dbc.Col(dcc.Dropdown(id='imp-g-tgt', options=mis_list, value=def_mis, placeholder="Target"), width=4), dbc.Col(dcc.Dropdown(id='imp-g-by', options=all, placeholder="Group By"), width=4), dbc.Col(dcc.Dropdown(id='imp-g-st', options=[{'label':'Mean','value':'mean'},{'label':'Median','value':'median'}], value='mean'), width=4)], className="mt-2"), dbc.Button("Apply Grouped", id='btn-imp-g', color="info", className="mt-2")])
        ]), html.Div(id='imp-status', className="mt-2")
    ])], className="mb-3", style={'display':'block' if has_mis else 'none'})

    hid = html.Div(style={'display':'none'}, children=[dcc.Dropdown(id='imp-s-col'), dcc.Dropdown(id='imp-s-strat'), dbc.Input(id='imp-s-val'), dbc.Button(id='btn-imp-s'), dcc.Dropdown(id='imp-g-tgt'), dcc.Dropdown(id='imp-g-by'), dcc.Dropdown(id='imp-g-st'), dbc.Button(id='btn-imp-g')]) if not has_mis else html.Div()

    # 3. OUTLIERS (Table always visible)
    out_ui = dbc.Card([dbc.CardHeader("⚡ Диагностика Выбросов"), dbc.CardBody([
        dbc.Row([
            dbc.Col([
                html.Label("Колонка"),
                dcc.Dropdown(id='out-col', options=num, value=num[0]['value'] if num else None),
                html.Label("Метод поиска", className="mt-2"),
                dbc.RadioItems(id='out-method', options=[{'label':'IQR (1.5)','value':'iqr'},{'label':'Z-Score','value':'zscore'}], value='iqr', inline=True),
                html.Label("Порог (Threshold/Coef)", className="mt-2"),
                dbc.Input(id='out-threshold', type='number', value=3.0),
                
                html.Hr(),
                html.Div(id='out-stats', className="mb-2 fw-bold text-danger"),
                
                # Removed "Show Rows" button
                
                html.Label("Метод обработки", className="mt-2 fw-bold"),
                dbc.RadioItems(id='out-action', options=[
                    {'label':'❌ Удалить строки','value':'drop'},
                    {'label':'✂️ Винзоризация (Clip)','value':'clip'},
                    {'label':'🔄 Заменить медианой','value':'median'},
                    {'label':'🚫 В NaN','value':'nan'}
                ], value='clip', className="mb-2"),
                
                dbc.Button("Применить метод", id='btn-out-apply', color="danger", className="w-100")
            ], width=3),
            
            dbc.Col([
                dcc.Graph(id='out-graph', style={'height':'600px'})
            ], width=9)
        ]),
        
        # Table always visible
        html.Hr(),
        html.H6("Найденные выбросы (Топ 50)"),
        dash_table.DataTable(id='out-table-preview', page_size=10, style_table={'overflowX': 'auto'}, style_cell={'textAlign': 'left'})
        
    ])], style={'display':'block' if num else 'none'}, className="mb-3")

    return html.Div([html.H4("Качество данных"), struct, dbc.Alert("Пропусков нет!", color="success", style={'display':'none' if has_mis else 'block'}), mis_ui, hid, out_ui])
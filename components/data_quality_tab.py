from dash import html, dcc
import dash_bootstrap_components as dbc
from utils.visualizer import create_missing_bar, create_missing_matrix, create_nullity_heatmap
from utils.analyzer import get_nullity_correlation

def render_data_quality_tab(df):
    all = [{'label': c, 'value': c} for c in df.columns]
    num = [{'label': c, 'value': c} for c in df.select_dtypes(include=['number']).columns]
    mis_s = df.isnull().sum(); mis_list = [{'label': c, 'value': c} for c in mis_s[mis_s > 0].index]
    has_mis = len(mis_list) > 0; def_mis = mis_list[0]['value'] if has_mis else None

    struct = dbc.Card([dbc.CardHeader("🏗 Структура и Дубликаты"), dbc.CardBody([
        dbc.Row([
            dbc.Col([html.H6("Переименовать"), dcc.Dropdown(id='mgmt-rename-col', options=all), dbc.Input(id='mgmt-new-name', className="mt-2"), dbc.Button("OK", id='btn-rename', size="sm", className="mt-2", outline=True)], width=4),
            dbc.Col([html.H6("Удалить столбцы"), dcc.Dropdown(id='mgmt-drop-col', options=all, multi=True), dbc.Button("Delete", id='btn-drop', color="danger", size="sm", className="mt-2", outline=True)], width=4),
            dbc.Col([html.H6(f"Дубликатов: {df.duplicated().sum()}"), html.Small("По колонкам:"), dcc.Dropdown(id='dup-cols', options=all, multi=True), dbc.Button("Clean Duplicates", id='btn-dedup', color="warning", size="sm", className="mt-2")], width=4, className="border-start")
        ])
    ])], className="mb-3")

    mis_ui = dbc.Card([dbc.CardHeader("🧩 Пропуски"), dbc.CardBody([
        dbc.Row([dbc.Col(dcc.Graph(figure=create_missing_bar(df), style={'height':'300px'}), width=6), dbc.Col(dcc.Graph(figure=create_nullity_heatmap(get_nullity_correlation(df)), style={'height':'300px'}), width=6)], className="mb-3"),
        dbc.Tabs([
            dbc.Tab(label="Simple", children=[dbc.Row([dbc.Col(dcc.Dropdown(id='imp-s-col', options=mis_list, value=def_mis), width=4), dbc.Col(dcc.Dropdown(id='imp-s-strat', options=[{'label':k,'value':v} for k,v in [('Drop','drop'),('Mean','mean'),('Median','median'),('Value','value')]], value='mean'), width=4), dbc.Col(dbc.Input(id='imp-s-val', disabled=True), width=4)], className="mt-2"), dbc.Button("Apply", id='btn-imp-s', color="success", className="mt-2")]),
            dbc.Tab(label="Grouped", children=[dbc.Row([dbc.Col(dcc.Dropdown(id='imp-g-tgt', options=mis_list, value=def_mis, placeholder="Target"), width=4), dbc.Col(dcc.Dropdown(id='imp-g-by', options=all, placeholder="Group By"), width=4), dbc.Col(dcc.Dropdown(id='imp-g-st', options=[{'label':'Mean','value':'mean'},{'label':'Median','value':'median'}], value='mean'), width=4)], className="mt-2"), dbc.Button("Apply Grouped", id='btn-imp-g', color="info", className="mt-2")])
        ]), html.Div(id='imp-status', className="mt-2")
    ])], className="mb-3", style={'display':'block' if has_mis else 'none'})

    hid = html.Div(style={'display':'none'}, children=[dcc.Dropdown(id='imp-s-col'), dcc.Dropdown(id='imp-s-strat'), dbc.Input(id='imp-s-val'), dbc.Button(id='btn-imp-s'), dcc.Dropdown(id='imp-g-tgt'), dcc.Dropdown(id='imp-g-by'), dcc.Dropdown(id='imp-g-st'), dbc.Button(id='btn-imp-g')]) if not has_mis else html.Div()

    out_ui = dbc.Card([dbc.CardHeader("⚡ Выбросы"), dbc.CardBody([
        dbc.Row([dbc.Col([dcc.Dropdown(id='out-col', options=num, value=num[0]['value'] if num else None), dbc.RadioItems(id='out-method', options=[{'label':'IQR','value':'iqr'},{'label':'Z-Score','value':'zscore'}], value='iqr', inline=True, className="mt-2"), dbc.Input(id='out-threshold', type='number', value=3.0, className="mt-2"), html.Div(id='out-stats', className="mt-2"), dbc.Button("Remove", id='btn-out-rem', color="danger", outline=True, className="mt-2 w-100")], width=4), dbc.Col(dcc.Graph(id='out-graph', style={'height':'400px'}), width=8)])
    ])], style={'display':'block' if num else 'none'}, className="mb-3")

    mat = dbc.Card([dbc.CardHeader("🗺 Матрица пропусков"), dbc.CardBody(dcc.Graph(figure=create_missing_matrix(df), style={'height':'500px'}))])

    return html.Div([html.H4("Качество данных"), struct, dbc.Alert("Пропусков нет!", color="success", style={'display':'none' if has_mis else 'block'}), mis_ui, hid, out_ui, mat])
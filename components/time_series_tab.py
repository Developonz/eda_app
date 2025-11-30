from dash import html, dcc
import dash_bootstrap_components as dbc

def render_time_series_tab(df):
    cols = [{'label':c,'value':c} for c in df.columns]
    num = [{'label':c,'value':c} for c in df.select_dtypes(include=['number']).columns]
    return html.Div([
        html.H4("⏳ Лаборатория Времени"),
        dbc.Card([dbc.CardHeader("⚙️ Параметры"), dbc.CardBody([
            dbc.Row([
                dbc.Col([html.Label("Date"), dcc.Dropdown(id='ts-date', options=cols)], width=3),
                dbc.Col([html.Label("Value"), dcc.Dropdown(id='ts-val', options=num)], width=3),
                dbc.Col([html.Label("Freq"), dcc.Dropdown(id='ts-freq', options=[{'label':'Original','value':'ORIG'},{'label':'Day','value':'D'},{'label':'Week','value':'W'},{'label':'Month','value':'ME'},{'label':'Year','value':'YE'}], value='D', clearable=False)], width=3),
                dbc.Col([html.Label("Smooth Window"), dbc.Input(id='ts-window', type='number', value=7, min=2)], width=3)
            ]), dbc.Button("Run Analysis", id='btn-ts-run', color="primary", className="mt-3 w-100")
        ])], className="mb-3"),
        dcc.Loading(html.Div(id='ts-res-area'))
    ])
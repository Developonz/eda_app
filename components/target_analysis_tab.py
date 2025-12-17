from dash import html, dcc
import dash_bootstrap_components as dbc

def render_target_analysis_tab(df):
    all_cols = [{'label': c, 'value': c} for c in df.columns]
    num = [{'label': c, 'value': c} for c in df.select_dtypes(include=['number']).columns]
    cat = [{'label': c, 'value': c} for c in df.select_dtypes(include=['object', 'category', 'bool']).columns]
    dt = num[0]['value'] if num else (all_cols[0]['value'] if all_cols else None)
    
    return html.Div([
        dbc.Card([dbc.CardHeader("Конструктор"), dbc.CardBody([dbc.Row([
            dbc.Col([html.Label("Target (Y)"), dcc.Dropdown(id='target-y', options=all_cols, value=dt, clearable=False)], width=4),
            dbc.Col([html.Label("Factor (X)"), dcc.Dropdown(id='target-x', options=all_cols, placeholder="Factor...")], width=4),
            dbc.Col([html.Label("Color (Hue)"), dcc.Dropdown(id='target-color', options=cat, placeholder="Segment...")], width=4),
        ])])], className="mb-3 shadow-sm"),
        dbc.Row([
            dbc.Col([dcc.Loading(dcc.Graph(id='target-main-plot', style={'height':'600px'})), html.Div(id='target-stats-card', className="mt-3")], width=9),
            dbc.Col([dbc.Card([dbc.CardHeader("Топ корреляций (Numeric)"), dbc.CardBody(dcc.Loading(dcc.Graph(id='target-corr-mini', style={'height':'500px'})))], className="h-100 shadow-sm")], width=3)
        ])
    ])
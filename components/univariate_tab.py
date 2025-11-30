from dash import html, dcc
import dash_bootstrap_components as dbc

def render_univariate_tab(df):
    cols = [{'label': c, 'value': c} for c in df.columns]
    return html.Div([
        dbc.Card([dbc.CardBody([dbc.Row([
            dbc.Col([html.Label("Variable"), dcc.Dropdown(id='uni-col', options=cols, value=cols[0]['value'], clearable=False)], width=6),
            dbc.Col([html.Label("Options"), dbc.Checklist(options=[{"label":"Log Scale","value":"log"}], value=[], id="uni-log-switch", switch=True, className="mt-2")], width=6)
        ])])], className="mb-3"),
        dcc.Loading(html.Div(id='uni-content'))
    ])
from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc

def render_time_series_tab(df):
    cols = [{'label':c,'value':c} for c in df.columns]
    num = [{'label':c,'value':c} for c in df.select_dtypes(include=['number']).columns]
    
    return html.Div([
        html.H4("⏳ Лаборатория Времени"),
        
        # --- BATCH SCANNER ---
        dbc.Card([
            dbc.CardHeader("🔍 Сканер Стационарности (Batch)"),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([html.Label("Колонка даты"), 
                             dcc.Dropdown(id='ts-scan-date', options=cols, placeholder="Date Column...")], width=4),
                    
                    dbc.Col([html.Label("Частота (Freq)"),
                             dcc.Dropdown(id='ts-scan-freq', 
                                          options=[{'label':'Original','value':'ORIG'},{'label':'Day','value':'D'},{'label':'Week','value':'W'},{'label':'Month','value':'ME'},{'label':'Year','value':'YE'}], 
                                          value='ORIG', clearable=False)], width=4),
                    
                    dbc.Col(dbc.Button("Сканировать", id='btn-ts-scan', color="info", className="mt-4 w-100"), width=4)
                ]),
                html.Hr(),
                dash_table.DataTable(
                    id='ts-scan-table',
                    page_size=5,
                    style_table={'overflowX': 'auto'},
                    style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold'},
                    style_data_conditional=[
                        {'if': {'filter_query': '{Стационарен?} contains "❌"'}, 'backgroundColor': '#ffe6e6', 'color': 'red'},
                        {'if': {'filter_query': '{Стационарен?} contains "✅"'}, 'backgroundColor': '#e6fffa', 'color': 'green'}
                    ]
                )
            ])
        ], className="mb-4 shadow-sm"),
        # ---------------------

        # --- DEEP ANALYSIS ---
        dbc.Card([dbc.CardHeader("🔬 Глубокий анализ одного ряда"), dbc.CardBody([
            dbc.Row([
                dbc.Col([html.Label("Date"), dcc.Dropdown(id='ts-date', options=cols)], width=3),
                dbc.Col([html.Label("Value"), dcc.Dropdown(id='ts-val', options=num)], width=3),
                
                # ИЗМЕНЕНИЕ: default value='ORIG'
                dbc.Col([html.Label("Freq"), dcc.Dropdown(id='ts-freq', options=[{'label':'Original','value':'ORIG'},{'label':'Day','value':'D'},{'label':'Week','value':'W'},{'label':'Month','value':'ME'},{'label':'Year','value':'YE'}], 
                                                          value='ORIG', clearable=False)], width=2),
                
                # Поле для Дифференцирования
                dbc.Col([html.Label("Diff Order (d)"), dbc.Input(id='ts-diff', type='number', value=0, min=0, max=2)], width=2),
                
                dbc.Col([html.Label("Smooth Window"), dbc.Input(id='ts-window', type='number', value=7, min=2)], width=2)
            ]), 
            dbc.Button("Run Analysis", id='btn-ts-run', color="primary", className="mt-3 w-100")
        ])], className="mb-3"),
        
        dcc.Loading(html.Div(id='ts-res-area'))
    ])
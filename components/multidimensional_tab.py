from dash import html, dcc
import dash_bootstrap_components as dbc

def render_multidimensional_tab(df):
    cat = [{'label':c,'value':c} for c in df.select_dtypes(include=['object','category','bool']).columns]
    
    return html.Div([
        # 1. GLOBAL CORRELATION
        dbc.Card([
            dbc.CardHeader("🌐 Глобальная корреляция"),
            dbc.CardBody(
                dcc.Loading(
                    # УБРАЛИ style={'height': '500px'}
                    # Теперь высота контролируется внутри figure (в visualizer.py)
                    dcc.Graph(id='global-corr-graph') 
                )
            )
        ], className="mb-4 shadow-sm"),

        # 2. PCA / t-SNE
        html.H4("🧬 Проекция (PCA / t-SNE)"),
        dbc.Card([dbc.CardBody([
            dbc.Row([
                dbc.Col([html.Label("Method"), dbc.RadioItems(id='multi-method', options=[{'label':'PCA','value':'PCA'},{'label':'t-SNE','value':'t-SNE'}], value='PCA', inline=True)], width=4),
                dbc.Col([html.Label("Color"), dcc.Dropdown(id='multi-hue', options=cat, placeholder="Select...")], width=4),
                dbc.Col(dbc.Button("Run Projection", id='btn-multi-run', color="primary", className="mt-4"), width=4)
            ])
        ])], className="mb-3"),
        
        dcc.Loading(html.Div(id='multi-res-area'))
    ])
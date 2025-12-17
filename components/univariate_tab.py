from dash import html, dcc
import dash_bootstrap_components as dbc

# --- ВЕРНУЛИ ЭТУ ФУНКЦИЮ, ЧТОБЫ ИМПОРТ В ДРУГИХ ФАЙЛАХ РАБОТАЛ ---
def make_title_with_info(title, info_id, tooltip_text):
    return html.Div([
        html.Span(title, className="fw-bold me-2"),
        html.Span("ℹ️", id=info_id, style={"cursor": "pointer", "fontSize": "1rem", "color": "#17a2b8"}),
        dbc.Tooltip(tooltip_text, target=info_id, placement="right"),
    ], className="d-flex align-items-center mb-2")
# -----------------------------------------------------------------

def render_univariate_tab(df):
    cols = [{'label': c, 'value': c} for c in df.columns]
    
    return html.Div([
        # Панель управления (Только выбор переменной)
        dbc.Card([dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Выберите переменную", className="fw-bold"), 
                    dcc.Dropdown(
                        id='uni-col', 
                        options=cols, 
                        value=cols[0]['value'] if cols else None, 
                        clearable=False
                    )
                ], width=12), 
            ])
        ])], className="mb-4 shadow-sm border-0"),
        
        # Блок с графиками
        dcc.Loading(html.Div(id='uni-content'))
    ])
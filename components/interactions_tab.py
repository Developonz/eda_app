from dash import html, dcc
import dash_bootstrap_components as dbc
from utils.visualizer import create_correlation_heatmap, create_pairplot
from utils.analyzer import calculate_vif
from dash import dash_table

def render_interactions_tab(df):
    heatmap_fig = create_correlation_heatmap(df)
    pairplot_fig = create_pairplot(df)
    
    # --- РАСЧЕТ VIF ---
    vif_df = calculate_vif(df)
    
    # Создаем таблицу VIF (если данных достаточно)
    if not vif_df.empty:
        # Округляем для красоты
        vif_df['VIF'] = vif_df['VIF'].round(2)
        
        vif_table = dash_table.DataTable(
            data=vif_df.to_dict('records'),
            columns=[{"name": i, "id": i} for i in vif_df.columns],
            style_cell={'textAlign': 'left'},
            style_header={'fontWeight': 'bold', 'backgroundColor': '#f8f9fa'},
            # Условное форматирование: Красный если VIF > 10, Желтый если > 5
            style_data_conditional=[
                {
                    'if': {'filter_query': '{VIF} >= 10', 'column_id': 'VIF'},
                    'backgroundColor': '#ffcccc', 'color': 'red', 'fontWeight': 'bold'
                },
                {
                    'if': {'filter_query': '{VIF} >= 5 && {VIF} < 10', 'column_id': 'VIF'},
                    'backgroundColor': '#fff5cc', 'color': 'orange'
                }
            ],
            page_size=10
        )
        
        vif_section = html.Div([
            html.H5("Мультиколлинеарность (VIF)"),
            html.P("VIF > 10 указывает на сильную корреляцию.", className="text-muted small"),
            vif_table
        ])
        
        # Компоновка: Heatmap (8 колонок) + VIF (4 колонки)
        top_row = dbc.Row([
            dbc.Col([html.H4("Матрица корреляций"), dcc.Graph(figure=heatmap_fig)], width=8),
            dbc.Col(vif_section, width=4)
        ], className="mb-5")
        
    else:
        # Если VIF не посчитался (мало колонок), выводим только Heatmap на всю ширину
        top_row = dbc.Row([
            dbc.Col([html.H4("Матрица корреляций"), dcc.Graph(figure=heatmap_fig)], width=12)
        ], className="mb-5")


    # Опции для dropdown (Scatter Plot)
    all_columns = [{'label': col, 'value': col} for col in df.columns]
    numeric_cols = df.select_dtypes(include=['number']).columns
    default_x = numeric_cols[0] if len(numeric_cols) > 0 else df.columns[0]
    default_y = numeric_cols[1] if len(numeric_cols) > 1 else df.columns[1]

    layout = html.Div([
        # 1. Верхний блок (Heatmap + VIF)
        top_row,
        
        html.Hr(),
        
        # 2. Scatter Plot (Настройки СВЕРХУ)
        html.H4("Анализ зависимостей (Scatter Plot)"),
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Label("Ось X:"),
                        dcc.Dropdown(id='scatter-x', options=all_columns, value=default_x, clearable=False)
                    ], width=6),
                    dbc.Col([
                        html.Label("Ось Y:"),
                        dcc.Dropdown(id='scatter-y', options=all_columns, value=default_y, clearable=False)
                    ], width=6),
                ])
            ])
        ], className="mb-3 bg-light"),
        
        dbc.Row([
            dbc.Col(dcc.Graph(id='scatter-plot'), width=12)
        ], className="mb-5"),
        
        html.Hr(),
        
        # 3. Pairplot
        dbc.Row([
            dbc.Col(html.H4("Матрица диаграмм рассеяния (Pairplot)"), width=12),
            dbc.Col(html.P("Показаны первые 5 числовых переменных", className="text-muted"), width=12),
            dbc.Col(dcc.Graph(figure=pairplot_fig), width=12)
        ])
    ])
    
    return layout
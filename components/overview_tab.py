from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
from utils.analyzer import get_dataset_overview, get_variables_summary, generate_insights # <--- Добавили generate_insights
from utils.visualizer import create_missing_matrix

def render_kpi_card(title, value, color="primary"):
    return dbc.Card(
        [
            dbc.CardHeader(title),
            dbc.CardBody(html.H3(value, className="card-title", style={"fontWeight": "bold"})),
        ],
        color=color, inverse=True, style={"textAlign": "center", "boxShadow": "2px 2px 5px grey"}
    )

def render_insights_section(df):
    """Строит список алертов на основе анализа"""
    insights_data = generate_insights(df)
    
    alerts = []
    for item in insights_data:
        # Преобразуем level в цвет Bootstrap
        color_map = {"danger": "danger", "warning": "warning", "info": "info", "success": "success"}
        color = color_map.get(item['level'], "primary")
        
        alerts.append(
            dbc.Alert(item['message'], color=color, className="mb-2", dismissable=True) # dismissable=True позволяет закрыть алерт крестиком
        )
    
    return html.Div([
        html.H4("💡 Автоматические инсайты", className="mb-3"),
        html.Div(alerts)
    ], className="mb-4 p-3 bg-light border rounded") # Добавили фон и рамку

def render_overview_tab(df):
    metrics = get_dataset_overview(df)
    summary_df = get_variables_summary(df)
    
    # 1. KPI
    kpi_row = dbc.Row([
        dbc.Col(render_kpi_card("Строк", f"{metrics['rows']:,}", "info"), width=3),
        dbc.Col(render_kpi_card("Столбцов", metrics['cols'], "primary"), width=3),
        dbc.Col(render_kpi_card("Дубликатов", f"{metrics['duplicates']}", "warning"), width=3),
        dbc.Col(render_kpi_card("Память", f"{metrics['memory_mb']} MB", "secondary"), width=3),
    ], className="mb-4")
    
    # --- НОВЫЙ БЛОК: ИНСАЙТЫ ---
    insights_row = dbc.Row([
        dbc.Col(render_insights_section(df), width=12)
    ])
    
    # 2. Таблица с примером данных
    head_table = html.Div([
        html.H5("Пример данных"),
        dbc.Table.from_dataframe(df.head(), striped=True, bordered=True, hover=True, responsive=True)
    ], className="mb-4")

    # 3. Графики пропусков
    missing_df = summary_df[summary_df['Missing'] > 0].sort_values('Missing', ascending=True).tail(15)
    if not missing_df.empty:
        fig_missing_bar = px.bar(missing_df, x='Missing (%)', y='Column', orientation='h', 
                             title='Процент пропусков', text='Missing (%)', color='Missing (%)', color_continuous_scale='Reds')
    else:
        fig_missing_bar = px.bar(title="Пропусков нет!")

    fig_missing_matrix = create_missing_matrix(df)

    graphs_row = dbc.Row([
        dbc.Col(dcc.Graph(figure=fig_missing_bar), width=6),
        dbc.Col(dcc.Graph(figure=fig_missing_matrix), width=6),
    ], className="mb-4")

    # 4. Таблица переменных
    table_row = html.Div([
        html.H5("Словарь данных"),
        dash_table.DataTable(
            data=summary_df.to_dict('records'),
            columns=[{"name": i, "id": i} for i in summary_df.columns],
            sort_action="native", filter_action="native", page_size=10,
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'}
        )
    ])

    # Добавляем insights_row в возвращаемый Layout
    return html.Div([kpi_row, insights_row, head_table, graphs_row, table_row])
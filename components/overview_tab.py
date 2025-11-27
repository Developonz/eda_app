from dash import html, dcc, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
from utils.analyzer import get_dataset_overview, get_variables_summary

def render_kpi_card(title, value, color="primary"):
    """Вспомогательная функция для рисования одной карточки"""
    return dbc.Card(
        [
            dbc.CardHeader(title),
            dbc.CardBody(
                html.H3(value, className="card-title", style={"fontWeight": "bold"})
            ),
        ],
        color=color, inverse=True, style={"textAlign": "center", "boxShadow": "2px 2px 5px grey"}
    )

def render_overview_tab(df):
    """
    Генерирует Layout для вкладки 'Обзор данных'
    """
    # 1. Получаем метрики
    metrics = get_dataset_overview(df)
    summary_df = get_variables_summary(df)
    
    # 2. Строим KPI карточки (Верхний ряд)
    kpi_row = dbc.Row([
        dbc.Col(render_kpi_card("Количество строк", f"{metrics['rows']:,}", "info"), width=3),
        dbc.Col(render_kpi_card("Количество столбцов", metrics['cols'], "primary"), width=3),
        dbc.Col(render_kpi_card("Дубликаты", f"{metrics['duplicates']} ({metrics['duplicates_pct']}%)", "warning"), width=3),
        dbc.Col(render_kpi_card("Объем памяти", f"{metrics['memory_mb']} MB", "secondary"), width=3),
    ], className="mb-4") # mb-4 добавляет отступ снизу
    
    # 3. Графики (Средний ряд)
    # График 1: Распределение типов данных
    type_counts = summary_df['Type'].value_counts().reset_index()
    type_counts.columns = ['Type', 'Count']
    fig_types = px.pie(type_counts, values='Count', names='Type', title='Типы данных', hole=0.4)
    
    # График 2: Пропуски (только топ-10 колонок с пропусками, чтобы не засорять)
    missing_df = summary_df[summary_df['Missing'] > 0].sort_values('Missing', ascending=True).tail(15)
    
    if not missing_df.empty:
        fig_missing = px.bar(missing_df, x='Missing (%)', y='Column', orientation='h', 
                             title='Пропущенные значения (Топ 15)', text='Missing (%)',
                             color='Missing (%)', color_continuous_scale='Reds')
    else:
        # Заглушка, если пропусков нет
        fig_missing = px.bar(title="Пропущенных значений не найдено!")

    graphs_row = dbc.Row([
        dbc.Col(dcc.Graph(figure=fig_types), width=6),
        dbc.Col(dcc.Graph(figure=fig_missing), width=6),
    ], className="mb-4")

    # 4. Детальная таблица переменных (Нижний ряд)
    # Используем dash_table.DataTable для интерактивной сортировки
    table_row = html.Div([
        html.H5("Сводная таблица переменных"),
        dash_table.DataTable(
            data=summary_df.to_dict('records'),
            columns=[{"name": i, "id": i} for i in summary_df.columns],
            sort_action="native",       # Включаем сортировку
            filter_action="native",     # Включаем фильтрацию
            page_size=10,               # Пагинация по 10 строк
            style_cell={'textAlign': 'left'},
            style_header={
                'backgroundColor': 'rgb(230, 230, 230)',
                'fontWeight': 'bold'
            },
            style_data_conditional=[
                {
                    'if': {'row_index': 'odd'},
                    'backgroundColor': 'rgb(248, 248, 248)'
                }
            ]
        )
    ])

    return html.Div([
        kpi_row,
        graphs_row,
        table_row
    ])
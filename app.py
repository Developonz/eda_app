import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px

from utils.data_manager import parse_upload_and_save, load_data, save_data 
from utils.analyzer import get_outlier_details, remove_outliers_iqr, check_normality

from components.overview_tab import render_overview_tab
from components.analysis_tab import render_analysis_tab
from components.interactions_tab import render_interactions_tab
from components.outliers_tab import render_outliers_tab


# Функции для callbacks
from utils.visualizer import (
    create_numeric_plots,
    create_scatter_plot, 
    create_numeric_plots, 
    create_categorical_plots, 
    calculate_numeric_stats
)

# Инициализация с темой (LUX - очень чистая, белая тема, отлично подходит для аналитики)
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.LUX], suppress_callback_exceptions=True)
app.title = "EDA Master"

# --- КОМПОНЕНТЫ ИНТЕРФЕЙСА ---

# 1. Верхняя панель (Navbar)
navbar = dbc.Navbar(
    dbc.Container(
        [
            html.A(
                # Логотип и название
                dbc.Row(
                    [
                        dbc.Col(html.I(className="bi bi-graph-up", style={"fontSize": "1.5rem", "color": "white"})), # Иконка (если подключены иконки)
                        dbc.Col(dbc.NavbarBrand("EDA Analytics Module", className="ms-2")),
                    ],
                    align="center",
                    className="g-0",
                ),
                href="/",
                style={"textDecoration": "none"},
            ),
            # Кнопка для открытия меню настроек/загрузки
            dbc.Button(
                "📂 Загрузить данные",
                id="open-offcanvas",
                n_clicks=0,
                color="light", # Светлая кнопка на темном фоне
                className="ms-auto", # Прижать вправо
                size="sm"
            ),
        ]
    ),
    color="primary",
    dark=True,
    className="mb-4", # Отступ снизу
)

# 2. Скрытая боковая панель (Offcanvas)
sidebar_content = html.Div(
    [
        html.H4("Настройки данных"),
        html.Hr(),
        html.P("Загрузите CSV файл для начала работы:", className="text-muted"),
        
        # Компонент загрузки
        dcc.Upload(
            id='upload-data',
            children=html.Div([
                'Перетащите файл сюда',
            ]),
            style={
                'width': '100%',
                'height': '100px',
                'lineHeight': '100px',
                'borderWidth': '2px',
                'borderStyle': 'dashed',
                'borderRadius': '10px',
                'textAlign': 'center',
                'borderColor': '#d6d6d6',
                'cursor': 'pointer'
            },
            multiple=False
        ),
        html.Div(id='upload-status', className="mt-3"),
        
        html.Hr(),
        html.Div([
            html.H6("Информация о сессии:"),
            html.Div(id='sidebar-info', className="small text-muted")
        ])
    ]
)

offcanvas = dbc.Offcanvas(
    sidebar_content,
    id="offcanvas",
    title="Параметры",
    is_open=False,
    placement="end", # Выезжает справа (можно 'start' для лева)
)

# 3. Основной контент (теперь на всю ширину)
content = html.Div(
    [
        # Табы теперь выглядят как "таблетки" (pills) и занимают всю ширину
        dbc.Card(
            [
                dbc.CardHeader(
                    dcc.Tabs(
                        id="tabs-example",
                        value='tab-overview',
                        children=[
                            dcc.Tab(label='📊 Обзор данных', value='tab-overview', 
                                    className="custom-tab", selected_className="custom-tab--selected"),
                            dcc.Tab(label='📈 Одномерный анализ', value='tab-distributions',
                                    className="custom-tab", selected_className="custom-tab--selected"),
                            dcc.Tab(label='🔗 Взаимосвязи', value='tab-correlations',
                                    className="custom-tab", selected_className="custom-tab--selected"),
                            dcc.Tab(label='⚡ Выбросы', value='tab-outliers', className="custom-tab", selected_className="custom-tab--selected"),
                        ],
                        colors={"border": "white", "primary": "#1a75ff", "background": "#f9f9f9"}
                    )
                ),
                dbc.CardBody(
                    html.Div(id='tabs-content')
                )
            ],
            className="shadow-sm" # Легкая тень для красоты
        )
    ]
)

# --- ГЛАВНЫЙ LAYOUT ---

app.layout = html.Div(
    [
        dcc.Store(id='stored-file-path', storage_type='session'),
        navbar,
        offcanvas,
        dbc.Container(content, fluid=True) # fluid=True делает ширину 100%
    ],
    style={"backgroundColor": "#f4f6f9", "minHeight": "100vh"} # Светло-серый фон страницы
)

# --- CALLBACKS ---

# 1. Открытие/закрытие боковой панели
@app.callback(
    Output("offcanvas", "is_open"),
    Input("open-offcanvas", "n_clicks"),
    [State("offcanvas", "is_open")],
)
def toggle_offcanvas(n1, is_open):
    if n1:
        return not is_open
    return is_open

# 2. Обработка загрузки файла (БЕЗ ИЗМЕНЕНИЙ)
@app.callback(
    [Output('stored-file-path', 'data'),
     Output('upload-status', 'children'),
     Output('sidebar-info', 'children')], # Добавил вывод имени файла в панель
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')]
)
def update_output(contents, filename):
    if contents is None:
        return dash.no_update, "", ""

    file_path, error = parse_upload_and_save(contents, filename)

    if error:
        return None, dbc.Alert(f"Ошибка: {error}", color="danger"), ""
    
    success_msg = dbc.Alert(f"Файл успешно загружен!", color="success", dismissable=True)
    file_info = f"Активный файл: {filename}"
    return file_path, success_msg, file_info

# 3. Рендеринг контента вкладок (БЕЗ ИЗМЕНЕНИЙ ЛОГИКИ)
@app.callback(
    Output('tabs-content', 'children'),
    [Input('tabs-example', 'value'),
     Input('stored-file-path', 'data')]
)
def render_content(tab, file_path):
    if not file_path:
        # Красивое приветствие, если файл не загружен
        return html.Div(
            [
                html.H2("Добро пожаловать в EDA Master!", className="display-4"),
                html.P("Этот инструмент поможет вам быстро проанализировать любой набор данных.", className="lead"),
                html.Hr(className="my-2"),
                html.P("Нажмите кнопку 'Загрузить данные' в верхнем правом углу, чтобы начать."),
            ],
            className="p-5 bg-light border rounded-3 text-center"
        )
    
    df = load_data(file_path)
    if df is None:
        return dbc.Alert("Ошибка чтения данных с диска.", color="danger")

    if tab == 'tab-overview':
        return render_overview_tab(df)
    elif tab == 'tab-distributions':
        return render_analysis_tab(df)
    elif tab == 'tab-correlations':
        return render_interactions_tab(df)
    elif tab == 'tab-outliers':
        return render_outliers_tab(df)

# 4. Callback для графиков анализа (БЕЗ ИЗМЕНЕНИЙ)
@app.callback(
    Output('analysis-content-area', 'children'),
    [Input('column-selector', 'value')],
    [State('stored-file-path', 'data')]
)
def update_analysis_graphs(selected_column, file_path):
    if not selected_column or not file_path:
        return html.Div()
    
    df = load_data(file_path)
    is_numeric = pd.api.types.is_numeric_dtype(df[selected_column])
    
    if is_numeric:
        fig_hist, fig_box = create_numeric_plots(df, selected_column)
        stats_table = calculate_numeric_stats(df, selected_column)
        
        # --- НОВАЯ ЛОГИКА: ПРОВЕРКА НОРМАЛЬНОСТИ ---
        norm_res = check_normality(df, selected_column)
        
        # Цвет карточки зависит от результата
        norm_color = "success" if norm_res['is_normal'] else "warning"
        norm_icon = "✅" if norm_res['is_normal'] else "❌"
        
        normality_card = dbc.Card([
            dbc.CardHeader("Проверка на нормальность (Normaltest)"),
            dbc.CardBody([
                html.H5(f"{norm_icon} {norm_res['message']}", className="card-title"),
                html.P(f"P-value: {norm_res['p_value']}", className="card-text mb-0"),
                html.Small("Если p-value > 0.05, гипотеза о нормальности не отвергается.", className="text-muted")
            ])
        ], color=norm_color, inverse=False, outline=True, className="mt-3")
        
        return html.Div([
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_hist), width=8),
                dbc.Col([
                    html.H5("Статистика", className="mt-3"), 
                    stats_table,
                    normality_card # <--- Вставили карточку сюда
                ], width=4)
            ]),
            dbc.Row([dbc.Col(dcc.Graph(figure=fig_box), width=12)])
        ])
    else:
        # (Категориальная часть без изменений)
        fig_bar, fig_pie = create_categorical_plots(df, selected_column)
        return html.Div([
            dbc.Row([
                dbc.Col(dcc.Graph(figure=fig_bar), width=7),
                dbc.Col(dcc.Graph(figure=fig_pie), width=5)
            ])
        ])

# 5. Callback для Scatter Plot (БЕЗ ИЗМЕНЕНИЙ)
@app.callback(
    Output('scatter-plot', 'figure'),
    [Input('scatter-x', 'value'),
     Input('scatter-y', 'value')],
    [State('stored-file-path', 'data')]
)
def update_scatter(x_col, y_col, file_path):
    if not x_col or not y_col or not file_path:
        return px.scatter(title="Ожидание выбора данных...")
    df = load_data(file_path)
    return create_scatter_plot(df, x_col, y_col)

@app.callback(
    [Output('outlier-stats-content', 'children'),
     Output('outlier-graph', 'figure')],
    [Input('outlier-column-selector', 'value'),
     Input('stored-file-path', 'data')] # Слушаем файл, вдруг он обновился
)
def update_outlier_view(col, file_path):
    if not col or not file_path:
        return "Выберите колонку", {}
    
    df = load_data(file_path)
    
    # 1. Считаем статистику
    stats = get_outlier_details(df, col)
    
    # Формируем текст для карточки
    stats_card = html.Div([
        html.P(f"Найдено выбросов: {stats['count']} строк ({stats['pct']}%)"),
        html.P(f"Нижняя граница: {stats['lower']}"),
        html.P(f"Верхняя граница: {stats['upper']}"),
        html.Hr(),
        html.B("Рекомендация: "),
        html.Span("Удалить" if stats['count'] > 0 else "Действия не требуются", 
                  className="text-danger" if stats['count'] > 0 else "text-success")
    ])
    
    # 2. Рисуем Boxplot (используем уже готовую функцию из visualizer, но можно упростить)
    # Нам нужен просто boxplot, возьмем часть логики из create_numeric_plots или напишем тут
    fig = px.box(df, y=col, title=f"Boxplot: {col}", points="outliers", 
                 color_discrete_sequence=['#e74c3c'])
    
    # Добавим линии границ
    fig.add_hline(y=stats['upper'], line_dash="dash", line_color="green", annotation_text="Upper Bound")
    fig.add_hline(y=stats['lower'], line_dash="dash", line_color="green", annotation_text="Lower Bound")

    return stats_card, fig

# 7. Обработка нажатия кнопки "Удалить"
@app.callback(
    Output('removal-status', 'children'),
    [Input('btn-remove-outliers', 'n_clicks')],
    [State('outlier-column-selector', 'value'),
     State('stored-file-path', 'data')]
)
def remove_outliers_callback(n_clicks, col, file_path):
    if not n_clicks or n_clicks == 0:
        return ""
    
    df = load_data(file_path)
    old_len = len(df)
    
    # Чистим
    df_clean = remove_outliers_iqr(df, col)
    new_len = len(df_clean)
    diff = old_len - new_len
    
    if diff == 0:
        return dbc.Alert("Выбросов не найдено, ничего не удалено.", color="warning")
    
    # Сохраняем на диск (ВАЖНО!)
    save_data(df_clean, file_path)
    
    # Возвращаем сообщение. 
    # Обрати внимание: так как мы перезаписали файл, callback #6 сработает автоматически (он слушает file_path) 
    # и обновит график!
    return dbc.Alert(f"Успешно удалено {diff} строк!", color="success")


if __name__ == '__main__':
    app.run(debug=True)
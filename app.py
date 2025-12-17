import dash
from dash import dcc, html, Input, Output, State, ctx, dash_table, ALL
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import numpy as np

from utils.data_manager import (parse_upload_and_save, load_data, save_data, rename_column, drop_columns, change_column_type, impute_missing_simple, impute_missing_grouped, remove_duplicates, handle_outliers)
from utils.analyzer import (get_outlier_details, check_normality, get_top_correlations, perform_dim_reduction, analyze_time_series_deep, calculate_stat_inference, scan_stationarity_batch, analyze_distribution, interpret_time_series_results, analyze_bivariate)
from utils.visualizer import (create_numeric_plots_detailed, create_categorical_plots_detailed, create_target_corr_plot, create_dim_reduction_plot, create_ts_plots, create_bivariate_plot, create_scree_plot, create_loadings_plot, create_global_correlation_plot, create_outlier_plots, create_missing_matrix)
from utils.report_generator import generate_pdf_report

from components.overview_tab import render_overview_tab
from components.data_quality_tab import render_data_quality_tab
from components.univariate_tab import render_univariate_tab
from components.target_analysis_tab import render_target_analysis_tab
from components.multidimensional_tab import render_multidimensional_tab
from components.time_series_tab import render_time_series_tab

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.LUX], suppress_callback_exceptions=True)
app.title = "Advanced EDA"

navbar = dbc.Navbar(dbc.Container([dbc.NavbarBrand("Advanced EDA Tool", className="ms-2 fw-bold")]), color="dark", dark=True, className="mb-4 shadow-sm")

upload_component = html.Div([
    dcc.Upload(id='upload-data', children=html.Div(['Перетащите файл или кликните (CSV/Excel/Parquet)']),
               style={'lineHeight': '60px', 'borderWidth': '0px', 'textAlign': 'center', 'margin': '0'},
               multiple=False)
], style={'border': '2px dashed #3498db', 'borderRadius': '10px', 'backgroundColor': '#f8f9fa', 'padding': '10px', 'cursor': 'pointer'})

upload_area = dbc.Row([
    dbc.Col(upload_component, width=8),
    dbc.Col([
        dbc.Button("CSV", id="btn-download", color="success", className="h-50 w-100 mb-1 shadow-sm", style={'fontSize': '0.8rem'}),
        dcc.Download(id="download-dataframe-csv"),

        dbc.Button("PDF Отчет", id="btn-download-pdf", color="danger", className="h-50 w-100 shadow-sm", style={'fontSize': '0.8rem'}),
        dcc.Download(id="download-report-pdf"),

        dcc.Loading(id="loading-pdf", type="circle", children=html.Div(id="pdf-dump-div"))
    ], width=4, className="d-flex flex-column")
])

app.layout = html.Div([
    dcc.Store(id='file-path', storage_type='session'),
    dcc.Store(id='update-signal', data=0),
    dcc.Store(id='global-context-store', storage_type='session', data={}),
    navbar,
    dbc.Container([
        upload_area,
        dbc.Alert(id='upload-msg', is_open=False, duration=3000, className="mt-3 shadow-sm"),
        html.Div(className="mb-4"),

        dbc.Card([
            dbc.CardHeader(dcc.Tabs(id='tabs', value='tab-overview', children=[
                dcc.Tab(label='Обзор', value='tab-overview'),
                dcc.Tab(label='Качество', value='tab-quality'),
                dcc.Tab(label='Распределения', value='tab-uni'),
                dcc.Tab(label='Целевой анализ', value='tab-target'),
                dcc.Tab(label='Корреляции', value='tab-multi'),
                dcc.Tab(label='Временные ряды', value='tab-ts')
            ])),
            dbc.CardBody(html.Div(id='tab-content'))
        ], className="shadow border-0")
    ], fluid=True, className="mb-5")
])

@app.callback([Output('file-path', 'data'), Output('upload-msg', 'children'), Output('upload-msg', 'is_open')], [Input('upload-data', 'contents')], [State('upload-data', 'filename')])
def upload_file(c, n):
    if not c: return dash.no_update, "", False
    p, e = parse_upload_and_save(c, n)
    return (p, f"Файл загружен: {n}", True) if not e else (None, f"Ошибка: {e}", True)

@app.callback(Output("download-dataframe-csv", "data"), Input("btn-download", "n_clicks"), State("file-path", "data"), prevent_initial_call=True)
def download_data(n, p):
    if not p: return dash.no_update
    return dcc.send_data_frame(load_data(p).to_csv, "cleaned_data.csv", index=False)

@app.callback(
    Output('tab-content', 'children'),
    [Input('tabs', 'value'), Input('file-path', 'data'), Input('update-signal', 'data')],
    [State('global-context-store', 'data')]
)
def render_content(t, p, s, context):
    if not p: return html.Div([html.H3("Добро пожаловать!", className="mb-3"), html.P("Пожалуйста, загрузите файл для начала работы.")], className="text-center p-5 text-muted")
    df = load_data(p)
    if df is None: return dbc.Alert("Ошибка чтения файла", color="danger")

    if context is None: context = {}
    time_col = context.get('time_col', None)

    if t == 'tab-overview': return render_overview_tab(df)
    if t == 'tab-quality': return render_data_quality_tab(df)
    if t == 'tab-uni': return render_univariate_tab(df)
    if t == 'tab-target': return render_target_analysis_tab(df)
    if t == 'tab-multi': return render_multidimensional_tab(df)
    if t == 'tab-ts': return render_time_series_tab(df, default_date_col=time_col)
    return html.Div("404")

@app.callback(
    Output('dup-count-header', 'children'),
    [Input('dup-cols', 'value'), Input('update-signal', 'data')],
    [State('file-path', 'data')]
)
def update_dup_count(subset_cols, s, p):
    if not p:
        return dash.no_update
    
    trig_id = ctx.triggered_id
    if not trig_id:
        return dash.no_update

    df = load_data(p)
    
    if not subset_cols:
        count = df.duplicated().sum()
    else:
        valid_cols = [col for col in subset_cols if col in df.columns]
        if not valid_cols:
            count = df.duplicated().sum()
        else:
            count = df.duplicated(subset=valid_cols).sum()
            
    return f"Всего дублей: {count}"

@app.callback(
    [Output('ts-col-selector-container', 'style'), Output('global-context-store', 'data')],
    [Input('dataset-type-selector', 'value'), Input('global-time-col', 'value')],
    [State('global-context-store', 'data')]
)
def update_context(dtype, time_col, current_data):
    if current_data is None: current_data = {}
    current_data['type'] = dtype
    current_data['time_col'] = time_col

    style = {'display': 'none'}
    if dtype in ['ts', 'panel']:
        style = {'display': 'block'}

    return style, current_data

@app.callback(
    [Output('update-signal', 'data', allow_duplicate=True),
     Output('ov-type-msg', 'children')],
    [Input('btn-ov-type-apply', 'n_clicks')],
    [State('file-path', 'data'),
     State('update-signal', 'data'),
     State('ov-type-col', 'value'),
     State('ov-type-target', 'value')],
    prevent_initial_call=True
)
def change_dtype_callback(n_clicks, p, s, col_to_change, new_type):
    if not n_clicks or not col_to_change or not new_type:
        return dash.no_update, ""

    df = load_data(p)
    df, err = change_column_type(df, col_to_change, new_type)

    if err:
        return dash.no_update, dbc.Alert(f"Ошибка: {err}", color="danger", duration=4000)

    save_data(df, p)
    return s + 1, dbc.Alert(f"Тип колонки '{col_to_change}' успешно изменен на '{new_type}'.", color="success", duration=3000)

@app.callback(
    [Output("modal-dedup", "is_open"),
     Output("dedup-preview-table", "data"),
     Output("dedup-preview-table", "columns"),
     Output("dedup-msg-body", "children")],
    [Input("btn-dedup-check", "n_clicks"), Input("btn-dedup-cancel", "n_clicks"), Input("btn-dedup-confirm", "n_clicks")],
    [State("file-path", "data"), State("dup-cols", "value")],
    prevent_initial_call=True
)
def toggle_dedup_modal(n_check, n_cancel, n_confirm, p, subset_cols):
    ctx_id = ctx.triggered_id
    
    if ctx_id in ["btn-dedup-cancel", "btn-dedup-confirm"]:
        return False, [], [], ""

    if ctx_id == "btn-dedup-check" and p:
        df = load_data(p)
        
        if not subset_cols:
            dups = df[df.duplicated(keep=False)]
            if not dups.empty:
                dups = dups.sort_values(by=list(df.columns))
        else:
            dups = df[df.duplicated(subset=subset_cols, keep=False)]
            if not dups.empty:
                dups = dups.sort_values(by=subset_cols)
        
        count = len(df) - len(df.drop_duplicates(subset=subset_cols))
        
        if dups.empty:
            return True, [], [], "Дубликатов не найдено. Данные чисты."
        
        preview = dups.head(100).to_dict('records')
        cols = [{"name": i, "id": i} for i in dups.columns]
        
        msg = html.Div([
            html.H5(f"Будет удалено строк: {count}", className="text-danger"),
            html.P("Ниже показаны группы дубликатов (включая оригиналы)."),
            html.Small("Показаны первые 100 найденных совпадений.")
        ])
        
        return True, preview, cols, msg

    return False, [], [], ""

@app.callback([Output('update-signal', 'data'), Output('upload-msg', 'children', allow_duplicate=True), Output('upload-msg', 'is_open', allow_duplicate=True), Output('missing-matrix-graph', 'figure')],
              [Input('btn-rename', 'n_clicks'), Input('btn-drop', 'n_clicks'), Input('btn-dedup-confirm', 'n_clicks'), Input('btn-imp-s', 'n_clicks'), Input('btn-imp-g', 'n_clicks'), Input('btn-out-apply', 'n_clicks')],
              [State('file-path', 'data'), State('update-signal', 'data'), State('mgmt-rename-col', 'value'), State('mgmt-new-name', 'value'), State('mgmt-drop-col', 'value'), State('dup-cols', 'value'), State('imp-s-col', 'value'), State('imp-s-strat', 'value'), State('imp-s-val', 'value'), State('imp-g-tgt', 'value'), State('imp-g-by', 'value'), State('imp-g-st', 'value'),
               State('out-col', 'value'), State('out-method', 'value'), State('out-threshold', 'value'), State('out-action', 'value')], prevent_initial_call=True)
def manage_data(b1,b2,b3,b4,b5,b6, p, s, ren_o, ren_n, drop_c, dup_c, is_c, is_st, is_v, ig_t, ig_b, ig_st, oc, om, ot, oa):
    df = load_data(p); tid = ctx.triggered_id; msg = "Действие выполнено"
    try:
        if tid == 'btn-rename': df = rename_column(df, ren_o, ren_n)
        elif tid == 'btn-drop': df = drop_columns(df, drop_c)
        elif tid == 'btn-dedup-confirm':
            df = remove_duplicates(df, dup_c)
            msg = "Дубликаты успешно удалены"
        elif tid == 'btn-imp-s': df = impute_missing_simple(df, is_c, is_st, is_v)
        elif tid == 'btn-imp-g': df = impute_missing_grouped(df, ig_t, ig_b, ig_st)
        elif tid == 'btn-out-apply': df = handle_outliers(df, oc, om, ot, oa)
        save_data(df, p)
        new_matrix = create_missing_matrix(df)
        return s+1, msg, True, new_matrix
    except Exception as e: return dash.no_update, str(e), True, dash.no_update

@app.callback(Output('imp-s-val', 'disabled'), Input('imp-s-strat', 'value'))
def toggle_imp(v): return v != 'value'

@app.callback([Output('out-stats', 'children'), Output('out-graph', 'figure'), Output('out-table-preview', 'data'), Output('out-table-preview', 'columns'), Output('out-table-preview', 'style_data_conditional')],
              [Input('out-col', 'value'), Input('out-method', 'value'), Input('out-threshold', 'value'), Input('file-path', 'data'), Input('update-signal', 'data')])
def update_out_viz(c, m, t, p, s):
    if not c or not p: return "", {}, [], [], []
    df = load_data(p)
    if c not in df.columns: return "Колонка не найдена", {}, [], [], []
    if not pd.api.types.is_numeric_dtype(df[c]): return "Только числовые!", {}, [], [], []

    st = get_outlier_details(df, c, m, float(t) if t else 3.0)
    fig = create_outlier_plots(df, c, st['mask'], st['lower'], st['upper'])

    outliers_df = df[st['mask']].head(50)
    if c in outliers_df.columns:
        cols_order = [c] + [col for col in outliers_df.columns if col != c]
        outliers_df = outliers_df[cols_order]

    cols = [{"name": i, "id": i} for i in outliers_df.columns]
    style_cond = [{'if': {'column_id': c}, 'backgroundColor': '#ffe6e6', 'color': 'black', 'fontWeight': 'bold'}]

    stats_ui = html.Div([html.Span(f"Выбросов: {st['count']} ({st['pct']}%)", className="fw-bold text-danger"), html.Br(), html.Small(f"Границы: {st['lower']} ... {st['upper']}")])
    return stats_ui, fig, outliers_df.to_dict('records'), cols, style_cond

@app.callback(Output('uni-content', 'children'),
              [Input('uni-col', 'value')],
              [State('file-path', 'data')])
def update_uni(c, p):
    if not c or not p: return html.Div()
    df = load_data(p)
    content = html.Div()

    if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
        f1, f2, f3 = create_numeric_plots_detailed(df, c)
        d = df[c].describe()
        norm = check_normality(df, c)
        is_norm = norm['is_normal']

        norm_card = dbc.Card([dbc.CardBody([
            html.H6("Тест на нормальность", className="card-title text-muted mb-1"),
            html.H4(norm['msg'], className=f"mb-0 {'text-success' if is_norm else 'text-danger'}"),
            html.Small(f"p-value: {norm['p']}", className="text-muted")
        ])], className=f"mb-3 shadow-sm border-{ 'success' if is_norm else 'danger' }")

        stats_table = dbc.Table.from_dataframe(
            pd.DataFrame([{"Metric": k, "Value": round(v,2)} for k,v in d.items()]),
            striped=True, size="sm", bordered=False
        )

        content = html.Div([
            dbc.Row([
                dbc.Col(dcc.Graph(figure=f1, style={'height':'350px'}), width=8),
                dbc.Col([norm_card, html.H6("Статистика", className="mt-3"), stats_table], width=4)
            ]),
            dbc.Row([
                dbc.Col(dcc.Graph(figure=f3, style={'height':'350px'}), width=6),
                dbc.Col(dcc.Graph(figure=f2, style={'height':'350px'}), width=6)
            ])
        ])
    else:
        f1, f2 = create_categorical_plots_detailed(df, c)
        content = html.Div([
            dbc.Row([
                dbc.Col(dcc.Graph(figure=f1, style={'height':'400px'}), width=8),
                dbc.Col(dcc.Graph(figure=f2, style={'height':'400px'}), width=4)
            ])
        ])
    return content

@app.callback([Output('target-corr-mini', 'figure'), Output('target-main-plot', 'figure'), Output('target-stats-card', 'children')],
              [Input('target-y', 'value'), Input('target-x', 'value'), Input('target-color', 'value')], [State('file-path', 'data')])
def update_target(y, x, color, p):
    if not y or not p: return {}, {}, ""
    df = load_data(p)
    mini = create_target_corr_plot(get_top_correlations(df, y)) if pd.api.types.is_numeric_dtype(df[y]) else px.bar(title="Target NaN")
    main = create_bivariate_plot(df, x, y, color) if x else px.scatter(title="Выберите Factor (X)")
    stats_card = html.Div()
    if x:
        res = calculate_stat_inference(df, x, y)
        stats_card = dbc.Card([dbc.CardHeader(f"Тест: {res['test']}", className="bg-light fw-bold"), dbc.CardBody([html.H4(res['msg'], className="text-success" if res['sig'] else "text-danger"), html.P(f"Stat: {res['stat']} | p: {res['p']}")])], color="light", outline=False, className="shadow-sm border")
    return mini, main, stats_card

@app.callback(Output('global-corr-graph', 'figure'), [Input('tabs', 'value')], [State('file-path', 'data')])
def update_global_heatmap(tab, p):
    if tab != 'tab-multi' or not p: return {}
    return create_global_correlation_plot(load_data(p))

@app.callback(
    [Output('corr-detail-plot', 'figure'), Output('corr-detail-text', 'children')],
    [Input('global-corr-graph', 'clickData')],
    [State('file-path', 'data')]
)
def drill_down_correlation(clickData, p):
    if not p or not clickData: return {}, "Кликните на ячейку тепловой карты."
    df = load_data(p)
    try:
        col_x = clickData['points'][0]['x']
        col_y = clickData['points'][0]['y']
    except: return {}, "Ошибка."
    if col_x == col_y: return {}, "Выберите разные переменные."
    fig = create_bivariate_plot(df, col_x, col_y)
    fig.update_layout(height=400, title=f"{col_y} vs {col_x}", margin=dict(l=20, r=20, t=40, b=20))
    text = analyze_bivariate(df, col_x, col_y)
    return fig, text

@app.callback(Output('multi-res-area', 'children'), [Input('btn-multi-run', 'n_clicks')], [State('multi-method', 'value'), State('multi-hue', 'value'), State('file-path', 'data')])
def run_projection(n, m, h, p):
    if not n: return html.Div()
    res, msg = perform_dim_reduction(load_data(p), m, h)
    if 'error' in res: return dbc.Alert(msg, color="danger")
    fig = create_dim_reduction_plot(res['df'], h)
    det = html.Div()
    top_alert = dbc.Alert(msg, color="info") if m != 'PCA' else html.Div()
    if m == 'PCA':
        det = dbc.Row([dbc.Col(dcc.Graph(figure=create_scree_plot(res['explained_variance'], res['n_95'])), width=6), dbc.Col(dcc.Graph(figure=create_loadings_plot(res['loadings'])), width=6)])
    return html.Div([top_alert, dcc.Graph(figure=fig, style={'height':'600px'}), det])

@app.callback([Output('ts-scan-table', 'data'), Output('ts-scan-table', 'columns')],
              [Input('btn-ts-scan', 'n_clicks')], [State('ts-scan-date', 'value'), State('ts-scan-freq', 'value'), State('file-path', 'data')])
def update_ts_scanner(n, date_col, freq, p):
    if not n or not date_col: return [], []
    df = load_data(p)
    report = scan_stationarity_batch(df, date_col, freq if freq else 'ORIG')
    cols = [{"name": i, "id": i} for i in report.columns]
    return report.to_dict('records'), cols

@app.callback(
    [Output('ts-res-area', 'children'), Output('ts-insight-area', 'children')],
    [Input('btn-ts-run', 'n_clicks')],
    [State('ts-date', 'value'), State('ts-val', 'value'), State('ts-freq', 'value'), State('ts-window', 'value'),
     State('ts-diff', 'value'), State('file-path', 'data')]
)
def run_ts(n, d, v, f, w, diff, p):
    if not n: return html.Div(), html.Div()
    res = analyze_time_series_deep(load_data(p), d, v, f, int(w), int(diff) if diff else 0)
    if "error" in res: return dbc.Alert(res['error'], color="danger"), html.Div()

    f1, f2 = create_ts_plots(res)
    insight_text = interpret_time_series_results(res)
    alert_color = "success" if "Стационарен" in insight_text else "warning"
    simple_alert = dbc.Alert(dcc.Markdown(insight_text), color=alert_color, className="mb-3 fw-bold")

    return html.Div([dcc.Graph(figure=f1), html.Hr(), dcc.Graph(figure=f2)]), simple_alert

@app.callback(
    Output("download-report-pdf", "data"),
    Input("btn-download-pdf", "n_clicks"),
    [State("file-path", "data"), State('global-context-store', 'data')],
    prevent_initial_call=True
)
def download_pdf_report(n, p, context):
    if not n or not p: return dash.no_update
    df = load_data(p)
    if df is None: return dash.no_update
    try:
        pdf_bytes = generate_pdf_report(df, context)
        return dcc.send_bytes(pdf_bytes, filename="eda_report.pdf")
    except Exception as e:
        print(f"Error generating PDF: {e}")
        return dash.no_update

if __name__ == '__main__':
    app.run(debug=True)
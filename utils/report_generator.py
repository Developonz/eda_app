import os
import tempfile
import sys
import platform
import numpy as np
from fpdf import FPDF
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Импорты ваших утилит
from utils.analyzer import (
    get_dataset_overview, 
    generate_quick_observations, 
    check_normality, 
    scan_stationarity_batch, 
    get_outlier_details
)
from utils.visualizer import (
    create_missing_bar, 
    create_missing_matrix
)

ASSETS_DIR = "assets"
if not os.path.exists(ASSETS_DIR):
    os.makedirs(ASSETS_DIR)

# --- ШРИФТЫ ---
def get_system_font():
    """Ищем Arial в Windows для кириллицы"""
    if platform.system() == "Windows":
        font_dir = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
        arial = os.path.join(font_dir, "arial.ttf")
        arial_bd = os.path.join(font_dir, "arialbd.ttf")
        if os.path.exists(arial) and os.path.exists(arial_bd):
            return arial, arial_bd
    return None, None

def clean_text(text):
    """Убираем эмодзи и спецсимволы"""
    if not isinstance(text, str): return str(text)
    replacements = {
        "✅": "[OK]", "❌": "[NO]", "⚠️": "[!]", "💡": "[INFO]",
        "📈": "", "🛑": "[STOP]", "⚡": "[!]", "🔑": "[ID]",
        "⚖️": "", "➡️": "->", "📋": "", "⏳": "", "🏭": "", "⚙️": ""
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text

class AnalyticalReport(FPDF):
    def __init__(self):
        # L = Landscape (Альбомная), A4
        super().__init__(orientation='L', unit='mm', format='A4')
        
        self.font_path, self.bold_path = get_system_font()
        self.use_custom = False
        
        if self.font_path:
            try:
                self.add_font("ArialCustom", "", self.font_path)
                self.add_font("ArialCustom", "B", self.bold_path)
                self.use_custom = True
            except: pass
        
        self.set_auto_page_break(auto=True, margin=15)
        self.page_width_effective = 277 
        self.bottom_margin_threshold = 185

    def set_font_safe(self, style="", size=11):
        family = "ArialCustom" if self.use_custom else "Arial"
        self.set_font(family, style, size)

    def write_safe(self, text):
        clean = clean_text(text)
        if not self.use_custom:
            clean = clean.encode('latin-1', 'replace').decode('latin-1')
        self.multi_cell(0, 6, clean)
        self.ln(2)

    def ensure_space(self, h):
        if self.get_y() + h > self.bottom_margin_threshold:
            self.add_page()

    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font_safe("", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def chapter_title(self, title):
        self.add_page()
        self.set_font_safe("B", 18)
        self.set_fill_color(50, 50, 50) 
        self.set_text_color(255, 255, 255)
        self.cell(0, 12, f"  {clean_text(title)}", ln=True, fill=True, align='L')
        self.set_text_color(0, 0, 0)
        self.ln(5)

    def add_plot(self, fig, h=130, w=270):
        self.ensure_space(h)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            try:
                fig.write_image(tmp.name, format="png", engine="kaleido", scale=2, width=1200, height=800)
                x_pos = (297 - w) / 2
                self.image(tmp.name, w=w, h=h, x=x_pos)
                self.ln(5)
            except Exception as e:
                self.write_safe(f"Plot Error: {e}")
            finally:
                tmp.close()
                try: os.unlink(tmp.name)
                except: pass

    def add_smart_table(self, df, color_rules=None):
        """
        color_rules: dict { 'ColumnName': lambda val: (r,g,b) or None }
        """
        if df.empty: return

        display_df = df.astype(str)
        
        # Расчет ширины
        sample_df = display_df.head(50)
        col_widths = []
        for col in display_df.columns:
            max_val_len = sample_df[col].map(lambda x: len(clean_text(x))).max()
            header_len = len(clean_text(str(col)))
            w = max(max_val_len, header_len)
            col_widths.append(w)

        total_chars = sum(col_widths)
        if total_chars == 0: total_chars = 1
        final_widths = [(w / total_chars) * 275 for w in col_widths]

        self.set_font_safe("B", 9)
        line_height = 6

        def print_header():
            self.set_fill_color(230, 230, 230)
            self.set_font_safe("B", 9)
            self.set_text_color(0, 0, 0) # Reset text color
            for i, col in enumerate(display_df.columns):
                txt = clean_text(str(col))
                max_chars = int(final_widths[i] * 0.45) 
                if len(txt) > max_chars: txt = txt[:max_chars]
                self.cell(final_widths[i], line_height, txt, border=1, align='C', fill=True)
            self.ln()

        self.ensure_space(line_height * 2)
        print_header()

        self.set_font_safe("", 9)
        for _, row in display_df.iterrows():
            if self.get_y() > self.bottom_margin_threshold: 
                self.add_page()
                print_header()
                self.set_font_safe("", 9)

            for i, col in enumerate(display_df.columns):
                txt = clean_text(row[col])
                
                # --- ЛОГИКА ОКРАСКИ ---
                fill = False
                if color_rules and col in color_rules:
                    # Вызываем функцию цвета, передавая исходное значение
                    # (но нужно быть аккуратным с типами, передаем строку из display_df или raw?)
                    # Лучше передать строку, а внутри функции парсить
                    color_rgb = color_rules[col](txt)
                    if color_rgb:
                        self.set_fill_color(*color_rgb)
                        fill = True
                # -----------------------

                max_chars = int(final_widths[i] * 0.45)
                if len(txt) > max_chars: txt = txt[:max_chars] + ".."
                
                self.cell(final_widths[i], line_height, txt, border=1, align='C', fill=fill)
                
                # Сброс цвета после ячейки
                if fill: 
                    self.set_fill_color(255, 255, 255)
                    self.set_text_color(0, 0, 0)
            self.ln()
        self.ln(5)

# --- ФУНКЦИИ ДЛЯ ЦВЕТОВ ---
def color_correlation(val_str):
    try:
        v = float(val_str)
    except:
        return None
    
    # Сильная связь (>0.75) - Красный
    if v >= 0.75: return (255, 180, 180)
    # Средняя связь (>0.3) - Светло-красный
    if v >= 0.3: return (255, 235, 235)
    # Сильная обратная (<-0.75) - Синий
    if v <= -0.75: return (180, 180, 255)
    # Средняя обратная (<-0.3) - Светло-синий
    if v <= -0.3: return (235, 235, 255)
    
    return None

def color_stationarity(val_str):
    # У нас текст "[OK] Да" или "[NO] Нет" (после очистки)
    # Или "✅ Да" (до очистки, но в таблицу идет уже очищенный)
    if "Да" in val_str or "OK" in val_str:
        return (210, 255, 210) # Зеленый
    if "Нет" in val_str or "NO" in val_str:
        return (255, 210, 210) # Красный
    return None

def generate_pdf_report(df, context=None):
    pdf = AnalyticalReport()
    
    # --- 1. ОБЗОР ---
    pdf.chapter_title("1. Обзор данных")
    overview = get_dataset_overview(df)
    pdf.set_font_safe("B", 12)
    pdf.write_safe(f"Сводка: {overview['rows']} строк, {overview['cols']} колонок | Дубликатов: {overview['duplicates']}")
    pdf.ln(2)

    # 1.1 Таблица типов
    pdf.ensure_space(30)
    pdf.set_font_safe("B", 11)
    pdf.write_safe("Типы данных по колонкам:")
    dtype_df = df.dtypes.astype(str).reset_index()
    dtype_df.columns = ['Признак', 'Тип данных']
    pdf.add_smart_table(dtype_df)

    # 1.2 Pie Chart
    pdf.ensure_space(110)
    pdf.set_font_safe("B", 14) 
    pdf.cell(0, 10, clean_text("Распределение типов данных (Сводка):"), ln=True)
    
    dtypes_count = df.dtypes.astype(str).value_counts().reset_index()
    dtypes_count.columns = ['Type', 'Count']
    fig_ov = px.pie(dtypes_count, values='Count', names='Type', 
                    color_discrete_sequence=px.colors.qualitative.Pastel)
    fig_ov.update_traces(textposition='inside', textinfo='percent+label', textfont_size=24, textfont_color='#333333')
    fig_ov.update_layout(height=500, width=700, template="plotly_white", margin=dict(t=20, b=20),
                         legend=dict(font=dict(size=18), orientation="v", y=0.5))
    pdf.add_plot(fig_ov, h=100, w=160)

    # --- 2. ПРОПУСКИ ---
    pdf.chapter_title("2. Анализ пропусков")
    missing_sum = df.isnull().sum()
    if missing_sum.sum() == 0:
        pdf.write_safe("Пропусков в данных не обнаружено.")
    else:
        pdf.ensure_space(130)
        pdf.write_safe("Матрица пропусков:")
        fig_matrix = create_missing_matrix(df)
        fig_matrix.update_layout(height=600, width=1000)
        pdf.add_plot(fig_matrix, h=120, w=250)

        pdf.ensure_space(110)
        pdf.write_safe("Количество пропусков (Bar Chart):")
        fig_miss = create_missing_bar(df)
        pdf.add_plot(fig_miss, h=100, w=250)
        
        pdf.ensure_space(30)
        pdf.write_safe("Детальная таблица пропусков:")
        miss_df = missing_sum.reset_index()
        miss_df.columns = ['Колонка', 'Кол-во пропусков']
        miss_df = miss_df[miss_df['Кол-во пропусков'] > 0].sort_values('Кол-во пропусков', ascending=False)
        miss_df['%'] = (miss_df['Кол-во пропусков'] / len(df) * 100).round(2).astype(str) + '%'
        pdf.add_smart_table(miss_df)

    # --- 3. СТАТИСТИКА ---
    pdf.chapter_title("3. Статистические показатели")
    num_cols = df.select_dtypes(include=['number']).columns
    if len(num_cols) > 0:
        pdf.write_safe("Описательная статистика (Все числовые признаки):")
        desc = df.describe().T.reset_index().rename(columns={'index': 'Признак'})
        desc = desc.round(3)
        desc = desc[['Признак', 'count', 'mean', 'std', 'min', '50%', 'max']]
        pdf.add_smart_table(desc)
    else:
        pdf.write_safe("Числовые признаки отсутствуют.")

    # --- 4. ВЫБРОСЫ ---
    pdf.chapter_title("4. Анализ выбросов (IQR Method)")
    out_summary = []
    for c in num_cols:
        d = get_outlier_details(df, c)
        if d['count'] > 0:
            out_summary.append({
                "Признак": c, "Выбросов": d['count'], "%": d['pct'], 
                "Нижняя": d['lower'], "Верхняя": d['upper']
            })
    
    if out_summary:
        out_df = pd.DataFrame(out_summary).sort_values('%', ascending=False)
        
        pdf.ensure_space(110)
        pdf.write_safe("Топ переменных по доле выбросов:")
        fig_out_bar = px.bar(out_df.head(15), x='Признак', y='%', text_auto=True)
        fig_out_bar.update_layout(template="plotly_white", xaxis_tickangle=45)
        pdf.add_plot(fig_out_bar, h=100, w=260)
        
        pdf.ensure_space(30)
        pdf.write_safe("Полная таблица выбросов:")
        pdf.add_smart_table(out_df)
    else:
        pdf.write_safe("Выбросов не обнаружено.")

    # --- 5. КОРРЕЛЯЦИЯ ---
    pdf.chapter_title("5. Корреляционный анализ")
    if len(num_cols) > 1:
        pdf.write_safe("Таблица парных корреляций (Цветом выделена сила связи):")
        
        corr_matrix = df.select_dtypes(include=['number']).corr()
        corr_data = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(len(cols)):
                if i == j: continue
                c1 = cols[i]
                c2 = cols[j]
                val = corr_matrix.iloc[i, j]
                corr_data.append({
                    "Признак A": c1,
                    "Признак B": c2,
                    "Корреляция": round(val, 4),
                    "Abs": abs(val)
                })
        
        if corr_data:
            corr_df = pd.DataFrame(corr_data)
            corr_df = corr_df.sort_values(by=['Признак A', 'Abs'], ascending=[True, False])
            corr_df = corr_df.drop(columns=['Abs'])
            
            # --- ПРИМЕНЯЕМ ЦВЕТА ---
            pdf.add_smart_table(corr_df, color_rules={
                'Корреляция': color_correlation
            })
        else:
            pdf.write_safe("Нет данных.")
    else:
        pdf.write_safe("Недостаточно данных.")

    # --- 6. ВРЕМЕННЫЕ РЯДЫ ---
    if context and context.get('type') == 'ts':
        time_col = context.get('time_col')
        if time_col and time_col in df.columns:
            pdf.chapter_title(f"6. Временные ряды: {time_col}")
            
            pdf.write_safe("Тест Дики-Фуллера (Стационарность):")
            report = scan_stationarity_batch(df, time_col)
            

            pdf.add_smart_table(report, color_rules={
                'Стационарен?': color_stationarity
            })

    return bytes(pdf.output(dest='S'))
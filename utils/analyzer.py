import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats

def get_dataset_overview(df):
    """
    Возвращает словарь с ключевыми метриками датасета.
    """
    # Память в МБ
    memory_usage = df.memory_usage(deep=True).sum() / 1024 ** 2
    
    # Дубликаты
    duplicates = df.duplicated().sum()
    
    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "duplicates": duplicates,
        "duplicates_pct": round((duplicates / df.shape[0]) * 100, 2),
        "memory_mb": round(memory_usage, 2)
    }

def get_variables_summary(df):
    """
    Создает сводную таблицу по всем колонкам:
    - Имя
    - Тип данных
    - Количество пропусков (%)
    - Количество уникальных значений
    """
    summary_data = []
    
    for col in df.columns:
        # Определение типа
        dtype = str(df[col].dtype)
        
        # Пропуски
        missing = df[col].isnull().sum()
        missing_pct = round((missing / len(df)) * 100, 1)
        
        # Уникальные
        unique = df[col].nunique()
        
        summary_data.append({
            "Column": col,
            "Type": dtype,
            "Missing": missing,
            "Missing (%)": missing_pct,
            "Unique": unique
        })
        
    return pd.DataFrame(summary_data)


def get_outlier_details(df, col):
    """
    Считает границы выбросов по методу IQR (Interquartile Range).
    Возвращает: количество выбросов, границы (lower, upper), процент от всего датасета.
    """
    # Удаляем NaN для расчета
    series = df[col].dropna()
    
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    # Находим выбросы
    outliers = series[(series < lower_bound) | (series > upper_bound)]
    count = len(outliers)
    pct = round((count / len(df)) * 100, 2)
    
    return {
        "count": count,
        "pct": pct,
        "lower": round(lower_bound, 2),
        "upper": round(upper_bound, 2),
        "iqr": round(iqr, 2)
    }

def remove_outliers_iqr(df, col):
    """
    Удаляет строки, содержащие выбросы в указанной колонке.
    """
    details = get_outlier_details(df, col)
    lower = details['lower']
    upper = details['upper']
    
    # Фильтруем (оставляем нормальные значения + NaN, так как NaN это не выбросы в этом контексте)
    # Используем fillna для логического условия, чтобы не потерять пустые строки
    mask = (df[col] >= lower) & (df[col] <= upper)
    # Также оставляем строки, где само значение NaN (их чистить нужно отдельно)
    mask = mask | df[col].isna()
    
    df_clean = df[mask].copy()
    return df_clean

def generate_insights(df):
    """
    Анализирует датафрейм и генерирует список текстовых инсайтов.
    Возвращает список словарей: {'message': str, 'level': str (info/warning/danger)}
    """
    insights = []
    
    # 1. Проверка пропусков (Missing Values)
    missing_series = df.isnull().mean()
    high_missing = missing_series[missing_series > 0.5] # Больше 50%
    if not high_missing.empty:
        for col, pct in high_missing.items():
            insights.append({
                "message": f"⚠️ В столбце '{col}' пропущено {round(pct*100, 1)}% значений. Рекомендуется удалить столбец.",
                "level": "danger"
            })
    
    moderate_missing = missing_series[(missing_series > 0.05) & (missing_series <= 0.5)]
    if not moderate_missing.empty:
        for col, pct in moderate_missing.items():
            insights.append({
                "message": f"📝 Столбец '{col}' содержит {round(pct*100, 1)}% пропусков. Требуется заполнение (imputation).",
                "level": "warning"
            })

    # 2. Проверка дубликатов
    dup_count = df.duplicated().sum()
    if dup_count > 0:
         insights.append({
                "message": f"♻️ Обнаружено {dup_count} полных дубликатов строк.",
                "level": "warning"
            })

    # 3. Корреляции (только для числовых)
    numeric_df = df.select_dtypes(include=['number'])
    if numeric_df.shape[1] > 1:
        corr_matrix = numeric_df.corr().abs()
        
        # Проходим по верхнему треугольнику матрицы, чтобы не дублировать пары
        # и не брать диагональ (где корреляция всегда 1)
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                val = corr_matrix.iloc[i, j]
                if val > 0.85:
                    insights.append({
                        "message": f"🔗 Очень сильная корреляция ({round(val, 2)}) между '{cols[i]}' и '{cols[j]}'. Возможна мультиколлинеарность.",
                        "level": "info"
                    })
    
    # 4. Константные колонки (одно значение)
    for col in df.columns:
        if df[col].nunique() == 1:
            insights.append({
                "message": f"🛑 Столбец '{col}' содержит только одно значение. Он не несет информации.",
                "level": "danger"
            })

    # 5. Дисбаланс классов (для категориальных с малым числом уник. значений)
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        if df[col].nunique() < 5: # Если мало категорий (напр. Пол, Класс)
            top_freq = df[col].value_counts(normalize=True).iloc[0]
            if top_freq > 0.90:
                insights.append({
                    "message": f"⚖️ Сильный дисбаланс в столбце '{col}': доминирующая категория занимает {round(top_freq*100)}%.",
                    "level": "warning"
                })

    # Если ничего критичного не нашли
    if not insights:
        insights.append({
            "message": "✅ Данные выглядят чистыми. Критических аномалий не обнаружено.",
            "level": "success"
        })
        
    return insights


def calculate_vif(df):
    """
    Рассчитывает Variance Inflation Factor (VIF) для проверки мультиколлинеарности.
    """
    # Берем только числа и удаляем NaN (VIF не работает с NaN)
    df_numeric = df.select_dtypes(include=['number']).dropna()
    
    # Если колонок меньше 2, мультиколлинеарность считать нет смысла
    if df_numeric.shape[1] < 2:
        return pd.DataFrame()

    # VIF требует константу, но для грубой оценки в EDA можно считать напрямую
    # Если будет ошибка (Singular matrix), значит корреляция идеальная (1.0)
    try:
        vif_data = pd.DataFrame()
        vif_data["Feature"] = df_numeric.columns
        vif_data["VIF"] = [variance_inflation_factor(df_numeric.values, i) 
                           for i in range(len(df_numeric.columns))]
        
        # Сортируем: чем выше VIF, тем хуже
        vif_data = vif_data.sort_values(by="VIF", ascending=False)
        return vif_data
    except Exception as e:
        print(f"VIF Error: {e}")
        return pd.DataFrame() # Пустой, если ошибка

def check_normality(df, col):
    """
    Проверяет гипотезу о нормальном распределении.
    Использует D’Agostino’s K^2 Test.
    H0: Выборка имеет гауссовское распределение.
    """
    data = df[col].dropna()
    
    # Тест требует хотя бы 8 значений
    if len(data) < 8:
        return {"p_value": 0, "is_normal": False, "message": "Мало данных"}

    stat, p = stats.normaltest(data)
    
    # Уровень значимости 0.05
    alpha = 0.05
    is_normal = p > alpha
    
    message = "Распределение вероятно нормальное (Gaussian)" if is_normal else "Распределение не нормальное"
    
    return {
        "statistic": round(stat, 3),
        "p_value": round(p, 5), # Округляем до 5 знаков
        "is_normal": is_normal,
        "message": message
    }
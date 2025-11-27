import pandas as pd
import numpy as np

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
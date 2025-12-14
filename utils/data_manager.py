# utils/data_manager.py

import base64
import io
import os
import pandas as pd
import numpy as np
import uuid
from utils.analyzer import get_outlier_details

CACHE_DIR = 'data_cache'
if not os.path.exists(CACHE_DIR): os.makedirs(CACHE_DIR)

def parse_upload_and_save(contents, filename):
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        if 'csv' in filename.lower():
            try: df = pd.read_csv(io.StringIO(decoded.decode('utf-8')), sep=None, engine='python')
            except: df = pd.read_csv(io.StringIO(decoded.decode('cp1251')), sep=None, engine='python')
        elif 'xls' in filename.lower(): df = pd.read_excel(io.BytesIO(decoded))
        # --- ДОБАВЛЕНО ---
        elif 'parquet' in filename.lower(): df = pd.read_parquet(io.BytesIO(decoded))
        # -----------------
        else: return None, "Формат не поддерживается"
        
        df.columns = df.columns.str.strip()
        file_id = str(uuid.uuid4())
        save_path = os.path.join(CACHE_DIR, f"{file_id}.parquet")
        df.to_parquet(save_path)
        return save_path, None
    except Exception as e: return None, str(e)

def load_data(file_path):
    if file_path and os.path.exists(file_path):
        try: return pd.read_parquet(file_path)
        except: return None
    return None

def save_data(df, file_path):
    try:
        if file_path: df.to_parquet(file_path); return True
        return False
    except: return False

# --- МОДИФИКАЦИЯ ДАННЫХ ---

def rename_column(df, old_name, new_name):
    if old_name in df.columns and new_name: return df.rename(columns={old_name: new_name})
    return df

def change_column_type(df, col, new_type):
    if col not in df.columns: return df, "Колонка не найдена"
    try:
        if new_type == 'int': df[col] = pd.to_numeric(df[col], errors='coerce').astype('Int64')
        elif new_type == 'float': df[col] = pd.to_numeric(df[col], errors='coerce')
        elif new_type == 'str': df[col] = df[col].astype(str)
        elif new_type == 'datetime': df[col] = pd.to_datetime(df[col], errors='coerce')
        elif new_type == 'bool':
            if df[col].dtype == 'object': 
                df[col] = df[col].map({'True':True,'False':False,'1':True,'0':False}).fillna(False).astype(bool)
            else: 
                df[col] = df[col].astype(bool)
        return df, None
    except Exception as e: return None, str(e)

def drop_columns(df, cols):
    if isinstance(cols, str): cols = [cols]
    existing = [c for c in cols if c in df.columns]
    if existing: return df.drop(columns=existing)
    return df

def remove_duplicates(df, subset_cols=None):
    if not subset_cols: return df.drop_duplicates()
    valid_cols = [c for c in subset_cols if c in df.columns]
    if valid_cols: return df.drop_duplicates(subset=valid_cols)
    return df

def impute_missing_simple(df, col, strategy, fill_value=None):
    if col not in df.columns: return df
    if strategy == 'drop': return df.dropna(subset=[col])
    if strategy == 'value': return df.fillna({col: fill_value})
    
    val = None
    if strategy == 'mean' and pd.api.types.is_numeric_dtype(df[col]): val = df[col].mean()
    elif strategy == 'median' and pd.api.types.is_numeric_dtype(df[col]): val = df[col].median()
    elif strategy == 'mode': 
        m = df[col].mode()
        if not m.empty: val = m[0]
        
    if val is not None: return df.fillna({col: val})
    return df

def impute_missing_grouped(df, target_col, group_col, strategy):
    if target_col not in df.columns or group_col not in df.columns: return df
    if strategy == 'mean': func = 'mean'
    elif strategy == 'median': func = 'median'
    elif strategy == 'mode': func = lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan
    else: return df
    filled = df.groupby(group_col)[target_col].transform(func)
    df[target_col] = df[target_col].fillna(filled)
    if df[target_col].isnull().sum() > 0:
        if strategy == 'mean': df[target_col] = df[target_col].fillna(df[target_col].mean())
        elif strategy == 'median': df[target_col] = df[target_col].fillna(df[target_col].median())
        elif strategy == 'mode': 
            m = df[target_col].mode()
            if not m.empty: df[target_col] = df[target_col].fillna(m[0])
    return df

# --- OUTLIER HANDLING (UPDATED) ---
def handle_outliers(df, col, method='iqr', threshold=3, action='drop'):
    # Сначала ищем выбросы (используем ту же логику, что в analyzer)
    details = get_outlier_details(df, col, method, float(threshold))
    mask = details['mask']
    
    if not mask.any(): return df
    
    if action == 'drop':
        # Удаляем строки, где mask == True
        return df[~mask].copy()
    
    elif action == 'clip':
        # Винзоризация: заменяем на границы
        lower, upper = details['lower'], details['upper']
        df[col] = df[col].clip(lower=lower, upper=upper)
        return df
        
    elif action == 'median':
        # Заменяем медианой "нормальных" данных
        normal_median = df.loc[~mask, col].median()
        df.loc[mask, col] = normal_median
        return df
        
    elif action == 'nan':
        # Ставим NaN
        df.loc[mask, col] = np.nan
        return df
        
    return df
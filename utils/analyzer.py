import pandas as pd
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf

# --- BASICS ---
def get_dataset_overview(df):
    return {
        "rows": df.shape[0], "cols": df.shape[1],
        "duplicates": df.duplicated().sum(),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2)
    }

def get_variables_summary(df):
    summary = []
    for col in df.columns:
        dtype_str = str(df[col].dtype)
        # --- ВОТ ИСПРАВЛЕНИЕ ---
        # Приводим 'int64', 'float64', 'object' к простым именам
        simple_type = 'other'
        if 'int' in dtype_str: simple_type = 'int'
        elif 'float' in dtype_str: simple_type = 'float'
        elif 'object' in dtype_str: simple_type = 'str'
        elif 'datetime' in dtype_str: simple_type = 'datetime'
        elif 'bool' in dtype_str: simple_type = 'bool'
        # -------------------------

        summary.append({
            "Column": col,
            "Type": simple_type, # Используем простое имя
            "Missing": df[col].isnull().sum(),
            "Missing (%)": round(df[col].isnull().mean() * 100, 1),
            "Unique": df[col].nunique()
        })
    return pd.DataFrame(summary)

def generate_quick_observations(df):
    obs = []
    rows = len(df)
    if rows == 0: return []

    # 1. DUPLICATES (Дубликаты строк)
    dup_rows = df.duplicated().sum()
    if dup_rows > 0:
        obs.append({
            "col": "Dataset", 
            "type": "danger", 
            "badge": "Duplicates",
            "msg": f"Обнаружено {dup_rows} ({dup_rows/rows:.1%}) полных дубликатов строк."
        })

    # 2. CORRELATIONS (Высокая корреляция - Мультиколлинеарность)
    # Считаем только для numeric, чтобы не зависало
    try:
        num_cols = df.select_dtypes(include=['number']).columns
        if len(num_cols) > 1:
            # Если данных слишком много, берем семпл для скорости
            df_corr = df[num_cols].sample(min(rows, 10000)) if rows > 10000 else df[num_cols]
            corr_matrix = df_corr.corr().abs()
            # Берем верхний треугольник, чтобы не дублировать (A-B и B-A)
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            # Ищем корреляции > 0.95
            to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
            
            for col in to_drop:
                # Находим с кем коррелирует
                correlated_with = upper.index[upper[col] > 0.95].tolist()
                obs.append({
                    "col": col,
                    "type": "warning",
                    "badge": "High Correlation",
                    "msg": f"Сильно коррелирует с: {', '.join(correlated_with)}. (Мультиколлинеарность)"
                })
    except:
        pass # Игнорируем ошибки корреляции, если данные грязные

    # 3. COLUMN LEVEL CHECKS
    for col in df.columns:
        series = df[col]
        n_unique = series.nunique()
        n_missing = series.isnull().sum()
        pct_missing = n_missing / rows
        
        # A. CONSTANT (Константа)
        if n_unique <= 1 and n_missing < rows:
            val = series.dropna().iloc[0] if n_unique == 1 else "NaN"
            obs.append({
                "col": col, "type": "danger", "badge": "Constant",
                "msg": f"Имеет единственное значение: '{val}'."
            })
            continue # Если константа, дальше не проверяем

        # B. MISSING (Пропуски)
        if pct_missing > 0.5: # Более 50%
            obs.append({
                "col": col, "type": "danger", "badge": "Missing",
                "msg": f"Пропущено {pct_missing:.1%} данных."
            })
        elif n_missing > 0:
            obs.append({
                "col": col, "type": "info", "badge": "Missing",
                "msg": f"Имеет {n_missing} ({pct_missing:.1%}) пропусков."
            })

        # C. HIGH CARDINALITY (Много уникальных - для строк)
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
            # Если уникальных значений почти столько же сколько строк (но не 1 в 1)
            pct_unique = n_unique / rows
            if n_unique == rows:
                obs.append({
                    "col": col, "type": "success", "badge": "Unique Key",
                    "msg": "Все значения уникальны. Возможный ID/Primary Key."
                })
            elif pct_unique > 0.9 and rows > 50:
                obs.append({
                    "col": col, "type": "warning", "badge": "High Cardinality",
                    "msg": f"Очень много уникальных значений ({n_unique}). Не рекомендуется для группировки."
                })

        # D. NUMERIC CHECKS
        if pd.api.types.is_numeric_dtype(series):
            # Zeros (Нули)
            n_zeros = (series == 0).sum()
            pct_zeros = n_zeros / rows
            
            # Игнорируем, если колонка бинарная (состоит только из 0 и 1)
            is_binary = n_unique == 2 and set(series.dropna().unique()) <= {0, 1}
            
            if not is_binary and pct_zeros > 0.1: # Больше 10% нулей
                obs.append({
                    "col": col, "type": "info", "badge": "Zeros",
                    "msg": f"Содержит {pct_zeros:.1%} нулей."
                })
            
            # Negatives (Отрицательные - опционально, иногда полезно знать)
            # n_neg = (series < 0).sum()
            # if n_neg > 0: ... (можно добавить, если нужно)

            # Infinite
            n_inf = np.isinf(series).sum()
            if n_inf > 0:
                obs.append({
                    "col": col, "type": "danger", "badge": "Infinite",
                    "msg": f"Содержит {n_inf} бесконечных значений (inf)."
                })

            # Skewness (Только экстремальная, чтобы не раздражать)
            # Обычный порог 3, мы ставим 20, чтобы ловить только совсем 'улетевшие' хвосты
            skew = series.skew()
            if abs(skew) > 20: 
                obs.append({
                    "col": col, "type": "warning", "badge": "Skewed",
                    "msg": f"Экстремальная асимметрия (skew={skew:.1f}). Рекомендуется логарифмирование."
                })

    if not obs:
        obs.append({
            "col": "Dataset", "type": "success", "badge": "Clean",
            "msg": "Явных проблем в структуре данных не обнаружено."
        })
        
    return obs

# --- НОВАЯ ФУНКЦИЯ ИНТЕРПРЕТАЦИИ РАСПРЕДЕЛЕНИЯ ---
def analyze_distribution(df, col):
    """Возвращает текстовое описание и советы для одной колонки"""
    series = df[col].dropna()
    if len(series) == 0: return {"status": "Пусто", "text": "Нет данных."}
    
    desc = series.describe()
    skew = series.skew()
    kurt = series.kurtosis()
    
    # 1. Анализ формы
    if abs(skew) < 0.5: form = "симметричное (похоже на нормальное)."
    elif skew > 0: form = f"скошено вправо (хвост справа). Среднее ({desc['mean']:.2f}) > Медианы ({desc['50%']:.2f})."
    else: form = "скошено влево (хвост слева)."
    
    # 2. Выбросы (грубая оценка по 3 сигмам)
    z_scores = np.abs(stats.zscore(series))
    outliers_pct = (z_scores > 3).sum() / len(series) * 100
    
    outlier_text = "Выбросов почти нет."
    if outliers_pct > 1: outlier_text = f"Обнаружено ~{outliers_pct:.1f}% потенциальных выбросов (значения далеко от среднего)."
    
    # 3. Совет
    advice = "Данные выглядят хорошо."
    if abs(skew) > 2: advice = "💡 Совет: Из-за сильной скошенности попробуйте применить логарифмирование (Log Scale) или удаление выбросов."
    if outliers_pct > 5: advice = "⚠️ Внимание: Много выбросов. Проверьте вкладку 'Качество' -> 'Выбросы'."
    
    full_text = [
        f"**Форма:** Распределение {form}",
        f"**Разброс:** {outlier_text}",
        f"**Статистика:** Min: {desc['min']:.2f}, Max: {desc['max']:.2f}, Mean: {desc['mean']:.2f}",
        advice
    ]
    
    return full_text

# --- BASICS ---
def get_dataset_overview(df):
    return {
        "rows": df.shape[0], "cols": df.shape[1],
        "duplicates": df.duplicated().sum(),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2)
    }

def get_variables_summary(df):
    summary = []
    for col in df.columns:
        summary.append({
            "Column": col,
            "Type": str(df[col].dtype),
            "Missing": df[col].isnull().sum(),
            "Missing (%)": round(df[col].isnull().mean() * 100, 1),
            "Unique": df[col].nunique()
        })
    return pd.DataFrame(summary)



# --- OUTLIERS ---
def get_outlier_details(df, col, method='iqr', threshold=3):
    series = df[col].dropna()
    if len(series) == 0: 
        return {"count": 0, "pct": 0, "lower": 0, "upper": 0, "mask": pd.Series([False]*len(df), index=df.index)}
    
    if method == 'iqr':
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
    elif method == 'zscore':
        z_scores = np.abs(stats.zscore(series))
        mask = pd.Series(z_scores > threshold, index=series.index)
        mean, std = series.mean(), series.std()
        lower, upper = mean - threshold*std, mean + threshold*std
    else:
        return {"count": 0, "pct": 0, "lower": 0, "upper": 0, "mask": pd.Series([False]*len(df), index=df.index)}

    full_mask = pd.Series(False, index=df.index)
    full_mask.loc[mask.index] = mask

    return {
        "count": mask.sum(), 
        "pct": round(mask.sum()/len(df)*100, 2), 
        "lower": round(lower, 2), 
        "upper": round(upper, 2),
        "mask": full_mask
    }

def check_normality(df, col):
    data = df[col].dropna()
    if len(data) < 8 or data.nunique() <= 1: return {"is_normal": False, "p": 0, "msg": "Мало данных"}
    try:
        stat, p = stats.normaltest(data)
        return {"is_normal": p > 0.05, "p": round(p, 5), "msg": "Нормальное" if p > 0.05 else "Не нормальное"}
    except: return {"is_normal": False, "p": 0, "msg": "Ошибка"}

def get_nullity_correlation(df):
    cols_with_missing = [c for c in df.columns if df[c].isnull().sum() > 0 and df[c].isnull().sum() < len(df)]
    if len(cols_with_missing) < 2: return pd.DataFrame()
    return df[cols_with_missing].isnull().corr()

# --- TARGET & STATS ---
def get_top_correlations(df, target_col, n=10):
    num_df = df.select_dtypes(include=['number'])
    if target_col not in num_df.columns or num_df.shape[1] < 2: 
        return pd.DataFrame(columns=['Feature', 'Correlation'])
    corr = num_df.corrwith(num_df[target_col]).abs().sort_values(ascending=False)
    corr = corr.drop(labels=[target_col], errors='ignore').head(n).reset_index()
    if corr.empty: return pd.DataFrame(columns=['Feature', 'Correlation'])
    corr.columns = ['Feature', 'Correlation']
    return corr

def calculate_stat_inference(df, x_col, y_col):
    if x_col == y_col: 
        return {"test": "Идентичность", "stat": 1.0, "p": 0.0, "msg": "Переменные совпадают", "sig": True}
    
    cols = list(set([x_col, y_col]))
    df_clean = df[cols].dropna()
    
    if len(df_clean) < 5: 
        return {"test": "N/A", "p": 1.0, "msg": "Мало данных", "sig": False}

    is_x_num = pd.api.types.is_numeric_dtype(df_clean[x_col])
    is_y_num = pd.api.types.is_numeric_dtype(df_clean[y_col])

    # 1. Число vs Число (Корреляция Пирсона)
    if is_x_num and is_y_num:
        r, p = stats.pearsonr(df_clean[x_col], df_clean[y_col])
        return {
            "test": "Pearson", 
            "stat": round(r, 3), 
            "p": round(p, 5), 
            "msg": "Линейная связь" if p < 0.05 else "Связь не значима", 
            "sig": p < 0.05
        }

    # 2. Категория vs Категория (Хи-квадрат) - ДОБАВЛЕНО ЧТОБЫ ИСПРАВИТЬ ОШИБКУ
    elif not is_x_num and not is_y_num:
        # Строим таблицу сопряженности
        contingency_table = pd.crosstab(df_clean[x_col], df_clean[y_col])
        # Если таблица слишком маленькая
        if contingency_table.size < 4:
            return {"test": "Chi2", "stat": 0, "p": 1, "msg": "Мало категорий", "sig": False}
            
        chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
        return {
            "test": "Chi-Square", 
            "stat": round(chi2, 3), 
            "p": round(p, 5), 
            "msg": "Зависимость есть" if p < 0.05 else "Независимы", 
            "sig": p < 0.05
        }

    # 3. Число vs Категория (T-test / ANOVA)
    else:
        cat, num = (x_col, y_col) if not is_x_num else (y_col, x_col)
        
        # Группируем числовые значения по категориям
        groups = [group[num].values for name, group in df_clean.groupby(cat)]
        
        # Удаляем пустые группы
        groups = [g for g in groups if len(g) > 1]
        
        if len(groups) < 2: 
            return {"test": "Error", "p": 1, "msg": "Меньше 2 групп", "sig": False}
        
        if len(groups) == 2:
            stat, p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            test_name = "T-test"
        else:
            stat, p = stats.f_oneway(*groups)
            test_name = "ANOVA"
            
        return {
            "test": test_name, 
            "stat": round(stat, 3), 
            "p": round(p, 5), 
            "msg": "Различия значимы" if p < 0.05 else "Случайны", 
            "sig": p < 0.05
        }

# --- MULTIDIMENSIONAL ---
def perform_dim_reduction(df, method='PCA', hue_col=None):
    num_df = df.select_dtypes(include=['number'])
    num_df_filled = num_df.fillna(num_df.mean())
    if num_df_filled.shape[1] < 2: return {"error": "Нужно минимум 2 числовые колонки"}, "Ошибка"

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(num_df_filled)
    
    result = {}
    indices = np.arange(len(X_scaled))
    msg = f"{method}: Все данные"

    if method == 'PCA':
        model = PCA(n_components=None)
        X_pca = model.fit_transform(X_scaled)
        explained = model.explained_variance_ratio_
        cumulative = np.cumsum(explained)
        n_95 = np.argmax(cumulative >= 0.95) + 1
        res_coords = X_pca[:, :2]
        loads = pd.DataFrame(model.components_[:2, :].T, columns=['PC1', 'PC2'], index=num_df.columns)
        loads['Imp'] = loads.abs().sum(axis=1)
        loads = loads.sort_values('Imp', ascending=False).head(10)
        result['explained_variance'] = explained
        result['n_95'] = n_95
        result['n_features'] = X_scaled.shape[1]
        result['loadings'] = loads
        msg = f"PCA: 95% инфо в {n_95} компонентах (из {X_scaled.shape[1]})"
    elif method == 't-SNE':
        limit = 1000
        if len(X_scaled) > limit:
            indices = np.random.choice(len(X_scaled), limit, replace=False)
            X_scaled = X_scaled[indices]
            msg = "t-SNE (Семпл 1000 точек)"
        model = TSNE(n_components=2, perplexity=30, random_state=42)
        res_coords = model.fit_transform(X_scaled)
    
    res_df = pd.DataFrame(res_coords[:, :2], columns=['Component 1', 'Component 2'], index=df.index[indices])
    if hue_col and hue_col in df.columns: res_df[hue_col] = df.loc[res_df.index, hue_col]
    result['df'] = res_df
    result['msg'] = msg
    return result, msg

# --- TIME SERIES (USING INTERPOLATION) ---

def scan_stationarity_batch(df, date_col, freq='ORIG'):
    ts = df.copy()
    try: 
        ts[date_col] = pd.to_datetime(ts[date_col])
        ts = ts.set_index(date_col).sort_index()
    except: 
        return pd.DataFrame([{"Колонка": "Error", "Статус": "Неверная дата"}])

    num_cols = ts.select_dtypes(include=['number']).columns
    report = []

    for col in num_cols:
        if freq == 'ORIG':
            # Для оригинала интерполяция обычно не нужна (или опасна, если индексы не регулярны)
            series = ts[col].dropna()
        else:
            # Для ресемплинга используем линейную интерполяцию вместо ffill
            series = ts[col].resample(freq).mean().interpolate(method='linear').bfill().ffill()

        if len(series) < 10 or series.nunique() <= 1:
            report.append({"Колонка": col, "Стационарен?": "❓ Мало данных", "P-value": "-", "Совет": "-"})
            continue

        try:
            res = adfuller(series)
            p_val = res[1]
            is_stat = p_val < 0.05
        except:
            p_val = 1.0
            is_stat = False
        
        report.append({
            "Колонка": col,
            "Стационарен?": "✅ Да" if is_stat else "❌ Нет",
            "P-value": round(p_val, 4) if isinstance(p_val, float) else p_val,
            "Совет": "ОК" if is_stat else "Нужен Diff=1"
        })
    
    return pd.DataFrame(report)

def analyze_time_series_deep(df, date_col, val_col, freq='D', window=7, diff_order=0):
    ts = df.copy()
    try: ts[date_col] = pd.to_datetime(ts[date_col])
    except: return {"error": "Ошибка даты"}
    ts = ts.set_index(date_col).sort_index()
    period = None

    if freq == 'ORIG':
        y = ts[val_col].groupby(level=0).mean()
        if len(y) > 2:
            diff_sec = y.index.to_series().diff().median().total_seconds()
            if 3500 <= diff_sec <= 3700: period = 24
            elif 86000 <= diff_sec <= 87000: period = 7
            elif 28*24*3600 <= diff_sec <= 32*24*3600: period = 12
            else: period = 2
        else: return {"error": "Мало данных"}
    else:
        y = ts[val_col].resample(freq).mean()
        if freq == 'D': period = 7
        elif freq == 'W': period = 52
        elif freq == 'ME' or freq == 'M': period = 12
        elif freq == 'QE' or freq == 'Q': period = 4
    
    # ИНТЕРПОЛЯЦИЯ ЗДЕСЬ
    # method='linear' - строит линии между точками
    # bfill/ffill - для крайних случаев в начале/конце ряда
    y = y.interpolate(method='linear').bfill().ffill()
    
    if diff_order > 0:
        y = y.diff(diff_order).dropna()
        
    if len(y) < window * 2: return {"error": "Мало данных (после обработки)"}
    if y.nunique() <= 1: return {"error": "Данные константны (возможно после Diff)"}

    rm = y.rolling(window=window).mean()
    try: res = seasonal_decompose(y, model='additive', period=period)
    except Exception as e: return {"error": f"Ошибка декомпозиции: {str(e)}"}
    
    resid = res.resid.dropna()
    anom = y.loc[resid[np.abs(resid) > 3 * resid.std()].index] if not resid.empty else pd.Series()
    
    try: adf = adfuller(y.dropna()); is_stat = adf[1] < 0.05
    except: adf, is_stat = [0, 1], False
    
    try: lacf = acf(y.dropna(), nlags=min(40, len(y)//2)); lpacf = pacf(y.dropna(), nlags=min(40, len(y)//2))
    except: lacf, lpacf = [], []
        
    return {"original": y, "rolling_mean": rm, "anomalies": anom, "trend": res.trend, "seasonal": res.seasonal, "resid": res.resid, "adf": {"p": round(adf[1], 4), "is_stat": is_stat}, "acf": lacf, "pacf": lpacf}


# --- НОВАЯ ФУНКЦИЯ: Анализ связи двух переменных ---
def analyze_bivariate(df, col_x, col_y):
    """Возвращает текстовый инсайт о связи двух колонок"""
    df_clean = df[[col_x, col_y]].dropna()
    
    if len(df_clean) < 10:
        return "Мало данных для анализа."
        
    # 1. Оба числовые
    if pd.api.types.is_numeric_dtype(df_clean[col_x]) and pd.api.types.is_numeric_dtype(df_clean[col_y]):
        corr, p_val = stats.pearsonr(df_clean[col_x], df_clean[col_y])
        
        strength = ""
        if abs(corr) < 0.3: strength = "слабая"
        elif abs(corr) < 0.7: strength = "средняя"
        else: strength = "сильная"
        
        direction = "положительная (чем больше X, тем больше Y)" if corr > 0 else "отрицательная (чем больше X, тем меньше Y)"
        
        significance = "статистически значима" if p_val < 0.05 else "НЕ значима (может быть случайной)"
        
        return f"**Тип:** Число vs Число.\n\n**Корреляция (Пирсон):** {corr:.2f}.\n\n**Вывод:** Обнаружена {strength} {direction} связь. Она {significance}."

    # 2. Число vs Категория
    else:
        # Определяем, кто есть кто
        num_col = col_x if pd.api.types.is_numeric_dtype(df_clean[col_x]) else col_y
        cat_col = col_y if num_col == col_x else col_x
        
        # Группировка
        groups = df_clean.groupby(cat_col)[num_col]
        means = groups.mean().sort_values(ascending=False)
        
        # ANOVA тест (есть ли разница между группами)
        # Упрощенно: берем топ-5 групп
        top_groups = [group for name, group in groups][:5] 
        if len(top_groups) > 1:
            f_stat, p_val = stats.f_oneway(*top_groups)
            sig_text = "Группы значимо различаются" if p_val < 0.05 else "Различия между группами незначительны"
        else:
            sig_text = "Мало групп для теста."

        return f"**Тип:** Число vs Категория.\n\n**Топ лидеров по среднему '{num_col}':**\n" + \
               "\n".join([f"- {k}: {v:.2f}" for k, v in means.head(3).items()]) + \
               f"\n\n**Вывод:** {sig_text}."
    

def interpret_time_series_results(res):
    if "error" in res:
        return f"Ошибка: {res['error']}"
    
    # Только проверка стационарности
    is_stat = res['adf']['is_stat']
    p_val = res['adf']['p']
    
    if is_stat:
        return f"✅ **Стационарность:** Ряд стационарен (p-value={p_val})."
    else:
        return f"⚠️ **Стационарность:** Ряд НЕ стационарен (p-value={p_val})."
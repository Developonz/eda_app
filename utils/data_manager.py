import base64
import io
import os
import pandas as pd
import uuid
import shutil

# Папка для кэширования файлов
CACHE_DIR = 'data_cache'

# Создаем папку, если её нет
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)

def parse_upload_and_save(contents, filename):
    """
    1. Декодирует загруженный файл.
    2. Читает его в Pandas DataFrame.
    3. Сохраняет в формате Parquet (быстрее и легче CSV).
    4. Возвращает путь к сохраненному файлу.
    """
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)

    try:
        if 'csv' in filename:
            # Читаем CSV
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
        elif 'xls' in filename:
            # На случай, если захотят Excel (нужен openpyxl)
            df = pd.read_excel(io.BytesIO(decoded))
        else:
            return None, "Формат файла не поддерживается."

        # Генерируем уникальное имя для сессии (чтобы файлы разных юзеров не путались)
        # В реальном проекте старые файлы нужно чистить кроном
        file_id = str(uuid.uuid4())
        save_path = os.path.join(CACHE_DIR, f"{file_id}.parquet")
        
        # Сохраняем в Parquet (сохраняет типы данных и работает быстрее с большими файлами)
        df.to_parquet(save_path)

        return save_path, None

    except Exception as e:
        print(f"Error processing file: {e}")
        return None, str(e)

def load_data(file_path):
    """
    Загружает DataFrame из Parquet файла по пути.
    """
    if file_path and os.path.exists(file_path):
        try:
            return pd.read_parquet(file_path)
        except Exception as e:
            print(f"Error loading parquet: {e}")
            return None
    return None

def save_data(df, file_path):
    """
    Перезаписывает существующий Parquet файл новыми данными.
    Используется после очистки выбросов.
    """
    try:
        if file_path and os.path.exists(file_path):
            df.to_parquet(file_path)
            return True
        return False
    except Exception as e:
        print(f"Error saving data: {e}")
        return False
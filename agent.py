
"""
Локальный ИИ-агент: анализ истории комбинаций из CSV
и выдача предсказаний по ручному запросу.

Формат CSV: две колонки с заголовками (дата, числа).
Числа в ячейке через запятую, точку с запятой или пробел.
Дата: '07.12.2026 21:01' (время сохраняется) или '2026-12-07 21:01'.

Команды:
  python agent.py load   --file draws.csv      # загрузить/дозагрузить CSV
  python agent.py train [--window 50]          # пересчитать веса чисел
  python agent.py predict [--top 5]            # выдать комбинации
  python agent.py stats [--window 50]          # частотный анализ

Диапазон чисел: 1..24, длина комбинации: 12.
"""

import argparse
import csv
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

DB_PATH = "agent.db"
TABLE = "draws"

MAX_NUM = 24        # максимум числа в диапазоне (1..MAX_NUM)
COMBO_LEN = 12      # длина генерируемой комбинации

# ---------------------------------------------------------------- база данных

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL UNIQUE,
                numbers TEXT NOT NULL
            )"""
    )
    return conn

# ------------------------------------------------------------- парсинг CSV

NUM_SPLIT = re.compile(r"[;,\s]+")

def parse_datetime(raw: str) -> str:
    """Разбирает дату '07.12.2026 21:01' (или без времени, или ISO)
    и возвращает строку 'YYYY-MM-DD HH:MM'.
    Если время не указано, подставляется 00:00."""
    raw = raw.strip()
    # ДД.ММ.ГГГГ [ЧЧ:ММ]
    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:\s+(\d{1,2}):(\d{2}))?$", raw)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) else 0
        mm = int(m.group(5)) if m.group(5) else 0
        return datetime(y, mo, d, hh, mm).strftime("%Y-%m-%d %H:%M")
    # ISO: ГГГГ-ММ-ДД [ЧЧ:ММ...]
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{2}))?.*$", raw)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) else 0
        mm = int(m.group(5)) if m.group(5) else 0
        return datetime(y, mo, d, hh, mm).strftime("%Y-%m-%d %H:%M")
    raise ValueError(f"Непонятный формат даты: {raw!r}")

def parse_numbers(raw: str, max_num: int):
    nums = [int(x) for x in NUM_SPLIT.split(raw.strip()) if x]
    if len(nums) < 2:
        raise ValueError(f"Мало чисел в строке: {raw!r}")
    if any(n < 1 or n > max_num for n in nums):
        raise ValueError(f"Число вне диапазона 1..{max_num}: {raw!r}")
    if len(set(nums)) != len(nums):
        raise ValueError(f"Повторяющиеся числа в строке: {raw!r}")
    return sorted(set(nums))

def load_csv(path: str, max_num: int) -> tuple:
    """Возвращает (добавлено, пропущено-дубликатов)."""
    conn = get_conn()
    added = skipped = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(2048)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        reader = csv.DictReader(f, dialect=dialect)
        cols = [c.strip().lower() for c in (reader.fieldnames or [])]
        if len(cols) < 2:
            sys.exit("Ошибка: в CSV должно быть минимум две колонки.")
        date_col, nums_col = cols[0], cols[1]

        for row in reader:
            raw_date = (row.get(date_col) or "").strip()
            raw_nums = (row.get(nums_col) or "").strip()
            if not raw_date or not raw_nums:
                continue
            try:
                date = parse_datetime(raw_date)
            except ValueError:
                print(f"  пропуск строки с датой {raw_date!r}")
                continue
            try:
                nums = parse_numbers(raw_nums, max_num)
            except ValueError as e:
                print(f"  пропуск строки ({e})")
                continue
            payload = ",".join(map(str, nums))
            try:
                conn.execute(
                    f"INSERT INTO {TABLE} (date, numbers) VALUES (?, ?)",
                    (date, payload),
                )
                added += 1
            except sqlite3.IntegrityError:
                skipped += 1
    conn.commit()
    conn.close()
    return added, skipped

# ------------------------------------------------------------- анализ и модель

def fetch_draws():
    conn = get_conn()
    rows = conn.execute(
        f"SELECT date, numbers FROM {TABLE} ORDER BY date"
    ).fetchall()
    conn.close()
    return rows

def compute_weights(draws, window: int, max_num: int):
    """Сглаженная частота каждого числа за последние window тиражей."""
    recent = draws[-window:] if window else draws
    counts = np.zeros(max_num, dtype=float)
    for _, payload in recent:
        for n in payload.split(","):
            counts[int(n) - 1] += 1
    weights = 1.0 + counts / max(len(recent), 1)  # сглаживание Лапласа
    return weights / weights.sum()

def train_and_store(draws, window: int, max_num: int):
    weights = compute_weights(draws, window, max_num)
    conn = get_conn()
    conn.execute("CREATE TABLE IF NOT EXISTS model (k INTEGER PRIMARY KEY, w TEXT)")
    conn.execute(
        "INSERT OR REPLACE INTO model (k, w) VALUES (?, ?)",
        (1, ",".join(f"{x:.8f}" for x in weights)),
    )
    conn.commit()
    conn.close()

# ------------------------------------------------------------- предсказание

def predict(top: int, max_num: int, k: int):
    conn = get_conn()
    row = conn.execute("SELECT w FROM model WHERE k=1").fetchone()
    conn.close()
    if not row:
        sys.exit("Модель не обучена. Сначала: python agent.py train")
    weights = np.fromstring(row[0], sep=",")
    # нормализация: округление при записи в базу могло сместить сумму с 1.0
    weights = weights / weights.sum()
    if len(weights) != max_num:
        sys.exit(
            f"Рассинхрон: модель обучена на {len(weights)} числах, "
            f"а predict запущен с --max-num {max_num}. "
            f"Запустите train и predict с одинаковым --max-num."
        )
    numbers = np.arange(1, max_num + 1)
    combos = []
    for _ in range(top):
        picks = np.sort(
            np.random.choice(numbers, size=k, replace=False, p=weights)
        )
        combos.append(picks.tolist())
    return combos

# ------------------------------------------------------------- статистика

def show_stats(max_num: int):
    draws = fetch_draws()
    if not draws:
        sys.exit("История пуста. Сначала: python agent.py load --file draws.csv")
    counts = np.zeros(max_num, dtype=int)
    for _, payload in draws:
        for n in payload.split(","):
            counts[int(n) - 1] += 1
    order = np.argsort(counts)[::-1]
    print(f"Всего тиражей: {len(draws)}")
    print("Частота чисел (по убыванию):")
    for i in order:
        print(f"  число {i + 1:2d}: {counts[i]}")

# ------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description="Локальный агент предсказаний")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("load")
    sp.add_argument("--file", required=True)
    sp.add_argument("--max-num", type=int, default=MAX_NUM,
                    help="максимальное число в диапазоне")

    sp = sub.add_parser("train")
    sp.add_argument("--window", type=int, default=0,
                    help="сколько последних тиражей учитывать (0 = все)")
    sp.add_argument("--max-num", type=int, default=MAX_NUM)

    sp = sub.add_parser("predict")
    sp.add_argument("--top", type=int, default=5)
    sp.add_argument("--max-num", type=int, default=MAX_NUM)
    sp.add_argument("--k", type=int, default=COMBO_LEN,
                    help="длина комбинации")

    sp = sub.add_parser("stats")
    sp.add_argument("--max-num", type=int, default=MAX_NUM)

    args = p.parse_args()

    if args.cmd == "load":
        added, skipped = load_csv(args.file, args.max_num)
        print(f"Добавлено тиражей: {added}, пропущено дубликатов: {skipped}")
    elif args.cmd == "train":
        draws = fetch_draws()
        if not draws:
            sys.exit("История пуста. Сначала: python agent.py load --file draws.csv")
        train_and_store(draws, args.window, args.max_num)
        print(f"Модель обучена на {len(draws)} тиражах "
              f"(окно: {args.window if args.window else 'все'}).")
    elif args.cmd == "predict":
        combos = predict(args.top, args.max_num, args.k)
        print("Предсказанные комбинации:")
        for i, c in enumerate(combos, 1):
            print(f"  {i}. {' '.join(f'{n:02d}' for n in c)}")
    elif args.cmd == "stats":
        show_stats(args.max_num)

if __name__ == "__main__":
    main()

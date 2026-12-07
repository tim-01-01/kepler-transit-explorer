import csv
from functools import lru_cache
from io import StringIO
from itertools import islice
from math import isfinite

from src.data.preprocessing import N_MEASUREMENTS
from src.train import FLUX_COLUMNS, TRAIN_PATH

EXAMPLE_ROWS = {
    "candidate": 13,
    "comparison": 37,
    "candidate-2": 0,
    "comparison-2": 826,
    "candidate-3": 24,
    "comparison-3": 190,
}


def parse_csv_curve(body):
    try:
        text = body.decode("utf-8-sig").strip()
        rows = list(csv.reader(StringIO(text, newline=""), strict=True))
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError("Не удалось прочитать CSV в кодировке UTF-8.") from error

    if rows and rows[0] in (FLUX_COLUMNS, ["LABEL", *FLUX_COLUMNS]):
        header = rows.pop(0)
        if len(rows) != 1 or len(rows[0]) != len(header):
            raise ValueError(
                "Заголовку FLUX должна соответствовать одна строка данных."
            )
        if header[0] == "LABEL":
            rows[0].pop(0)
    elif rows and len(rows[0]) == 1 and rows[0][0].strip().lower() == "flux":
        rows.pop(0)

    if len(rows) == 1:
        values = rows[0]
    elif len(rows) == N_MEASUREMENTS and all(len(row) == 1 for row in rows):
        values = [row[0] for row in rows]
    else:
        raise ValueError("CSV должен содержать одну строку или один столбец измерений.")

    if len(values) != N_MEASUREMENTS:
        raise ValueError(
            f"Нужно ровно {N_MEASUREMENTS} измерений. Получено {len(values)}."
        )

    try:
        flux = [float(value) for value in values]
    except ValueError as error:
        raise ValueError(
            "В CSV есть пустые ячейки или значения, которые не являются числами."
        ) from error
    if not all(map(isfinite, flux)):
        raise ValueError("Все измерения в CSV должны быть конечными числами.")
    return flux


@lru_cache(maxsize=len(EXAMPLE_ROWS))
def load_example(name):
    index = EXAMPLE_ROWS[name]
    with TRAIN_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["LABEL", *FLUX_COLUMNS]:
            raise ValueError("Invalid training data header.")
        row = next(islice(rows, index, None), None)
    if row is None or len(row) != N_MEASUREMENTS + 1:
        raise ValueError("Invalid training example.")
    flux = [float(value) for value in row[1:]]
    if not all(map(isfinite, flux)):
        raise ValueError("Non-finite training example.")
    return {"flux": flux, "label": int(row[0])}

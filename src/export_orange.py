"""Export the cleaned data for the Orange demo (Phase 6).

Run from the project folder:  .venv/bin/python src/export_orange.py

Writes Orange's native tab-separated format (.tab). Its 3-row header states each column's role,
so Orange can't mistake category codes such as agent "9" for numbers:
    row 1: column names
    row 2: d = discrete (categorical), c = continuous (numeric)
    row 3: class = the target, meta = carried along but ignored by learners and rankings

Columns:
    - attributes: the 25 booking-time features of the main model (prep.FEATURES)
    - class:      is_canceled (0 = kept, 1 = canceled)
    - metas:      split (train/test, the Phase 2 split), arrival_date_year (for the next-year exam),
                  and the leak columns from Experiment A (for the live leakage demo)

Files (in data/processed/orange/):
    hotel_bookings_orange.tab   all 87,223 clean bookings, one domain for every demo step
    hotel_train.tab / hotel_test.tab   the same rows split as in Phase 2 (69,778 / 17,445)
"""
import pandas as pd

import prep

OUT_DIR = prep.PROCESSED_DIR / "orange"
META_COLUMNS = ["split", "arrival_date_year", "reservation_status", "assigned_room_type", "country",
                "booking_changes", "required_car_parking_spaces"]
DISCRETE_METAS = {"split", "reservation_status", "assigned_room_type", "country"}


def orange_table(df: pd.DataFrame) -> pd.DataFrame:
    """Columns in Orange's order (attributes, class, metas) with the 3-row header on top."""
    categorical, numeric = prep.feature_types(prep.FEATURES)
    columns = prep.FEATURES + [prep.TARGET] + META_COLUMNS
    types = (["d" if c in categorical else "c" for c in prep.FEATURES] + ["d"]
             + ["d" if c in DISCRETE_METAS else "c" for c in META_COLUMNS])
    flags = [""] * len(prep.FEATURES) + ["class"] + ["meta"] * len(META_COLUMNS)
    header = pd.DataFrame([columns, types, flags], columns=columns)
    return pd.concat([header, df[columns].astype(object)], ignore_index=True)


def write_tab(df: pd.DataFrame, name: str) -> None:
    path = OUT_DIR / name
    orange_table(df).to_csv(path, sep="\t", header=False, index=False, na_rep="?")
    print(f"{path.relative_to(prep.PROJECT)}: {len(df):,} bookings, {df[prep.TARGET].mean():.1%} canceled")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test = prep.load_split()
    train, test = train.assign(split="train"), test.assign(split="test")
    for frame in (train, test):
        assert not frame[prep.FEATURES].isna().any().any(), "features must have no missing values"
        assert not frame[prep.FEATURES + META_COLUMNS].astype(str).apply(lambda s: s.str.contains("\t")).any().any()
    write_tab(pd.concat([train, test], ignore_index=True), "hotel_bookings_orange.tab")
    write_tab(train, "hotel_train.tab")
    write_tab(test, "hotel_test.tab")

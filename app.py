import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file):
    frame = pd.read_csv(file)
    if "prediction" not in frame or frame.empty:
        raise ValueError("CSV должен содержать строки и столбец prediction.")

    predictions = pd.to_numeric(frame["prediction"], errors="coerce")
    if not np.isfinite(predictions.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Столбец prediction должен содержать конечные числа.")
    return predictions


def main():
    st.title("Прогнозы цен Airbnb")
    base = st.file_uploader("Базовая выборка", type="csv")
    new = st.file_uploader("Новая выборка", type="csv")

    samples = {}
    for label, file in [("Базовая", base), ("Новая", new)]:
        if file is None:
            continue
        try:
            samples[label] = read_predictions(file)
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"{label}: {error}")

    if not samples:
        return

    summary = pd.DataFrame(samples).describe().T
    summary["count"] = summary["count"].astype(int)
    st.dataframe(summary.rename(columns={
        "count": "Объекты",
        "mean": "Среднее",
        "std": "Ст. откл.",
        "min": "Минимум",
        "50%": "Медиана",
        "max": "Максимум",
    }).round(2))

    combined = pd.concat([
        pd.DataFrame({"prediction": values, "sample": label})
        for label, values in samples.items()
    ], ignore_index=True)
    _, edges = np.histogram(combined["prediction"], bins=20)
    histogram = pd.concat([
        pd.DataFrame({
            "start": edges[:-1],
            "end": edges[1:],
            "share": np.histogram(values, bins=edges)[0] / len(values),
            "sample": label,
        })
        for label, values in samples.items()
    ], ignore_index=True)

    color = alt.Color("sample:N", title="Выборка")
    st.altair_chart(alt.Chart(histogram, title="Распределение прогнозов")
        .mark_bar(opacity=0.5)
        .encode(
            x=alt.X("start:Q", bin="binned", title="Прогноз цены"),
            x2="end:Q",
            y=alt.Y("share:Q", stack=None, title="Доля объектов", axis=alt.Axis(format="%")),
            color=color,
        ))
    st.altair_chart(alt.Chart(combined, title="Медиана, квартили и выбросы")
        .mark_boxplot()
        .encode(
            x=alt.X("prediction:Q", title="Прогноз цены"),
            y=alt.Y("sample:N", title="Выборка"),
            color=color,
        ))


if __name__ == "__main__":
    main()

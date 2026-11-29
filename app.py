import json
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
model = joblib.load(RESULTS / "intelligent_system_model.joblib")
metadata = json.loads((RESULTS / "model_metadata.json").read_text(encoding="utf-8"))
features = metadata["features"]
classes = metadata["classes"]
countries = [
    name.replace("Country_", "", 1)
    for name in features
    if name.startswith("Country_")
]


def predict(quantity, country, stock_code):
    if quantity is None:
        return "Ошибка: введи количество товара."
    try:
        quantity = float(quantity)
    except (TypeError, ValueError):
        return "Ошибка: количество должно быть числом."
    if stock_code is None or not str(stock_code).strip():
        return "Ошибка: введи код товара."
    if country not in countries:
        return "Ошибка: выбери страну из списка."

    row_data = {feature: 0.0 for feature in features}
    row_data["Quantity"] = quantity
    row_data["StockCode"] = str(stock_code).strip()
    row_data[f"Country_{country}"] = 1.0
    row = pd.DataFrame([row_data])[features]

    predicted = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    lines = [
        f"Предсказанная ценовая категория: {predicted}",
        "",
        "Что использовано для прогнозирования:",
        f"• Количество товара: {quantity:g}",
        f"• Код товара: {str(stock_code).strip()}",
        f"• Страна заказа: {country}",
        "",
        "Вероятности ценовых категорий:",
    ]
    lines.extend(
        f"• {name}: {probability:.2%}"
        for name, probability in zip(model.classes_, probabilities)
    )
    lines.extend([
        "",
        "Как читать результат:",
        "• Низкая — цена товара ближе к нижней части общего диапазона.",
        "• Средняя — цена близка к типичной средней цене.",
        "• Высокая — цена ближе к верхней части общего диапазона.",
        "",
        "Ограничение: это предварительная оценка по количеству, коду товара и стране.",
        "Вероятности показывают уверенность модели, но не точную цену.",
    ])
    return "\n".join(lines)


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Количество товара (например, 3)", value=3),
        gr.Dropdown(choices=countries, value="United Kingdom", label="Страна заказа"),
        gr.Textbox(label="Код товара", value="85123A", placeholder="Введите код, например 85123A", max_length=64),
    ],
    outputs=gr.Textbox(label="Результат предсказания", lines=9),
    title="Интеллектуальная система классификации цен",
    description=(
        "Введите количество единиц товара, выберите страну заказа и укажите код товара. "
        "Система предскажет одну из трех категорий: низкая, средняя или высокая цена. "
        "Результат дополнительно показывает вероятности каждой категории и поясняет, по каким данным выполнено прогнозирование."
    ),
)

if __name__ == "__main__":
    demo.launch()

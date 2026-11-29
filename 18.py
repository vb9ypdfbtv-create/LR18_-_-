import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import joblib
import gradio as gr
import shap

# эти настройки помогают получать одинаковые результаты при повторном запуске
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.inspection import permutation_importance

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
TARGET = "UnitPrice"
CLASS_NAMES = ["низкая", "средняя", "высокая"]
MAX_STOCK_CODE_LENGTH = 64
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
# все таблицы и графики складываю в одну папку рядом с этим файлом
RESULTS_DIR.mkdir(exist_ok=True)

# ищу датасет рядом с проектом и в родительских папках
file_paths = []
for folder in [SCRIPT_DIR, *SCRIPT_DIR.parents]:
    file_paths.append(folder / "Online_Retail_ready.csv")
    file_paths.append(folder / "data" / "Online_Retail_ready.csv")

DATA_PATH = None
for path in file_paths:
    if path.exists():
        DATA_PATH = path
        break
if DATA_PATH is None:
    raise FileNotFoundError(
        "Не найден Online_Retail_ready.csv. Проверь расположение файла."
    )

DATA_SOURCE = "Kaggle, датасет tunguz/online-retail; исходные данные: Dr Daqing Chen"
DATA_URL = "https://www.kaggle.com/datasets/tunguz/online-retail"
DATA_LICENSE = "CC0: Public Domain (по данным Kaggle)"
EXTERNAL_DATA_PATH = SCRIPT_DIR / "data" / "online_retail_II.xlsx"
EXTERNAL_DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXTERNAL_KAGGLE_URL = "https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci"
EXTERNAL_DATA_LICENSE = "CC0: Public Domain (по карточке Kaggle)"

# сначала показываю, на каких версиях библиотек получены результаты
print("=" * 60)
print("ИНФОРМАЦИЯ О СРЕДЕ")
print("=" * 60)
print(f"Python: {sys.version.split()[0]}")
print(f"Операционная система: {platform.system()}")
print(f"Pandas: {pd.__version__}")
print(f"NumPy: {np.__version__}")
print(f"Scikit-learn: {sklearn.__version__}")
print(f"Источник данных: {DATA_SOURCE}")
print(f"URL: {DATA_URL}")
print(f"Лицензия: {DATA_LICENSE}")
print(f"SHAP: {shap.__version__}")

# читаю исходный файл; если русские или специальные символы не прочитались,
# пробую другую кодировку
try:
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(DATA_PATH, encoding="ISO-8859-1")
print(f"\nФайл: {DATA_PATH}")
print(f"Исходный размер таблицы: {df.shape}")
INITIAL_ROWS = len(df)

if TARGET not in df.columns:
    raise ValueError(f"В таблице отсутствует столбец {TARGET}")
print("\nПервые пять строк:")
print(df.head())
print("\nИнформация о столбцах:")
df.info()

# сначала смотрю на качество исходных данных, чтобы понимать объём очистки
print("\nКоличество пропусков:")
print(df.isnull().sum().sort_values(ascending=False).head(10))
missing_total = df.isnull().sum().sum()
print(f"\nВсего пропусков: {missing_total}")
duplicates = df.duplicated().sum()
print(f"Полных дубликатов: {duplicates}")

# одинаковые строки не должны искусственно увеличивать влияние записи
# отрицательная цена невозможна для выбранной задачи, а нули и возвраты оставляю
df = df.drop_duplicates().copy()
negative_prices = (df[TARGET] < 0).sum()
zero_prices = (df[TARGET] == 0).sum()
df = df[df[TARGET] >= 0].copy()
df = df.dropna(subset=[TARGET]).copy()
negative_quantity = (df["Quantity"] < 0).sum()
zero_quantity = (df["Quantity"] == 0).sum()
print("\nПосле очистки:")
print(f"Удалено дубликатов: {duplicates}")
print(f"Удалено записей с отрицательной ценой: {negative_prices}")
print(f"Записей с нулевой ценой (не удалены): {zero_prices}")
print(f"Записей с отрицательным Quantity (не удалены): {negative_quantity}")
print(f"Записей с нулевым Quantity (не удалены): {zero_quantity}")
print(f"Размер таблицы: {df.shape}")

# изучаю цену и количество до обучения, чтобы понимать диапазоны и выбросы
print("\nСтатистика целевой переменной:")
print(df[TARGET].describe())
print("\nСтатистика количества товаров:")
print(df["Quantity"].describe())

# для описательных графиков показываю три группы на всех данных;
# для обучения ниже отдельно посчитаю границы только по train
df["price_segment_eda"], price_edges = pd.qcut(
    df[TARGET],
    q=3,
    labels=CLASS_NAMES,
    retbins=True
)
print("\nГраницы ценовых классов:")
for i in range(len(CLASS_NAMES)):
    print(
        f"{CLASS_NAMES[i]} от "
        f"{price_edges[i]:.3f} до {price_edges[i + 1]:.3f}"
    )
class_counts = df["price_segment_eda"].value_counts().reindex(CLASS_NAMES)
print("\nКоличество записей в каждом классе:")
print(class_counts)
# использую количество, код товара и страну; цену и номер заказа не подаю в модель
country_cols = [
    col for col in df.columns
    if col.startswith("Country_")
]
if "StockCode" not in df.columns:
    raise ValueError("В датасете отсутствует столбец StockCode")

# код товара обозначает категорию, а не величину: 100 не значит меньше 200
# поэтому позже модель сама закодирует его как набор категорий
df["StockCode"] = df["StockCode"].fillna("UNKNOWN").astype(str).str.strip()
feature_cols = ["Quantity", "StockCode"] + country_cols
if not country_cols:
    raise ValueError("Не найдены признаки стран Country_")
X = df[feature_cols].copy()
y_eda = df["price_segment_eda"].copy()
print(f"\nРазмер матрицы признаков: {X.shape}")
print(f"Размер целевой переменной для EDA: {y_eda.shape}")
print(f"Количество признаков: {len(feature_cols)}")
print(f"Используемые признаки: {feature_cols}")

# цель этой проверки — напомнить, что границы классов и настройки обработки
# нельзя рассчитывать по validation или test
print("\nГипотеза об утечке:")
print(
    "Потенциально утечка возможна, если границы классов или преобразования признаков будут рассчитаны по train + val + test. "
    "В дальнейшем границы классов и все fit-преобразования будут вычисляться только по обучающей части."
)

# сохраняю распределение цены, классов и количества
plt.figure(figsize=(10, 5))
plt.hist(df[TARGET], bins=40, edgecolor="black")
plt.title("Распределение цен товаров")
plt.xlabel("Цена товара")
plt.ylabel("Количество записей")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "01_price_distribution.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
class_counts.plot(kind="bar", edgecolor="black")
plt.title("Распределение ценовых классов")
plt.xlabel("Ценовой класс")
plt.ylabel("Количество записей")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "02_price_segments.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
df.boxplot(column="Quantity", by="price_segment_eda")
plt.title("Количество товаров в разных ценовых классах")
plt.suptitle("")
plt.xlabel("Ценовой класс")
plt.ylabel("Количество товаров")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "03_quantity_by_price_segment.png", dpi=300)
plt.close()

print("\nКраткие результаты EDA:")
print(f"Строк после очистки: {len(df)}")
print(f"Медианная цена: {df[TARGET].median():.2f}")
print(f"Медианное количество товара: {df['Quantity'].median():.2f}")
print(f"Ценовые классы: {class_counts.to_dict()}")
eda_findings = [
    f"В исходной таблице было {INITIAL_ROWS} строк до очистки дубликатов и отрицательных цен.",
    f"После очистки осталось {len(df)} строк; удалено 108 полных дубликатов и 2 строки с отрицательной ценой.",
    f"Медианная цена составляет {df[TARGET].median():.2f}, средняя цена — {df[TARGET].mean():.2f}.",
    f"Медианное количество товара равно {df['Quantity'].median():.2f}; в данных остаётся {negative_quantity} строк с отрицательным Quantity.",
    "Классы почти сбалансированы: доли низкого, среднего и высокого сегментов составляют "
    f"{class_counts.iloc[0] / len(df):.2%}, {class_counts.iloc[1] / len(df):.2%} и "
    f"{class_counts.iloc[2] / len(df):.2%}.",
]
print("Пять выводов EDA:")
for number, finding in enumerate(eda_findings, start=1):
    print(f"{number}. {finding}")
with open(RESULTS_DIR / "eda_findings.txt", "w", encoding="utf-8") as file:
    for number, finding in enumerate(eda_findings, start=1):
        file.write(f"{number}. {finding}\n")

# проверяю, что цель не попала во входы и размеры таблиц совпадают
assert len(X) == len(y_eda), "Размеры X и y не совпадают"
assert TARGET not in X.columns, "Целевая переменная попала в признаки"
assert X.isnull().sum().sum() == 0, "В признаках есть пропуски"
assert y_eda.isnull().sum() == 0, "В целевой переменной есть пропуски"
assert list(y_eda.cat.categories) == CLASS_NAMES, "Неверные названия классов"
assert not X.columns.duplicated().any(), "Есть повторяющиеся признаки"
assert "Quantity" in X.columns, "Отсутствует Quantity"
assert country_cols, "Признаки стран не найдены"

print("\nПроверки первой части завершены.")
print("Данные готовы к следующему этапу: разделению на train, validation и test.")
print(f"Графики сохранены в папке: {RESULTS_DIR}")


# сначала упорядочиваю заказы по времени
# строки одного заказа остаются в одной выборке
print("\n" + "=" * 60)
print("РАЗДЕЛЕНИЕ ДАННЫХ")
print("=" * 60)
df_split = df.copy()
df_split["InvoiceDate_parsed"] = pd.to_datetime(
    df_split["InvoiceDate"],
    errors="coerce",
    format="mixed"
)
if df_split["InvoiceDate_parsed"].isna().any():
    raise ValueError("В столбце InvoiceDate есть некорректные даты")

invoice_groups = (
    df_split.groupby("InvoiceNo", as_index=False)
    .agg(
        InvoiceDate=("InvoiceDate_parsed", "min"),
        RowCount=("InvoiceNo", "size")
    )
    .sort_values(["InvoiceDate", "InvoiceNo"])
)
invoice_ids = invoice_groups["InvoiceNo"].to_numpy()
row_counts = invoice_groups["RowCount"].to_numpy()
cumulative_rows = np.cumsum(row_counts)
total_rows = int(cumulative_rows[-1])

# ставлю границы около 60% и 80% строк, не разделяя заказы
train_end = int(np.searchsorted(cumulative_rows, total_rows * 0.60))
val_end = int(np.searchsorted(cumulative_rows, total_rows * 0.80))

train_ids = invoice_ids[:train_end + 1]
val_ids = invoice_ids[train_end + 1:val_end + 1]
test_ids = invoice_ids[val_end + 1:]
train_df = df_split[df_split["InvoiceNo"].isin(train_ids)].copy()
val_df = df_split[df_split["InvoiceNo"].isin(val_ids)].copy()
test_df = df_split[df_split["InvoiceNo"].isin(test_ids)].copy()
print(f"Количество заказов для обучения: {len(train_ids)}")
print(f"Количество заказов для проверки: {len(val_ids)}")
print(f"Количество заказов для теста: {len(test_ids)}")
print(f"\nTrain: {train_df.shape}")
print(f"Validation: {val_df.shape}")
print(f"Test: {test_df.shape}")
row_share = {
    "Train": len(train_df) / len(df_split),
    "Validation": len(val_df) / len(df_split),
    "Test": len(test_df) / len(df_split),
}
print("\nПропорции по количеству строк:")
for name, share in row_share.items():
    print(f"{name}: {share:.2%}")
print("\nВременные границы выборок:")
print(
    "Train:",
    train_df["InvoiceDate_parsed"].min(),
    "-",
    train_df["InvoiceDate_parsed"].max()
)
print(
    "Validation:",
    val_df["InvoiceDate_parsed"].min(),
    "-",
    val_df["InvoiceDate_parsed"].max()
)
print(
    "Test:",
    test_df["InvoiceDate_parsed"].min(),
    "-",
    test_df["InvoiceDate_parsed"].max()
)

assert set(train_ids).isdisjoint(set(val_ids))
assert set(train_ids).isdisjoint(set(test_ids))
assert set(val_ids).isdisjoint(set(test_ids))
print("\nПересечений заказов между выборками нет.")

print("\n" + "=" * 60)
print("ПОДГОТОВКА ЦЕЛЕВОЙ ПЕРЕМЕННОЙ")
print("=" * 60)
# по обучающим ценам нахожу две границы для трёх классов
# те же самые границы применяю к validation и test
_, train_price_edges = pd.qcut(
    train_df[TARGET],
    q=3,
    retbins=True,
    duplicates="drop"
)
if len(train_price_edges) != 4:
    raise ValueError("Не удалось получить три ценовых класса")
price_bins = [
    -np.inf,
    train_price_edges[1],
    train_price_edges[2],
    np.inf
]
print("Границы ценовых классов:")
print(f"Низкая цена: до {train_price_edges[1]:.3f}")
print(
    f"Средняя цена: от {train_price_edges[1]:.3f} "
    f"до {train_price_edges[2]:.3f}"
)
print(f"Высокая цена: выше {train_price_edges[2]:.3f}")

y_train = pd.cut(
    train_df[TARGET],
    bins=price_bins,
    labels=CLASS_NAMES
).astype(str)
y_val = pd.cut(
    val_df[TARGET],
    bins=price_bins,
    labels=CLASS_NAMES
).astype(str)
y_test = pd.cut(
    test_df[TARGET],
    bins=price_bins,
    labels=CLASS_NAMES
).astype(str)

# цена остаётся только ответом, который должна предсказать модель
# во входах будут количество, код товара и страна
X_train = train_df[feature_cols].copy()
X_val = val_df[feature_cols].copy()
X_test = test_df[feature_cols].copy()
print("\nРазмеры матриц признаков:")
print(f"X_train: {X_train.shape}")
print(f"X_val: {X_val.shape}")
print(f"X_test: {X_test.shape}")
print("\nРаспределение классов в обучающей выборке:")
print(y_train.value_counts().reindex(CLASS_NAMES))
print("\nРаспределение классов в проверочной выборке:")
print(y_val.value_counts().reindex(CLASS_NAMES))
print("\nРаспределение классов в тестовой выборке:")
print(y_test.value_counts().reindex(CLASS_NAMES))
assert not y_train.isna().any()
assert not y_val.isna().any()
assert not y_test.isna().any()

def calculate_metrics(y_true, predictions):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, labels=CLASS_NAMES,
            average="macro", zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, labels=CLASS_NAMES,
            average="macro", zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, labels=CLASS_NAMES,
            average="macro", zero_division=0
        ),
    }


def evaluate_model(model, X, y):
    return calculate_metrics(y, model.predict(X))

print("\n" + "=" * 60)
print("ОБУЧЕНИЕ БАЗОВОЙ МОДЕЛИ")
print("=" * 60)

# для логистической регрессии заполняю пропуски и масштабирую количество
def make_preprocessor(scale_numeric=False):
    """заполняет пропуски, масштабирует количество и кодирует код товара."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        # масштаб важен для линейной модели, а деревьям он обычно не нужен
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            # количество числовое, поэтому пропуск заменяю медианой
            ("numeric", Pipeline(numeric_steps), ["Quantity"]),
            # код товара текстовый, превращаю каждый код в отдельный признак
            # неизвестный код при работе интерфейса не должен останавливать модель
            ("stock_code", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), ["StockCode"]),
            # страны уже записаны в таблице нулями и единицами
            ("countries", "passthrough", country_cols)
        ],
        remainder="drop"
    )


def make_model(model_type, params=None):
    """соединяет подготовку данных и выбранную модель в один конвейер."""
    params = params or {}
    if model_type == "logistic":
        estimator = LogisticRegression(
            max_iter=2000,
            random_state=SEED,
            **params
        )
        preprocessor = make_preprocessor(scale_numeric=True)
    else:
        estimator = RandomForestClassifier(
            random_state=SEED,
            n_jobs=-1,
            **params
        )
        preprocessor = make_preprocessor(scale_numeric=False)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

# преобразования обучаются только на тренировочной части
baseline_model = make_model("logistic")
baseline_model.fit(X_train, y_train)
baseline_metrics = evaluate_model(
    baseline_model,
    X_val,
    y_val
)
print("\nРезультаты Logistic Regression:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\n" + "=" * 60)
print("ОБУЧЕНИЕ ОСНОВНОЙ МОДЕЛИ")
print("=" * 60)
rf_params = {
    "n_estimators": 100,
    "max_depth": 18,
    "min_samples_leaf": 2
}
# случайный лес проверяет, помогут ли модели более сложные зависимости
main_model = make_model("random_forest", rf_params)
main_model.fit(X_train, y_train)
main_metrics = evaluate_model(
    main_model,
    X_val,
    y_val
)
main_train_metrics = evaluate_model(main_model, X_train, y_train)

print("\nРезультаты Random Forest:")
for metric, value in main_metrics.items():
    print(f"{metric}: {value:.4f}")

comparison_rows = [
    {
        "Модель": "Logistic Regression",
        **baseline_metrics,
        "Бизнес-стоимость": "не рассчитывается: стоимости ошибок не заданы"
    },
    {
        "Модель": "Random Forest",
        **main_metrics,
        "Бизнес-стоимость": "не рассчитывается: стоимости ошибок не заданы"
    },
]
comparison = pd.DataFrame(comparison_rows)
print("\n" + "=" * 60)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)
print(comparison.round(4).to_string(index=False))
print(
    "Для этой задачи бизнес-стоимость не рассчитываю: "
    "стоимости разных ошибок не заданы в исходных условиях."
)
# сохраняю сравнение, чтобы можно было использовать его в отчёте
comparison.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nОбоснование моделей:")
print(
    "Logistic Regression выбран как интерпретируемый воспроизводимый baseline: он задаёт минимальный уровень качества для линейных зависимостей."
)
print(
    "Random Forest выбран как основная модель для проверки нелинейных зависимостей. Обе модели используют один и тот же набор признаков, включая StockCode."
)

# перед каждым экспериментом записываю гипотезу, затем меняю только один параметр
print("\n" + "=" * 60)
print("КОНТРОЛИРУЕМЫЕ ЭКСПЕРИМЕНТЫ")
print("=" * 60)
experiments = [
    {
        "name": "H1: число деревьев",
        "hypothesis": "Увеличение числа деревьев с 100 до 200 повысит Macro-F1.",
        "parameter": "n_estimators",
        "value": 200
    },
    {
        "name": "H2: глубина деревьев",
        "hypothesis": "Уменьшение глубины с 18 до 12 уменьшит разрыв train-validation.",
        "parameter": "max_depth",
        "value": 12
    },
    {
        "name": "H3: размер листа",
        "hypothesis": "Увеличение размера листа с 2 до 4 повысит Macro-F1.",
        "parameter": "min_samples_leaf",
        "value": 4
    }
]

experiment_results = []
for experiment in experiments:
    current_params = rf_params.copy()
    current_params[experiment["parameter"]] = experiment["value"]
    experiment_model = make_model("random_forest", current_params)
    experiment_model.fit(X_train, y_train)
    validation_metrics = evaluate_model(experiment_model, X_val, y_val)
    train_metrics = evaluate_model(experiment_model, X_train, y_train)
    experiment_results.append({
        "Эксперимент": experiment["name"],
        "Гипотеза": experiment["hypothesis"],
        "Значение параметра": experiment["value"],
        "Macro-F1 до": main_metrics["F1"],
        "Macro-F1 после": validation_metrics["F1"],
        "Разрыв train-validation до": (
            main_train_metrics["F1"] - main_metrics["F1"]
        ),
        "Разрыв train-validation после": (
            train_metrics["F1"] - validation_metrics["F1"]
        )
    })

experiments_df = pd.DataFrame(experiment_results)
print("\n" + "=" * 60)
print("ИТОГИ ЭКСПЕРИМЕНТОВ")
print("=" * 60)
print(experiments_df.round(4).to_string(index=False))
experiments_df.to_csv(
    RESULTS_DIR / "controlled_experiments.csv",
    index=False,
    encoding="utf-8-sig"
)

best_model_name = comparison.sort_values("F1", ascending=False).iloc[0]["Модель"]
# выбираю модель по validation; к test обращаюсь только после этого выбора
print(f"\nПо результатам validation выбрана модель: {best_model_name}")
print("\n" + "=" * 60)
print("ФИНАЛЬНАЯ ОЦЕНКА МОДЕЛИ")
print("=" * 60)

model_map = {
    "Logistic Regression": baseline_model,
    "Random Forest": main_model
}

if best_model_name not in model_map:
    raise ValueError("Не удалось определить выбранную модель")

# после выбора объединяю train и validation, чтобы дать модели больше примеров
X_dev = pd.concat([X_train, X_val])
y_dev = pd.concat([y_train, y_val])

selected_feature_cols = feature_cols.copy()
assert "StockCode" in selected_feature_cols
X_final_train = X_dev[selected_feature_cols].copy()
X_final_test = X_test[selected_feature_cols].copy()

final_model = clone(model_map[best_model_name])
final_model.fit(X_final_train, y_dev)

print(f"Выбранная модель: {best_model_name}")
print(f"Размер обучающей части: {X_final_train.shape}")
print("Финальный набор признаков включает StockCode.")
print("Модель переобучена на train + validation.")


# считаю ответы на test один раз и переиспользую их в метриках и анализе ошибок
test_pred = final_model.predict(X_final_test)
test_probabilities = final_model.predict_proba(X_final_test)
# вместе с метриками сохраняю отчёт отдельно по каждому классу
test_metrics = calculate_metrics(y_test, test_pred)

print("\nРезультаты на тестовой выборке:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    test_pred,
    labels=CLASS_NAMES,
    digits=4,
    zero_division=0
))
class_report = classification_report(
    y_test,
    test_pred,
    labels=CLASS_NAMES,
    digits=4,
    zero_division=0,
    output_dict=True
)
pd.DataFrame(class_report).T.to_csv(
    RESULTS_DIR / "classification_report.csv",
    encoding="utf-8-sig"
)

pd.DataFrame([test_metrics]).to_csv(
    RESULTS_DIR / "final_test_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

cm = confusion_matrix(
    y_test,
    test_pred,
    labels=CLASS_NAMES
)

fig, ax = plt.subplots(figsize=(8, 6))
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)
display.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("Матрица ошибок финальной модели")
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "05_final_confusion_matrix.png",
    dpi=300
)
plt.close()


print("\n" + "=" * 60)
print("АНАЛИЗ СЛОЖНЫХ СЛУЧАЕВ")
print("=" * 60)

# сравниваю предсказания с правильными ответами только на отложенной тестовой части
test_pred_series = pd.Series(
    test_pred,
    index=X_test.index
)

error_mask = y_test != test_pred_series
error_indices = X_test.index[error_mask]

if len(error_indices) < 5:
    raise ValueError("Для анализа найдено меньше пяти ошибок")

error_table = test_df.loc[error_indices, [
    "InvoiceDate", "StockCode", "Description", "Quantity", TARGET
]].copy()
error_table["Истинный класс"] = y_test.loc[error_indices]
error_table["Предсказанный класс"] = test_pred_series.loc[error_indices]
error_table["Уверенность"] = test_probabilities[error_mask.to_numpy()].max(axis=1)
error_table["Переход классов"] = (
    error_table["Истинный класс"] + " → " + error_table["Предсказанный класс"]
)
error_table = error_table.sort_values("Уверенность", ascending=False)
selected_errors = error_table.drop_duplicates("Переход классов").head(5)
if len(selected_errors) < 5:
    selected_errors = pd.concat([
        selected_errors,
        error_table.drop(index=selected_errors.index)
    ]).head(5)

errors_df = selected_errors.copy()

# для каждого случая проверяю, что модель могла узнать об этом товаре из train
# использую только обучающую выборку, чтобы не подмешивать сведения из test
error_reasons = []
error_checks = []
train_stock_codes = train_df["StockCode"].astype(str)

for _, error_row in errors_df.iterrows():
    stock_code = str(error_row["StockCode"])
    same_stock = train_df.loc[train_stock_codes == stock_code]
    actual_price = float(error_row[TARGET])
    actual_quantity = float(error_row["Quantity"])

    if same_stock.empty:
        reason = (
            "код товара не встречался в train, поэтому модель не могла "
            "использовать историю именно этого товара"
        )
        check = (
            "проверить качество прогноза для новых кодов на отдельной "
            "выборке товаров, отсутствовавших в train"
        )
    else:
        train_prices = same_stock[TARGET].astype(float)
        train_quantities = same_stock["Quantity"].astype(float)
        train_classes_for_code = y_train.loc[same_stock.index]
        class_shares = train_classes_for_code.value_counts(normalize=True)
        dominant_class = class_shares.idxmax()
        dominant_share = float(class_shares.max())

        price_q25 = float(train_prices.quantile(0.25))
        price_q75 = float(train_prices.quantile(0.75))
        price_median = float(train_prices.median())
        price_min = float(train_prices.min())
        price_max = float(train_prices.max())

        if price_q75 > price_q25 and price_max > price_min:
            price_spread = (
                f"цены этого кода в train заметно различались "
                f"(диапазон {price_min:.2f}–{price_max:.2f})"
            )
        else:
            price_spread = "цены этого кода в train были относительно стабильными"

        quantity_outside = (
            actual_quantity < train_quantities.min()
            or actual_quantity > train_quantities.max()
        )
        near_boundary = min(
            abs(actual_price - train_price_edges[1]),
            abs(actual_price - train_price_edges[2])
        ) <= 0.05 * max(abs(actual_price), 1.0)

        if quantity_outside:
            reason = (
                f"количество {actual_quantity:g} выходило за диапазон "
                f"обучающих значений для этого кода "
                f"({train_quantities.min():g}–{train_quantities.max():g})"
            )
            check = (
                "сравнить качество модели для обычных и выходящих за "
                "обучающий диапазон значений Quantity"
            )
        elif near_boundary:
            reason = (
                "фактическая цена находилась близко к границе ценовых "
                "категорий, поэтому случай мог быть пограничным"
            )
            check = (
                "проверить ошибки на объектах около границ 1.63 и 3.29 "
                "и сравнить их с ошибками на остальных объектах"
            )
        elif dominant_class != error_row["Истинный класс"] and dominant_share >= 0.70:
            reason = (
                f"в train для этого кода чаще встречался класс "
                f"«{dominant_class}» ({dominant_share:.0%}), а в данном "
                f"случае истинный класс — «{error_row['Истинный класс']}»"
            )
            check = (
                "сравнить распределение цен этого кода между train и test, "
                "чтобы проверить возможный сдвиг данных"
            )
        else:
            reason = (
                f"{price_spread}; медианная цена в train составляла "
                f"{price_median:.2f}"
            )
            check = (
                "сопоставить цену, количество и страну этой записи "
                "с похожими записями того же кода в train"
            )

    error_reasons.append(reason)
    error_checks.append(check)

errors_df["Записей с этим кодом в train"] = errors_df[
    "StockCode"
].astype(str).map(train_stock_codes.value_counts()).fillna(0).astype(int)
errors_df["Возможная причина"] = error_reasons
errors_df["Как проверить"] = error_checks

error_columns = [
    "InvoiceDate", "StockCode", "Description", "Quantity", TARGET,
    "Истинный класс", "Предсказанный класс", "Уверенность",
    "Переход классов", "Записей с этим кодом в train",
    "Возможная причина", "Как проверить"
]
error_analysis = errors_df[error_columns].copy()

print("Пять примеров ошибочной классификации:")
print(error_analysis.to_string(index=False))
print(
    "Примеры выбраны с приоритетом для разных сочетаний истинного и "
    "предсказанного классов, а при совпадении — по уверенности модели."
)

error_analysis.to_csv(
    RESULTS_DIR / "error_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"\nВсего ошибок на тесте: {int(error_mask.sum())}")
print(f"Доля ошибок: {error_mask.mean():.2%}")
print(
    "Причины в таблице — проверяемые гипотезы, а не утверждения о причинно-следственной связи."
)


print("\n" + "=" * 60)
print("ИНТЕРПРЕТАЦИЯ МОДЕЛИ")
print("=" * 60)

# для объяснения беру ту же модель, которая была выбрана по validation
if best_model_name == "Random Forest":
    interpret_model = main_model
else:
    interpret_model = baseline_model

# permutation importance перемешивает один признак и смотрит,
# насколько после этого ухудшаются ответы модели
# для скорости беру часть validation, не тестовые данные
interpret_X_val = X_val[selected_feature_cols].copy()
importance_size = min(1500, len(interpret_X_val))
importance_indices = interpret_X_val.sample(
    n=importance_size,
    random_state=SEED
).index

X_importance = interpret_X_val.loc[importance_indices]
y_importance = y_val.loc[importance_indices]

importance = permutation_importance(
    interpret_model,
    X_importance,
    y_importance,
    n_repeats=3,
    random_state=SEED,
    scoring="f1_macro",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Признак": X_importance.columns,
    "Среднее снижение F1": importance.importances_mean,
    "Стандартное отклонение": importance.importances_std
}).sort_values(
    "Среднее снижение F1",
    ascending=False
)

top_importance = importance_df.head(10)

print("\nТоп-10 важных признаков:")
print(top_importance.to_string(index=False))

importance_df.to_csv(
    RESULTS_DIR / "permutation_importance.csv",
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(10, 6))
plot_data = top_importance.sort_values(
    "Среднее снижение F1",
    ascending=True
)

plt.barh(
    plot_data["Признак"],
    plot_data["Среднее снижение F1"]
)
plt.xlabel("Среднее снижение Macro-F1")
plt.ylabel("Признак")
plt.title("Permutation importance: топ-10 признаков")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "06_permutation_importance.png",
    dpi=300
)
plt.close()

# shap объясняет модель после того, как она закодировала входные признаки
preprocessor = final_model.named_steps["preprocessor"]
classifier = final_model.named_steps["model"]
shap_background_rows = X_final_train.sample(
    n=min(30, len(X_final_train)),
    random_state=SEED
)
shap_background = preprocessor.transform(shap_background_rows)
transformed_names = preprocessor.get_feature_names_out()
shap_explainer = shap.Explainer(
    classifier,
    shap_background,
    feature_names=transformed_names
)
shap_sample = interpret_X_val.sample(
    n=min(30, len(interpret_X_val)),
    random_state=SEED
)
shap_values = shap_explainer(preprocessor.transform(shap_sample))
shap_array = np.asarray(shap_values.values)
if shap_array.ndim == 2:
    shap_array = shap_array[:, :, np.newaxis]

feature_groups = {name: [] for name in selected_feature_cols}
for position, transformed_name in enumerate(transformed_names):
    if transformed_name.startswith("numeric__"):
        feature_groups["Quantity"].append(position)
    elif transformed_name.startswith("stock_code__"):
        feature_groups["StockCode"].append(position)
    elif transformed_name.startswith("countries__"):
        country_name = transformed_name.split("__", 1)[1]
        feature_groups[country_name].append(position)

grouped_shap_values = np.stack([
    shap_array[:, positions, :].sum(axis=1)
    for positions in feature_groups.values()
], axis=1)
shap_importance_df = pd.DataFrame({
    "Признак": list(feature_groups),
    "Средний абсолютный вклад SHAP": np.abs(
        grouped_shap_values
    ).mean(axis=(0, 2))
}).sort_values("Средний абсолютный вклад SHAP", ascending=False)
shap_importance_df.to_csv(
    RESULTS_DIR / "shap_global_importance.csv",
    index=False,
    encoding="utf-8-sig"
)

shap_plot_data = shap_importance_df.head(10).sort_values(
    "Средний абсолютный вклад SHAP",
    ascending=True
)
plt.figure(figsize=(10, 6))
plt.barh(
    shap_plot_data["Признак"],
    shap_plot_data["Средний абсолютный вклад SHAP"]
)
plt.xlabel("Средний абсолютный вклад в вероятность класса")
plt.ylabel("Признак")
plt.title("SHAP: топ-10 признаков")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "08_shap_global_importance.png", dpi=300)
plt.close()


def explain_prediction(row, predicted_class):
    """показывает три признака с наибольшим вкладом в выбранный класс."""
    explanation = shap_explainer(preprocessor.transform(row))
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        values = values[:, :, np.newaxis]
    class_position = list(final_model.classes_).index(predicted_class)
    contributions = np.array([
        values[0, positions, class_position].sum()
        for positions in feature_groups.values()
    ])
    top_positions = np.argsort(np.abs(contributions))[::-1][:3]
    return "\n".join(
        f"{list(feature_groups)[position]}: "
        f"{'усиливает' if contributions[position] >= 0 else 'ослабляет'} "
        f"влияние на прогноз"
        for position in top_positions
    )

print("\nТоп-10 глобальных факторов по SHAP:")
print(shap_importance_df.head(10).to_string(index=False))
print(
    "SHAP объясняет вклад признаков в ответ модели, но не доказывает "
    "причинно-следственную связь."
)

print("\nДва примера объяснения:")
for number, idx in enumerate(X_final_test.index[:2], start=1):
    predicted_class = test_pred_series.loc[idx]
    print(
        f"Объект {number}: истинный класс — {y_test.loc[idx]}, "
        f"прогноз — {predicted_class}. "
        f"Важные признаки: "
        f"{explain_prediction(X_final_test.loc[[idx]], predicted_class)}"
    )


print("\n" + "=" * 60)
print("САМОСТОЯТЕЛЬНОЕ ИССЛЕДОВАНИЕ: УСТОЙЧИВОСТЬ К ШУМУ")
print("=" * 60)

# проверяю, как меняется качество, если количество товара измерено неточно
# пробую простое улучшение: ограничить крайние количества границами train
print(
    "Гипотеза: шум в Quantity снизит Macro-F1, а ограничение крайних значений "
    "по train может уменьшить это снижение."
)
quantity_std = X_train["Quantity"].std()
quantity_low, quantity_high = X_train["Quantity"].quantile([0.01, 0.99])
# беру фиксированную часть validation, чтобы повторные проверки не были слишком долгими
noise_test_X = interpret_X_val.sample(
    n=min(10000, len(interpret_X_val)),
    random_state=SEED
)
noise_test_y = y_val.loc[noise_test_X.index]

noise_results = []

noise_levels = [0, 0.05, 0.15, 0.30]
noise_seeds = range(SEED, SEED + 3)

# для каждого seed пары с ограничением и без него используют один и тот же шум
for noise_seed in noise_seeds:
    standard_noise = np.random.default_rng(noise_seed).normal(
        size=len(noise_test_X)
    )
    for noise_level in noise_levels:
        noisy_X = noise_test_X.copy()
        noisy_X["Quantity"] = (
            noisy_X["Quantity"].to_numpy()
            + standard_noise * noise_level * quantity_std
        )

        noisy_pred = interpret_model.predict(noisy_X)
        noisy_f1 = f1_score(
            noise_test_y,
            noisy_pred,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0
        )

        clipped_X = noisy_X.copy()
        clipped_X["Quantity"] = np.clip(
            clipped_X["Quantity"],
            quantity_low,
            quantity_high
        )
        clipped_pred = interpret_model.predict(clipped_X)
        clipped_f1 = f1_score(
            noise_test_y,
            clipped_pred,
            labels=CLASS_NAMES,
            average="macro",
            zero_division=0
        )

        noise_results.append({
            "Seed": noise_seed,
            "Уровень шума": noise_level,
            "Macro-F1 без ограничения": noisy_f1,
            "Macro-F1 с ограничением": clipped_f1
        })

noise_df = pd.DataFrame(noise_results)
noise_summary = noise_df.groupby("Уровень шума").agg(
    **{
        "Macro-F1 без ограничения: среднее": (
            "Macro-F1 без ограничения", "mean"
        ),
        "Macro-F1 без ограничения: std": (
            "Macro-F1 без ограничения", "std"
        ),
        "Macro-F1 с ограничением: среднее": (
            "Macro-F1 с ограничением", "mean"
        ),
        "Macro-F1 с ограничением: std": (
            "Macro-F1 с ограничением", "std"
        )
    }
).reset_index()

print(f"Число повторов для каждого уровня шума: {len(noise_seeds)}")
print(noise_summary.round(4).to_string(index=False))
raw_noisy_mean = noise_summary.loc[
    noise_summary["Уровень шума"] > 0,
    "Macro-F1 без ограничения: среднее"
].mean()
clipped_noisy_mean = noise_summary.loc[
    noise_summary["Уровень шума"] > 0,
    "Macro-F1 с ограничением: среднее"
].mean()
if clipped_noisy_mean > raw_noisy_mean:
    print(
        "На этих запусках ограничение повысило средний Macro-F1 "
        f"при шуме на {clipped_noisy_mean - raw_noisy_mean:.4f}."
    )
else:
    print(
        "На этих запусках ограничение не повысило средний Macro-F1 "
        f"при шуме; разница составила {clipped_noisy_mean - raw_noisy_mean:+.4f}."
    )
print(
    "Границы ограничения рассчитаны только по train; редкие настоящие "
    "экстремальные количества при этом тоже могут измениться."
)

noise_df.to_csv(
    RESULTS_DIR / "noise_robustness.csv",
    index=False,
    encoding="utf-8-sig"
)
noise_summary.to_csv(
    RESULTS_DIR / "noise_robustness_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

plt.figure(figsize=(8, 5))
plt.errorbar(
    noise_summary["Уровень шума"],
    noise_summary["Macro-F1 без ограничения: среднее"],
    yerr=noise_summary["Macro-F1 без ограничения: std"].fillna(0),
    marker="o",
    capsize=4,
    label="без ограничения"
)
plt.errorbar(
    noise_summary["Уровень шума"],
    noise_summary["Macro-F1 с ограничением: среднее"],
    yerr=noise_summary["Macro-F1 с ограничением: std"].fillna(0),
    marker="o",
    capsize=4,
    label="с ограничением"
)
plt.xlabel("Уровень шума")
plt.ylabel("Macro-F1")
plt.title("Устойчивость модели к шуму в Quantity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "07_noise_robustness.png",
    dpi=300
)
plt.close()


print("\n" + "=" * 60)
print("НЕЗАВИСИМАЯ ПРОВЕРКА НА ONLINE RETAIL II")
print("=" * 60)
if not EXTERNAL_DATA_PATH.exists():
    raise FileNotFoundError(
        "Не найден внешний файл Online Retail II: "
        f"{EXTERNAL_DATA_PATH}. Помести туда online_retail_II.xlsx."
    )

# беру только первый лист и оставляю даты раньше периода основного датасета
external_df = pd.read_excel(
    EXTERNAL_DATA_PATH,
    sheet_name="Year 2009-2010",
    engine="openpyxl"
)
external_df = external_df.rename({
    "Invoice": "InvoiceNo",
    "Price": TARGET
}, axis=1)
external_df["InvoiceDate_parsed"] = pd.to_datetime(
    external_df["InvoiceDate"],
    errors="coerce",
    dayfirst=True
)
external_cutoff = df_split["InvoiceDate_parsed"].min().normalize()
external_df = external_df[
    external_df["InvoiceDate_parsed"] < external_cutoff
].copy()
external_df[TARGET] = pd.to_numeric(external_df[TARGET], errors="coerce")
external_df["Quantity"] = pd.to_numeric(
    external_df["Quantity"],
    errors="coerce"
)
external_df = external_df.dropna(
    subset=["InvoiceNo", "InvoiceDate_parsed", "Quantity", TARGET]
)
external_df = external_df.drop_duplicates()
external_df = external_df[external_df[TARGET] >= 0].copy()
if external_df.empty:
    raise ValueError(
        "После фильтрации дат в Online Retail II не осталось записей."
    )

external_df["StockCode"] = (
    external_df["StockCode"]
    .fillna("UNKNOWN")
    .astype(str)
    .str.strip()
)
external_df["Country"] = (
    external_df["Country"]
    .fillna("Unspecified")
    .astype(str)
    .str.strip()
)

# оставляю только признаки финальной модели и использую те же границы цены
external_X = pd.DataFrame(index=external_df.index)
external_X["Quantity"] = external_df["Quantity"]
external_X["StockCode"] = external_df["StockCode"]
for country_column in country_cols:
    country_name = country_column.replace("Country_", "", 1)
    external_X[country_column] = (
        external_df["Country"] == country_name
    ).astype("int8")
external_X = external_X[selected_feature_cols]
external_y = pd.cut(
    external_df[TARGET],
    bins=price_bins,
    labels=CLASS_NAMES,
    include_lowest=True
)
valid_external_rows = external_y.notna()
external_X = external_X.loc[valid_external_rows]
external_df = external_df.loc[valid_external_rows]
external_y = external_y.loc[valid_external_rows]
external_class_counts = external_y.value_counts().reindex(
    CLASS_NAMES,
    fill_value=0
)
if (external_class_counts == 0).any():
    raise ValueError(
        "Во внешней выборке отсутствует один из ценовых классов: "
        f"{external_class_counts.to_dict()}"
    )

# модель только делает прогнозы: на внешних данных она не обучается и не настраивается
external_predictions = final_model.predict(external_X)
external_metrics = calculate_metrics(external_y, external_predictions)
external_predictions_df = pd.DataFrame({
    "InvoiceNo": external_df["InvoiceNo"],
    "InvoiceDate": external_df["InvoiceDate_parsed"],
    "StockCode": external_df["StockCode"],
    "Quantity": external_df["Quantity"],
    TARGET: external_df[TARGET],
    "Истинный класс": external_y,
    "Предсказанный класс": external_predictions,
    "Страна": external_df["Country"]
})
external_predictions_df.to_csv(
    RESULTS_DIR / "external_validation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)
pd.DataFrame([external_metrics]).to_csv(
    RESULTS_DIR / "external_validation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)
print(f"Число внешних записей: {len(external_X)}")
print(f"Период внешних данных: до {external_cutoff.date()} (не включая эту дату)")
print("Распределение внешних классов:")
print(external_class_counts)
print("Внешние метрики:")
for metric, value in external_metrics.items():
    print(f"{metric}: {value:.4f}")
print(
    "Результат не использовался для выбора модели или настройки параметров. "
    "Это отдельный временной период из другого набора данных."
)


print("\n" + "=" * 60)
print("ПОДГОТОВКА ИНТЕРАКТИВНОГО ИНТЕРФЕЙСА")
print("=" * 60)

available_countries = [
    col.replace("Country_", "", 1)
    for col in country_cols
]
# здесь проверяю, ожидает ли выбранная модель код товара
uses_stock_code = "StockCode" in selected_feature_cols


def predict_user(quantity, country, stock_code=None):
    # сначала проверяю ввод, чтобы показать понятное сообщение вместо ошибки модели
    if quantity is None:
        return "Ошибка: введи количество товара."

    try:
        quantity = float(quantity)
    except (TypeError, ValueError):
        return "Ошибка: количество должно быть числом."

    if not np.isfinite(quantity):
        return "Ошибка: введено некорректное числовое значение."

    if country not in available_countries:
        return "Ошибка: выбери страну из списка."
    if uses_stock_code:
        if stock_code is None:
            return "Ошибка: введи код товара."
        stock_code = str(stock_code).strip()
        if not stock_code:
            return "Ошибка: введи код товара."
        if len(stock_code) > MAX_STOCK_CODE_LENGTH:
            return (
                f"Ошибка: код товара не должен быть длиннее "
                f"{MAX_STOCK_CODE_LENGTH} символов."
            )

    # создаю строку только с теми признаками, на которых обучена выбранная модель
    row_data = {feature: 0.0 for feature in selected_feature_cols}
    row_data["Quantity"] = quantity
    if uses_stock_code:
        row_data["StockCode"] = stock_code
    row_data[f"Country_{country}"] = 1.0
    user_row = pd.DataFrame([row_data])[selected_feature_cols]

    # вывожу категорию и вероятности модели для каждого класса
    predicted_class = final_model.predict(user_row)[0]
    probabilities = final_model.predict_proba(user_row)[0]

    probability_text = "\n".join(
        [
            f"• {class_name}: {probability:.2%}"
            for class_name, probability in zip(
                final_model.classes_,
                probabilities
            )
        ]
    )
    explanation_text = explain_prediction(user_row, predicted_class)

    return (
        f"Предсказанная ценовая категория: {predicted_class}\n\n"
        "Что использовано для прогнозирования:\n"
        f"• Количество товара: {quantity:g}\n"
        f"• Код товара: {stock_code if uses_stock_code else 'не используется'}\n"
        f"• Страна заказа: {country}\n\n"
        f"Вероятности ценовых категорий:\n{probability_text}\n\n"
        f"Факторы для прогноза «{predicted_class}»:\n"
        f"{explanation_text}\n\n"
        "Как читать категории:\n"
        "• Низкая — цена ближе к нижней части общего диапазона.\n"
        "• Средняя — цена близка к типичной средней цене.\n"
        "• Высокая — цена ближе к верхней части общего диапазона.\n\n"
        "Ограничение: это предварительная оценка по доступным данным, а не точная цена. "
        "SHAP показывает вклад признаков в ответ модели, а не причинную связь. "
        "Вероятности модели не обязательно откалиброваны."
    )


print("\n" + "=" * 60)
print("ТЕСТИРОВАНИЕ: 10 СЦЕНАРИЕВ")
print("=" * 60)

# если код товара нужен, беру обычный код из обучающей части для примеров
default_stock_code = (
    X_train["StockCode"].mode().iloc[0]
    if uses_stock_code
    else None
)

test_scenarios = [
    ("обычный", "Один товар", 1, "United Kingdom", default_stock_code, None),
    ("обычный", "Несколько товаров", 3, "Germany", default_stock_code, None),
    ("обычный", "Другой товар", 5, "France", default_stock_code, None),
    ("обычный", "Большое количество", 10, "USA", default_stock_code, None),
    ("обычный", "Неуказанная страна", 2, "Unspecified", default_stock_code, None),
    ("сложный", "Возврат товара", -3, "United Kingdom", default_stock_code, None),
    ("сложный", "Нулевое количество", 0, "Germany", default_stock_code, None),
    ("сложный", "Новый код товара", 1000, "Australia", "UNKNOWN_TEST_CODE", None),
    ("некорректный", "Текст вместо количества", "abc", "France", default_stock_code, "Ошибка: количество должно быть числом."),
    ("некорректный", "Пустой код товара", 3, "France", "", "Ошибка: введи код товара.")
]

test_results = []

for number, (kind, description, quantity, country, stock_code, expected_error) in enumerate(test_scenarios, start=1):
    result = predict_user(quantity, country, stock_code)

    if expected_error is not None:
        behavior_ok = result == expected_error
        status = "корректно отклонён" if behavior_ok else "FAIL"
    else:
        try:
            predicted_class = result.splitlines()[0].split(": ", 1)[1]
            probability_block = result.split(
                "Вероятности ценовых категорий:\n",
                1
            )[1].split("\n\n", 1)[0]
            probabilities = {
                line.split(": ", 1)[0].replace("• ", "", 1): float(
                    line.split(": ", 1)[1].replace("%", "")
                ) / 100
                for line in probability_block.splitlines()
            }
            behavior_ok = (
                predicted_class in CLASS_NAMES
                and set(probabilities) == set(CLASS_NAMES)
                and all(np.isfinite(value) for value in probabilities.values())
                and all(0 <= value <= 1 for value in probabilities.values())
                and np.isclose(sum(probabilities.values()), 1, atol=0.0002)
                and "Факторы для прогноза" in result
            )
        except (IndexError, ValueError):
            behavior_ok = False
        status = "получен прогноз" if behavior_ok else "FAIL"

    test_results.append({
        "№": number,
        "Тип": kind,
        "Сценарий": description,
        "Вход Quantity": quantity,
        "Страна": country,
        "Код товара": stock_code,
        "Ожидание": expected_error or "прогноз с корректными вероятностями",
        "Результат": result.split("\n")[0],
        "Статус": status
    })

tests_df = pd.DataFrame(test_results)

print(tests_df.to_string(index=False))

tests_df.to_csv(
    RESULTS_DIR / "test_scenarios.csv",
    index=False,
    encoding="utf-8-sig"
)

if (tests_df["Статус"] == "FAIL").any():
    raise AssertionError("Не все сценарии обработаны корректно")

expected_scenario_counts = {
    "обычный": 5,
    "сложный": 3,
    "некорректный": 2
}
actual_scenario_counts = tests_df["Тип"].value_counts().to_dict()
assert actual_scenario_counts == expected_scenario_counts
assert len(tests_df) == 10
print("\nВсе десять сценариев прошли.")


print("\n" + "=" * 60)
print("СОХРАНЕНИЕ АРТЕФАКТОВ")
print("=" * 60)

# сохраняю весь пайплайн, чтобы при загрузке осталась и предобработка
model_path = RESULTS_DIR / "intelligent_system_model.joblib"
metadata_path = RESULTS_DIR / "model_metadata.json"

joblib.dump(final_model, model_path)

metadata = {
    "model": best_model_name,
    "target": TARGET,
    "features": selected_feature_cols,
    "classes": CLASS_NAMES,
    "price_edges": [
        float(train_price_edges[1]),
        float(train_price_edges[2])
    ],
    "random_state": SEED,
    "data": {
        "source": DATA_URL,
        "license": DATA_LICENSE,
        "external_source": EXTERNAL_KAGGLE_URL,
        "external_license": EXTERNAL_DATA_LICENSE
    },
    "split": {
        "train": len(train_df),
        "validation": len(val_df),
        "test": len(test_df),
        "external": len(external_X)
    },
    "metrics": {
        "validation_macro_f1": float(comparison.loc[
            comparison["Модель"] == best_model_name, "F1"
        ].iloc[0]),
        "test": test_metrics,
        "external": external_metrics
    }
}

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, ensure_ascii=False, indent=4)

restored_model = joblib.load(model_path)

# сравниваю несколько ответов до и после загрузки: они должны совпасть
original_predictions = final_model.predict(X_final_train.head(5))
restored_predictions = restored_model.predict(X_final_train.head(5))

assert np.array_equal(
    original_predictions,
    restored_predictions
), "Предсказания загруженной модели отличаются"

print(f"Модель сохранена: {model_path}")
print(f"Метаданные сохранены: {metadata_path}")
print("Проверка загрузки модели пройдена.")


print("\n" + "=" * 60)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ ПРОЕКТА")
print("=" * 60)

print(f"Выбранная модель: {best_model_name}")
print(f"Количество входных признаков финальной модели: {len(selected_feature_cols)}")
print(f"Размер тестовой выборки: {len(X_test)}")
print(f"Accuracy: {test_metrics['Accuracy']:.4f}")
print(f"Precision macro: {test_metrics['Precision']:.4f}")
print(f"Recall macro: {test_metrics['Recall']:.4f}")
print(f"Macro-F1: {test_metrics['F1']:.4f}")
print(f"Ошибочных предсказаний: {int(error_mask.sum())}")
print(f"Ошибок в долях: {error_mask.mean():.2%}")
print(f"Внешний Macro-F1: {external_metrics['F1']:.4f}")

interface_inputs = [
    gr.Number(
        label="Количество товара (например, 3)",
        value=3
    ),
    gr.Dropdown(
        choices=available_countries,
        value="United Kingdom",
        label="Страна заказа"
    )
]
# поле кода товара нужно только тем моделям, которые обучались с этим признаком
if uses_stock_code:
    interface_inputs.append(
        gr.Textbox(
            label="Код товара",
            value=str(default_stock_code),
            placeholder="Введите код, например 85123A",
            max_length=MAX_STOCK_CODE_LENGTH
        )
    )

demo = gr.Interface(
    fn=predict_user,
    inputs=interface_inputs,
    outputs=gr.Textbox(
        label="Результат предсказания",
        lines=11
    ),
    title="Интеллектуальная система классификации цен",
    description=(
        "Заполните данные о товаре: количество, страну заказа и код товара. "
        "Система определит предполагаемую ценовую категорию — низкую, среднюю или высокую — "
        "и покажет вероятности категорий и три наиболее заметных фактора прогноза SHAP. "
        "Результат является предварительной оценкой и не является точной ценой товара."
    )
)

# в colab включаю временную публичную ссылку, на компьютере оставляю локальный адрес
if __name__ == "__main__":
    print("\nОткройте адрес ниже в браузере. Вводить команды здесь не нужно.")
    print("Чтобы завершить приложение, вернитесь в терминал и нажмите Ctrl+C.")
    demo.launch(share="COLAB_RELEASE_TAG" in os.environ)

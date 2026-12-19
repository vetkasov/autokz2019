from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = "https://code.s3.yandex.net/high-education_higher-data-analytics/autokz2019.csv?etag=8366c71d33cc137ee3547c8c320a3940"
CENTER = "Меркур Авто"


def load_sales():
    path = ROOT / "autokz2019.csv"
    raw = pd.read_csv(path if path.exists() else SOURCE, sep=";", decimal=",")
    print("Исходная таблица", raw.shape)
    print(pd.DataFrame({"Тип": raw.dtypes, "Пропуски": raw.isna().sum()}))
    print("Полные совпадения", raw.duplicated().sum())
    unique = raw.drop_duplicates()
    for sample in [raw, unique]:
        domestic = sample[sample["Регион"] != "ЭКСПОРТ"]
        center = domestic["Компания"].str.strip().replace(COMPANIES).eq(CENTER)
        units = domestic["Количество"]
        print(
            f"До удаления полей, {len(sample)} строк, доля центра {units[center].sum() / units.sum():.2%}"
        )
    excluded = [
        "Наименование дилерского центра",
        "Форма расчета",
        "Сегмент",
        "Сегментация Eng",
        "Локализация производства",
        "Тип клиента",
        "Модификация",
    ]
    keys = raw.columns.difference(excluded).tolist()
    dealers = unique.groupby(keys, dropna=False)["Наименование дилерского центра"].transform(
        "nunique"
    )
    print("Строки в группах с разными дилерами", dealers.gt(1).sum())
    sales = raw.drop(columns=excluded).rename(
        columns={
            "Год": "year",
            "Месяц": "month",
            "Компания": "company",
            "Бренд": "brand",
            "Модель": "model",
            "Год выпуска": "production_year",
            "Страна-производитель": "country",
            "Вид топлива": "fuel",
            "Объём двиг, л,": "engine_l",
            "Коробка передач": "transmission",
            "Тип привода": "drive",
            "Регион": "region",
            "Количество": "quantity",
            "Цена, USD": "price_usd",
            "Продажа, USD": "total_usd",
            "Область": "area",
            "Сегментация 2013": "segment",
            "Класс 2013": "class_2013",
        }
    )
    sales = sales.dropna(how="all").drop_duplicates().copy()
    print("После первичной обработки", sales.shape)
    return sales


COUNTRIES = {
    "Германия": "DEU",
    "США": "USA",
    "Австрия": "AUT",
    "Республика Казахстан": "KAZ",
    "Российская Федерация": "RUS",
    "Корея": "KOR",
    "Япония": "JPN",
    "Таиланд": "THA",
    "Китай": "CHN",
    "UK": "GBR",
    "Узбекистан": "UZB",
    "Венгрия": "HUN",
    "Турция": "TUR",
    "Испания": "ESP",
    "Нидерланды": "NLD",
    "Польша": "POL",
    "Швеция": "SWE",
    "Белоруссия": "BLR",
    "Бельгия": "BEL",
}
MONTHS = [
    "Январь",
    "Февраль",
    "Март",
    "Апрель",
    "Май",
    "Июнь",
    "Июль",
    "Август",
    "Сентябрь",
    "Октябрь",
    "Ноябрь",
    "Декабрь",
]
COMPANIES = {
    "Mercur Auto": CENTER,
    "Mercur Autos": CENTER,
    "Каспиан Моторс": "Caspian Motors",
    "Автокапитал": "Autokapital",
    "ММС Рус": "MMC RUS",
    "Ravon Motors Kazakstan": "Равон Моторс Казахстан",
    "Hino Motors": "Хино Моторс Казахстан",
}


def clean_sales(data):
    df = data.copy()
    for col in df.select_dtypes("object"):
        df[col] = df[col].str.strip().replace(["#Н/Д", "0", ""], pd.NA)

    df["company"] = df.company.replace(COMPANIES)
    df["country"] = df.country.map(COUNTRIES)
    for col in ["region", "area"]:
        df[col] = df[col].str.title().str.replace(r"^Г\.", "г. ", regex=True)

    month = df.month.map(dict(zip(MONTHS, range(1, 13))))
    df["sale_date"] = (
        pd.to_datetime({"year": df.year, "month": month, "day": 1}) + pd.offsets.MonthEnd()
    )
    df = df.drop(columns=["year", "month"])
    df["production_year"] = df.production_year.str.replace(r"\s", "", regex=True).astype("Int64")
    for col in ["quantity", "price_usd", "total_usd"]:
        df[col] = pd.to_numeric(df[col])
    # Шесть строк без количества и с нулевой суммой не подтверждают продажу.
    df = df.loc[~(df.quantity.isna() & df.total_usd.eq(0))].copy()
    df["quantity"] = df.quantity.astype("int64")

    # У части Renault объём попал в поле топлива, а коробка — в поле объёма.
    shifted = df.brand.eq("Renault") & df.fuel.isin(["2", "1,6"])
    df.loc[shifted, "transmission"] = df.loc[shifted, "engine_l"]
    df.loc[shifted, "engine_l"] = df.loc[shifted, "fuel"]
    df["fuel"] = df.fuel.str.lower().map(
        {
            "бензин": "F",
            "дизель": "D",
            "электро": "E",
            "электричество": "E",
            "гибрид": "HYB",
        }
    )
    df.loc[df.brand.eq("Jaguar") & df.model.eq("I-Pace"), "fuel"] = "E"
    engine = df.engine_l.str.replace(",", ".").str.extract(r"^(\d+(?:\.\d+)?)", expand=False)
    df["engine_l"] = pd.to_numeric(engine).mask(df.fuel.eq("E"))
    niva = df.brand.eq("Chevrolet") & df.model.eq("Niva")
    df.loc[niva & df.engine_l.gt(1.7), "engine_l"] = 1.7

    # В этих двух строках значение 8,7 резко расходится с данными по той же модели.
    suspect = (df.brand.eq("Volkswagen") & df.model.eq("Polo")) | (
        df.brand.eq("Isuzu") & df.model.eq("NMR")
    )
    df.loc[suspect & df.engine_l.eq(8.7), "engine_l"] = pd.NA

    drive = df.drive.str.lower().str.replace("х", "x").str.replace(" ", "")
    df["drive"] = drive.map(
        {
            "передний": "FWD",
            "передний(ff)": "FWD",
            "ff": "FWD",
            "fwd": "FWD",
            "задний": "RWD",
            "rwd": "RWD",
            "2wd": "2WD",
            "4x2": "2WD",
            "4x2.2": "2WD",
            "полный": "4WD",
            "awd": "4WD",
            "4wd": "4WD",
            "4x4": "4WD",
            "quattro": "4WD",
            "4motion": "4WD",
        }
    )
    gear = (
        df.transmission.str.upper()
        .str.translate(str.maketrans("АМТ", "AMT"))
        .str.replace(r"[\s/]", "", regex=True)
    )
    gearbox = pd.Series(index=df.index, dtype="object")
    manual = gear.str.fullmatch(r"\d*M[T]?|MКПП?|MЕХ\.", na=False)
    auto = gear.str.contains(r"AT|AКП|TRONIC|CVT|DSG|DCT|PDK|AMT|POWERSHIFT|^\d+A$", na=False)
    gearbox.loc[manual] = "Механика"
    gearbox.loc[auto | df.transmission.eq("РЕДУКТОР") | (gear.eq("8") & df.model.eq("Cayenne"))] = (
        "Автомат"
    )
    df["transmission"] = gearbox
    for col in ["fuel", "transmission", "drive", "segment", "class_2013"]:
        df[col] = df[col].astype("category")

    assert df.country.notna().all() and df.sale_date.dt.is_month_end.all()
    assert (df.quantity * df.price_usd - df.total_usd).abs().lt(1).all()
    return df.drop_duplicates()


def volumes(df, key):
    return df.groupby(key, observed=True, dropna=False).quantity.sum().sort_values(ascending=False)


def explore(market):
    sold = market.loc[market.quantity > 0]
    cars = sold.loc[sold.index.repeat(sold.quantity)]
    print(cars[["price_usd", "engine_l", "production_year"]].describe())
    print(cars.groupby("segment", observed=True).price_usd.median())
    print(cars.groupby("engine_l").price_usd.agg(["size", "median"]).nlargest(8, "size"))
    print(market.nlargest(5, "quantity")[["brand", "model", "quantity", "total_usd"]])
    for key in ["brand", ["brand", "model"], "region", "fuel", "transmission", "production_year"]:
        print(volumes(market, key).head(10))
    monthly = volumes(market, "sale_date").sort_index()
    print(monthly)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("Казахстан · январь — сентябрь 2019 года", fontsize=16)
    price, engine, year, trend = axes.flat
    bands = pd.cut(
        cars.price_usd / 1000,
        [0, 10, 15, 20, 25, 30, 50, 100, float("inf")],
        labels=["≤10", "10–15", "15–20", "20–25", "25–30", "30–50", "50–100", ">100"],
    )
    bands.value_counts(sort=False).plot.bar(ax=price, rot=25, color="#236488")
    price.set(title="Цена, тыс. долларов", xlabel="")
    engines = pd.cut(
        cars.engine_l,
        [0, 1.5, 1.6, 1.8, 2, 2.5, 3, 4, float("inf")],
        labels=["≤1,5", "1,5–1,6", "1,6–1,8", "1,8–2", "2–2,5", "2,5–3", "3–4", ">4"],
    )
    engines.value_counts(sort=False).plot.bar(ax=engine, rot=25, color="#236488")
    engine.set(title="Объём двигателя, л", xlabel="")
    counts = cars.production_year.value_counts().sort_index()
    year.bar(counts.index.astype(str), counts, color="#236488")
    year.set_title("Год выпуска")
    trend.plot(monthly.index.month, monthly, marker="o", color="#ad4825", lw=2)
    trend.set(title="Продажи за вычетом возвратов", xticks=range(1, 10), xlabel="Месяц")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylabel("Автомобили, шт.")
    fig.savefig(ROOT / "market.png", dpi=160)
    plt.close(fig)


def indicators(df):
    positive = df[df.quantity > 0]
    return pd.Series(
        {
            "Продано, шт.": df.quantity.sum(),
            "Выручка, USD": df.total_usd.sum(),
            "Средняя сумма операции, USD": positive.total_usd.mean(),
            "Выручка на автомобиль, USD": df.total_usd.sum() / df.quantity.sum(),
        }
    )


def compare(market):
    center = market[market.company == CENTER]
    kpi = pd.DataFrame({"Рынок": indicators(market), CENTER: indicators(center)})
    print(kpi.to_string(float_format="{:,.2f}".format))
    print("Доля в продажах и выручке, %", (100 * kpi[CENTER] / kpi["Рынок"]).iloc[:2])
    print(volumes(center, "model"))
    polo = center[center.brand.eq("Volkswagen") & center.model.eq("Polo")]
    print(f"Доля Polo в продажах центра {polo.quantity.sum() / center.quantity.sum():.1%}")
    print(f"Доля Polo в выручке центра {polo.total_usd.sum() / center.total_usd.sum():.1%}")
    print(center.groupby("brand").total_usd.sum() / center.total_usd.sum())
    print(
        market[market.brand == "Volkswagen"]
        .pivot_table(
            index="region",
            columns="company",
            values="quantity",
            aggfunc="sum",
        )
        .to_string()
    )
    print(center.nlargest(3, "quantity")[["model", "region", "quantity"]])
    for key in ["brand", "region", "segment"]:
        table = pd.DataFrame({"Рынок": volumes(market, key), CENTER: volumes(center, key)})
        table[CENTER] = table[CENTER].fillna(0).astype(int)
        table["Доля центра, %"] = 100 * table[CENTER] / table["Рынок"]
        table["Структура центра, %"] = 100 * table[CENTER] / center.quantity.sum()
        table["Структура рынка, %"] = 100 * table["Рынок"] / market.quantity.sum()
        print(table.sort_values(CENTER, ascending=False).round(2).to_string())


if __name__ == "__main__":
    sales = clean_sales(load_sales())
    print("Очищенная таблица", sales.shape)
    market = sales[sales.region != "Экспорт"]
    explore(market)
    compare(market)
    sales.to_csv(ROOT / "autokz2019_clean.csv", index=False)

import script_no_pandas as tsg
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


def generate_ts(n_points=1000, seed=42):
    # Генерация данных
    dates, values = tsg.generate_time_series(n_points=n_points, seed=seed)

    # Визуализация
    tsg.plot_time_series(dates, values)

    # Сохранение
    # filename = tsg.save_to_csv(dates, values)

    return dates, values


def adf_test(series):
    for d in range(0, 2):
        if d == 0:
            result = adfuller(series.dropna())
        else:
            result = adfuller(series.diff(periods=40).dropna())

        print(f"\n------------------ADF TEST {d}d------------------")
        print("ADF Statistic:", result[0])
        print("p-value:", result[1])
        print("Critical Values:")
        for key, value in result[4].items():
            print(f" {key}: {value}")


def kpss_test(series):
    for d in range(0, 2):
        if d == 0:
            result = kpss(series.dropna(), regression='ct', nlags='auto')
        else:
            result = kpss(series.diff(periods=40).dropna(), regression='ct', nlags='auto')

        print(f"\n------------------KPSS TEST {d}d------------------")
        print("KPSS Statistic:", result[0])
        print("p-value:", result[1])
        print("Lags used:", {result[2]})
        print("Critical Values:")
        for key, value in result[3].items():
            print(f" {key}: {value}")


def pp_test(series):
    for d in range(0, 2):
        if d == 0:
            result = adfuller(series.dropna(), regression='ct', autolag='AIC')
        else:
            result = adfuller(series.diff(periods=40).dropna(), regression='ct', autolag='AIC')

        print(f"\n------------------PP TEST {d}d------------------")
        print("PP Statistic:", result[0])
        print("p-value:", result[1])
        print("Lags used:", {result[2]})
        print("n observations:", result[3])
        for key, value in result[4].items():
            print(f" {key}: {value}")


def decompose(series):
    result = seasonal_decompose(series, model='additive', period=40, extrapolate_trend='freq')

    # Получение осей
    fig = result.plot()
    axes = fig.axes

    for ax in axes:
        # Включаем основную сетку
        ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.xaxis.set_major_locator(mdates.MonthLocator())  # Деления каждый месяц
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))

        # Наклон дат
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    fig.tight_layout()
    plt.show()
    return result


def acf_pacf(series):
    for d in range(0, 2):
        if d == 0:
            acf_values = acf(series.dropna(), nlags=40)
            pacf_values = pacf(series.dropna(), nlags=40)
        else:
            acf_values = acf(series.diff(periods=40).dropna(), nlags=40)
            pacf_values = pacf(series.diff(periods=40).dropna(), nlags=40)

        print(f"\n------------------ACF {d}d------------------")
        print(acf_values)
        print(f"\n------------------PACF {d}d------------------")
        print(pacf_values)

        if d == 0:
            plot_acf(series.dropna(), lags=40)
            plot_pacf(series.dropna(), lags=40, method='ywm') # ywm - Янга-Валкера
            plt.tight_layout()
            plt.show()
        else:
            plot_acf(series.diff(periods=40).dropna(), lags=40)
            plot_pacf(series.diff(periods=40).dropna(), lags=40, method='ywm')  # ywm - Янга-Валкера
            plt.tight_layout()
            plt.show()


def sarima_test(series):
    print("\n------------------Подбор SARIMA------------------")
    auto_model = auto_arima(series,
                            seasonal=True,
                            m=40,
                            start_p=0, max_p=2,
                            start_q=0, max_q=2,
                            start_P=0, max_P=1,
                            start_Q=0, max_Q=1,
                            d=1, D=1,
                            trace=True,  # Подробный вывод
                            error_action='ignore',
                            suppress_warnings=True,
                            stepwise=True,
                            n_fits=20)

    order = auto_model.order
    seasonal_order = auto_model.seasonal_order
    return order, seasonal_order


def forecast_to_known(series, order, seasonal_order):
    train = series.iloc[:-40]
    test = series.iloc[-40:]

    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model = model.fit(disp=False)
    model.predict(n_periods=40)
    forecast_result = model.get_forecast(steps=40)
    forecast = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=0.05)

    print(f"\n------------------Прогноз на {40} периодов------------------")
    print(f"Средние значения: {forecast.values[:5]}...")
    print(f"95% доверительный интервал: ±{(conf_int.iloc[:, 1] - conf_int.iloc[:, 0]).mean():.2f}")

    plt.figure(figsize=(15, 7))

    # Исторические данные
    plt.plot(train.index, train.values, 'b-', label='Обучающие данные', alpha=0.7)

    plt.plot(series.index, series.values, 'g-', label='Реальные значения', alpha=0.7)

    # Прогноз
    forecast_index = pd.date_range(
        start=train.index[-1] + pd.Timedelta(days=1),
        periods=len(forecast),
        freq=pd.infer_freq(train.index) or 'D'
    )

    plt.plot(forecast_index, forecast.values, 'r-', label='Прогноз', linewidth=2)

    # Доверительные интервалы
    if conf_int is not None:
        plt.fill_between(
            forecast_index,
            conf_int.iloc[:, 0],
            conf_int.iloc[:, 1],
            color='r', alpha=0.2, label=f'{int(95)}% доверительный интервал'
        )

    # Разделительная линия между обучением и прогнозом
    plt.axvline(x=train.index[-1], color='k', linestyle='--', alpha=0.5, label='Начало прогноза')

    plt.title(f'Прогноз SARIMA на {len(forecast)} периодов (s={110})')
    plt.xlabel('Дата')
    plt.ylabel('Значение')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Ошибки
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = mean_absolute_percentage_error(test, forecast) * 100

    print(f"MAE (Средняя абсолютная ошибка): {mae:.2f}")
    print(f"RMSE (Среднеквадратичная ошибка): {rmse:.2f}")
    print(f"MAPE (Средняя абсолютная % ошибка): {mape:.1f}%")


def forecast_to_unknown(series, order, seasonal_order):
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    model = model.fit(disp=False)
    model.predict(n_periods=40)
    forecast_result = model.get_forecast(steps=40)
    forecast = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=0.05)

    last_date = series.index[-1]

    print(f"\n------------------Прогноз на {40} периодов------------------")
    print(f"Средние значения: {forecast.values[:5]}...")
    print(f"95% доверительный интервал: ±{(conf_int.iloc[:, 1] - conf_int.iloc[:, 0]).mean():.2f}")

    plt.figure(figsize=(15, 7))

    # Исторические данные
    plt.plot(series.index, series.values, 'b-', label='Обучающие данные', alpha=0.7)

    # Прогноз
    forecast_index = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=len(forecast),
        freq=pd.infer_freq(series.index) or 'D'
    )

    plt.plot(forecast_index, forecast.values, 'r-', label='Прогноз', linewidth=2)

    # Доверительные интервалы
    if conf_int is not None:
        plt.fill_between(
            forecast_index,
            conf_int.iloc[:, 0],
            conf_int.iloc[:, 1],
            color='r', alpha=0.2, label=f'{int(95)}% доверительный интервал'
        )

    # Разделительная линия между обучением и прогнозом
    plt.axvline(x=series.index[-1], color='k', linestyle='--', alpha=0.5, label='Начало прогноза')

    plt.title(f'Прогноз SARIMA на {len(forecast)} периодов (s={110})')
    plt.xlabel('Дата')
    plt.ylabel('Значение')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    dates, values = generate_ts()
    series = pd.Series(values, index=pd.to_datetime(dates))

    # Тесты
    adf_test(series)
    kpss_test(series)
    pp_test(series)

    # Разложение
    decompose(series)

    # Автокорреляционные функции
    acf_pacf(series)

    # SARIMAX (Потому что ряд нестационарен, имеет сезонность)
    order, seasonal_order = sarima_test(series)

    # Прогнозы на известный и неизвестный периоды
    forecast_to_known(series, order, seasonal_order)
    forecast_to_unknown(series, order, seasonal_order)

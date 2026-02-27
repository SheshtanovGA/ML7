import script_no_pandas as tsg
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.layers import LSTM, Dense, Dropout

from keras.models import Sequential
from keras.callbacks import EarlyStopping

def generate_ts(n_points=1000, seed=42):
    # Генерация данных
    dates, values = tsg.generate_time_series(n_points=n_points, seed=seed)

    # Визуализация
    tsg.plot_time_series(dates, values)

    # Сохранение
    # filename = tsg.save_to_csv(dates, values)

    return dates, values


def confidence(predictions, historical_errors=None):
    if historical_errors is None:
        std_pred = np.std(predictions) if len(predictions) > 1 else predictions[0] * 0.1
        # Множитель, который растет с горизонтом прогноза
        horizon_multiplier = np.linspace(1.0, 2.0, len(predictions))
        # 0.5 - коэффициент для уменьшения слишком широких интервалов
        errors = std_pred * horizon_multiplier * 0.5
    else:
        mae = np.mean(np.abs(historical_errors))
        horizon_multiplier = np.linspace(1.0, 3.0, len(predictions))
        errors = mae * horizon_multiplier

    z_score = 1.96  # Для 95% доверительного интервала

    lower_bound = predictions - z_score * errors
    upper_bound = predictions + z_score * errors

    return lower_bound, upper_bound, errors


def prepare_for_lstm(data, n_steps=40):
    # Разбиваем на признаки и целевую переменную
    X, y = [], []
    for i in range(len(data) - n_steps):
        X.append(data[i:(i + n_steps)])
        y.append(data[i + n_steps])
    return np.array(X), np.array(y)


def build_lstm(input_shape, lstm_units=50, dropout_rate=0.2):
    # lstm_units - количество нейронов
    # dropout_rate - процент нейронов, которые будут отключены, чтоы избежать переобучения
    model = Sequential()  # Создание последовательной модели
    # 1 слой
    model.add(LSTM(lstm_units, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(dropout_rate))
    # 2 слой
    model.add(LSTM(lstm_units, return_sequences=True))
    model.add(Dropout(dropout_rate))
    # 3 слой
    model.add(LSTM(lstm_units // 2))
    model.add(Dropout(dropout_rate))
    # Выходной слой
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model


def train_lstm(X_train, y_train, X_val, y_val, epochs=100, batch_size=32, patience=20):
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,  # Сколько эпох ждать улучшения val_loss перед остановкой
        restore_best_weights=True,
        verbose=1  # Вывод сообщения об остановке
    )
    model = build_lstm((X_train.shape[1], X_train.shape[2]))
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping],
        verbose=1
    )
    return model, history


def errors(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"---------Метрики---------")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²: {r2:.4f}")

    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R²': r2}


def estimate_uncertainty_from_residuals(model, X_train, y_train, scaler):
    # Предсказания на обучающей выборке
    train_pred_scaled = model.predict(X_train, verbose=0).flatten()

    # Вычисляем остатки
    residuals_scaled = y_train - train_pred_scaled

    # Обратная нормализация
    dummy = np.zeros((len(residuals_scaled), 2))
    dummy[:, 0] = residuals_scaled
    dummy_original = scaler.inverse_transform(dummy)
    residuals_original = dummy_original[:, 0]

    # Статистика остатков
    std_residuals = np.std(residuals_original)
    mae = np.mean(np.abs(residuals_original))

    return {
        'std_residuals': std_residuals,
        'mae': mae,
        'residuals': residuals_original
    }


def forecast(model, last_sequence, n_steps, scaler, residual_stats):
    # Точечный прогноз
    predictions_scaled = []
    current_sequence = last_sequence.copy()

    for _ in range(n_steps):
        temp_input = current_sequence.reshape(1, len(current_sequence), 1)
        next_pred = model.predict(temp_input, verbose=0)[0, 0]
        predictions_scaled.append(next_pred)
        current_sequence = np.roll(current_sequence, -1) # np.roll сдвигает массив на 1 влево
        current_sequence[-1] = next_pred

    predictions_scaled = np.array(predictions_scaled)

    # Обратная нормализация
    predictions = scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).flatten()

    # Оценка неопределенности
    base_error = residual_stats['std_residuals']
    horizon_multiplier = np.linspace(1.0, 2.5, n_steps)  # Ошибка растет на 150% к концу

    # Случайность для реалистичности
    np.random.seed(42)
    random_component = 0.1 * base_error * np.random.randn(n_steps)

    errors = base_error * horizon_multiplier + np.abs(random_component)

    return predictions, errors


def plot_results_with_proper_ci(dates, original_values, test_pred=None, future_pred=None,
                                test_errors=None, future_errors=None,
                                train_split=800, test_start=9600):
    plt.figure(figsize=(16, 10))

    if isinstance(dates[0], str):
        dates = pd.to_datetime(dates)

    # Оригинальные данные
    plt.plot(dates, original_values, label='Оригинальные данные', alpha=0.8,
             linewidth=1.5, color='blue', zorder=1)

    # Разделение данных
    plt.axvline(x=dates[train_split], color='gray', linestyle='--', alpha=0.7,
                linewidth=1.5, label=f'Конец обучения')

    # Тестовая выборка с ДИ
    if test_pred is not None:
        test_dates = dates[test_start:test_start + len(test_pred)]
        plt.plot(test_dates, test_pred, label='Предсказание на тесте',
                 color='red', linewidth=2, zorder=3)

        if test_errors is not None:
            test_lower = test_pred - 1.96 * test_errors
            test_upper = test_pred + 1.96 * test_errors
            plt.fill_between(test_dates, test_lower, test_upper, color='red',
                             alpha=0.2, label='95% ДИ для теста', zorder=2)

    # Будущий прогноз с ДИ
    if future_pred is not None:
        last_date = dates[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                     periods=len(future_pred), freq='D')

        plt.plot(future_dates, future_pred, label='Прогноз на будущее',
                 color='green', linewidth=2.5, linestyle='-',
                 marker='o', markersize=4, zorder=4)

        if future_errors is not None:
            future_lower = future_pred - 1.96 * future_errors
            future_upper = future_pred + 1.96 * future_errors

            # Область доверительного интервала
            plt.fill_between(future_dates, future_lower, future_upper, color='green',
                             alpha=0.3, label='95% ДИ для прогноза', zorder=2)

            # Линии границ
            plt.plot(future_dates, future_lower, 'g--', alpha=0.5, linewidth=1)
            plt.plot(future_dates, future_upper, 'g--', alpha=0.5, linewidth=1)

            # Статистика по ДИ
            ci_widths = future_upper - future_lower
            print(f"\nСтатистика доверительных интервалов для прогноза:")
            print(f"Средняя ширина: {np.mean(ci_widths):.2f}")
            print(f"Медианная ширина: {np.median(ci_widths):.2f}")
            print(f"Отношение ширина/значение: {(np.mean(ci_widths) / np.mean(np.abs(future_pred))) * 100:.1f}%")

    # Область тестирования
    if test_pred is not None:
        test_start_date = dates[test_start]
        test_end_date = test_dates[-1] if 'test_dates' in locals() else dates[-1]
        plt.axvspan(test_start_date, test_end_date, alpha=0.1, color='yellow',
                    label='Тестовая выборка')

    plt.xlabel('Дата', fontsize=12)
    plt.ylabel('Значение', fontsize=12)
    plt.title('Прогнозирование временного ряда',
              fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def main_pipeline(dates, values, seasonality=40, forecast_horizon=40):
    # Строки в даты
    if isinstance(dates[0], str):
        dates = pd.to_datetime(dates)

    # Нормализация
    print("\n1. Нормализация данных")
    scaler = MinMaxScaler()
    values_scaled = scaler.fit_transform(values.reshape(-1, 1)).flatten()

    # Деление на тренировочную и тестовую выборки
    print("\n2. Разделение данных")
    train_size = int(len(values_scaled) * 0.8)
    test_start = train_size
    train_data = values_scaled[:train_size]
    test_data = values_scaled[test_start:]

    # Подготовка данных для LSTM
    print("\n3. Подготовка данных для LSTM")
    X_train, y_train = prepare_for_lstm(train_data, seasonality)

    # Деление на обучение и валидацию
    val_split = int(len(X_train) * 0.8)
    X_train_final, X_val = X_train[:val_split], X_train[val_split:]
    y_train_final, y_val = y_train[:val_split], y_train[val_split:]

    X_test, y_test = prepare_for_lstm(test_data, seasonality)

    # Изменение формы
    X_train_final = X_train_final.reshape((X_train_final.shape[0], X_train_final.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    print("\n4. Обучение модели LSTM")
    model, history = train_lstm(X_train_final, y_train_final, X_val, y_val)

    print("\n5. Оценка неопределенности на основе остатков")
    residual_stats = estimate_uncertainty_from_residuals(model, X_train_final, y_train_final, scaler)

    print(f"Стандартное отклонение остатков: {residual_stats['std_residuals']:.4f}")
    print(f"Средняя абсолютная ошибка: {residual_stats['mae']:.4f}")

    print("\n6. Предсказание на тестовой выборке")
    y_test_pred_scaled = model.predict(X_test, verbose=0, batch_size=32).flatten()

    y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_test_pred = scaler.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()

    # Ошибки на тестовой выборке
    test_errors = np.abs(y_test_original - y_test_pred)
    mae = np.mean(test_errors)
    print(f"Средняя абсолютная ошибка на тесте: {mae:.4f}")

    # Оценка модели
    test_metrics = errors(y_test_original, y_test_pred)

    print("\n7. Прогноз на будущее")
    last_known_sequence = values_scaled[-seasonality:]

    future_predictions, future_errors = forecast(model, last_known_sequence, forecast_horizon,
                                                 scaler, residual_stats
                                                 )

    print("\n8. Визуализация результатов...")
    plot_results_with_proper_ci(
        dates=dates,
        original_values=values,
        test_pred=y_test_pred,
        future_pred=future_predictions,
        test_errors=test_errors,
        future_errors=future_errors,
        train_split=train_size,
        test_start=test_start
    )

    print("---------Анализ качества модели---------")

    # Ошибки на разных выборках
    train_errors = np.abs(residual_stats['residuals'])

    print(f"\nСредние абсолютные ошибки:")
    print(f"Обучающая выборка: {np.mean(train_errors):.4f}")
    print(f"Тестовая выборка: {mae:.4f}")


if __name__ == '__main__':
    dates, values = generate_ts()
    # Запуск основного пайплайна
    main_pipeline(dates, values, seasonality=40, forecast_horizon=40)

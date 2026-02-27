from Net import Net
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import matplotlib.pyplot as plt


def iris_test(X, y, net, info=True):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Нормализация
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Преобразование в массивы
    X_train_list = X_train_scaled.tolist()
    X_test_list = X_test_scaled.tolist()
    y_train_list = [[label] for label in y_train.tolist()]

    # У ириса 4 признака
    network = Net(net, learning_rate=0.1)
    losses = network.train(X_train_list, y_train_list, epochs=2000, info=info)
    y_pred = network.predict(X_test_list)

    # Метрики
    accuracy = accuracy_score(y_test, y_pred) * 100
    precision = precision_score(y_test, y_pred, zero_division=0) * 100
    recall = recall_score(y_test, y_pred, zero_division=0) * 100
    f1 = f1_score(y_test, y_pred, zero_division=0) * 100

    print(f"\nМетрики:")
    print(f"Accuracy:  {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall:    {recall:.2f}%")
    print(f"F1-score:  {f1:.2f}%")
    print(f"Final loss: {losses[-1]:.6f}")

    X_2d = X[:, [2, 3]]  # индексы 2 и 3 - petal length, petal width

    # Создание сетки для предсказаний
    x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
    y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))

    # Подготовка данных для предсказания
    grid_points = []
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            # Создаем точку с 4 признаками
            point = np.zeros(4)
            point[2] = xx[i, j]  # petal length
            point[3] = yy[i, j]  # petal width
            point[0] = X[:, 0].mean()  # sepal length среднее
            point[1] = X[:, 1].mean()  # sepal width среднее
            grid_points.append(point)

    grid_points = np.array(grid_points)

    # Нормализация
    grid_points_scaled = scaler.transform(grid_points)

    # Предсказания
    predictions = []
    for point in grid_points_scaled:
        pred = network.forward(point.tolist())[0]
        predictions.append(1 if pred > 0.5 else 0)

    # В матрицу
    predictions = np.array(predictions).reshape(xx.shape)

    plt.figure(figsize=(10, 6))

    # Заливка
    plt.contourf(xx, yy, predictions, alpha=0.3, cmap=plt.cm.RdYlBu, levels=[-0.5, 0.5, 1.5])

    # Исходные точки
    colors = ['red' if label == 0 else 'blue' for label in y]
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=colors, edgecolors='k', s=50,
                label=['Setosa (0)', 'Versicolor (1)'])

    plt.xlabel('Petal Length')
    plt.ylabel('Petal Width')
    plt.title(net)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    return accuracy, precision, recall, f1, losses[-1]


if __name__ == "__main__":
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Классы 0 (setosa) и 1 (versicolor)
    mask = (y == 0) | (y == 1)
    X_binary = X[mask]
    y_binary = y[mask]

    print("\n-------------1 задача-------------")
    accuracy1, precision1, recall1, f11, final_loss1 = iris_test(X_binary, y_binary, [4, 1], False)

    print("\n-------------2 задача-------------")
    accuracy2, precision2, recall2, f12, final_loss2 = iris_test(X_binary, y_binary, [4, 10, 10, 1], False)

    print("\n-------------Сравнение-------------")
    print(f"{'Метрики':15}{'[4,1]':10}{'[4,10,10,1]':10}")
    print(f"{'Accuracy':10}{accuracy1:10}{accuracy2:10}")
    print(f"{'Precision':10}{precision1:10}{precision2:10}")
    print(f"{'Recall':10}{recall1:10}{recall2:10}")
    print(f"{'F1 score':10}{f11:10}{f12:10}")
    print(f"{'Loss':10}{round(final_loss1, 6):10}{round(final_loss2, 6):10}")
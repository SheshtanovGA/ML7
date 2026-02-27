import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

# Загрузка данных MNIST
print("Загрузка данных MNIST...")
mnist = fetch_openml('mnist_784', version=1, parser='auto')
X, y = mnist.data, mnist.target.astype(int)

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=5000, random_state=42, stratify=y_train
)

print(f"Размеры данных:")
print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Предобработка данных для MLP
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Создание и обучение MLP
print("\n" + "="*50)
print("Обучение MLP (scikit-learn)...")
print("="*50)

mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation='relu',
    solver='adam',
    alpha=0.0001,
    batch_size=128,
    learning_rate='adaptive',
    learning_rate_init=0.001,
    max_iter=50,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    verbose=True,
    random_state=42
)

mlp.fit(X_train_scaled, y_train)

# Предсказания на тестовой выборке
y_pred_mlp = mlp.predict(X_test_scaled)
y_proba_mlp = mlp.predict_proba(X_test_scaled)

# Метрики для MLP
print("\nMLP Results:")
print("="*50)
mlp_accuracy = accuracy_score(y_test, y_pred_mlp)
print(f"Accuracy: {mlp_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_mlp))

# Матрица ошибок
cm_mlp = confusion_matrix(y_test, y_pred_mlp)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - MLP')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()


# Определение архитектуры LeNet-5
class LeNet5(nn.Module):
    def __init__(self, num_classes=10):  # 0-9
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)  # 1 свёрточный слой
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)  # 2 свёрточный слой
        # Полносвязные слои
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        # Вспомогательные слои
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)  # Регуляризация

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)  # -1 - PyTorch автоматически вычисляет размер батча? 16*5*5: 3D -> 1D
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


# Подготовка данных для PyTorch
def prepare_torch_data(X, y, batch_size=64):
    # Преобразование в тензоры PyTorch и reshape для CNN
    X_tensor = torch.FloatTensor(X.values if hasattr(X, 'values') else X)
    X_tensor = X_tensor.view(-1, 1, 28, 28) / 255.0  # нормализация [0, 1]
    y_tensor = torch.LongTensor(y.values if hasattr(y, 'values') else y)

    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


# Создание DataLoader'ов
train_loader = prepare_torch_data(X_train, y_train, batch_size=64)
val_loader = prepare_torch_data(X_val, y_val, batch_size=64)
test_loader = prepare_torch_data(X_test, y_test, batch_size=64)

# Инициализация модели, функции потерь и оптимизатора
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Используется устройство: {device}")

model = LeNet5(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)  # Уменьшает lr каждые 10 эпох


# Обучение модели
def train_model(model, train_loader, val_loader, epochs=20):
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(epochs):
        # Обучение
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Валидация
        model.eval()
        val_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += criterion(output, target).item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100. * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        scheduler.step()

        print(f'Epoch {epoch + 1}/{epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print('-' * 50)

    return train_losses, val_losses, train_accs, val_accs


print("\n" + "=" * 50)
print("Обучение CNN (LeNet-5 с PyTorch)...")
print("=" * 50)

train_losses, val_losses, train_accs, val_accs = train_model(model, train_loader, val_loader, epochs=20)

# Графики обучения
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses, label='Train')
ax1.plot(val_losses, label='Validation')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Loss during training')
ax1.legend()
ax1.grid(True)

ax2.plot(train_accs, label='Train')
ax2.plot(val_accs, label='Validation')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Accuracy during training')
ax2.legend()
ax2.grid(True)
plt.tight_layout()
plt.show()


# Тестирование модели
def evaluate_model(model, test_loader):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            probs = F.softmax(output, dim=1)
            _, predicted = output.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_targets), np.array(all_probs)


print("\n" + "=" * 50)
print("Тестирование CNN...")
print("=" * 50)

y_pred_cnn, y_test_cnn, y_proba_cnn = evaluate_model(model, test_loader)

# Метрики для CNN
print("\nCNN Results:")
print("=" * 50)
cnn_accuracy = accuracy_score(y_test_cnn, y_pred_cnn)
print(f"Accuracy: {cnn_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test_cnn, y_pred_cnn))

# Матрица ошибок для CNN
cm_cnn = confusion_matrix(y_test_cnn, y_pred_cnn)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - CNN (LeNet-5)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()


# 4. Сравнительный анализ
print("\n" + "="*60)
print("СРАВНИТЕЛЬНЫЙ АНАЛИЗ МОДЕЛЕЙ")
print("="*60)

print(f"\n{'Метрика':<20} {'MLP':<15} {'CNN':<15}")
print("-" * 50)

# Точность
print(f"{'Accuracy':<20} {mlp_accuracy:<15.4f} {cnn_accuracy:<15.4f}")

# Точность по классам
mlp_report = classification_report(y_test, y_pred_mlp, output_dict=True)
cnn_report = classification_report(y_test_cnn, y_pred_cnn, output_dict=True)

print(f"\n{'Класс':<10} {'MLP F1':<15} {'CNN F1':<15}")
print("-" * 40)
for i in range(10):
    mlp_f1 = mlp_report[str(i)]['f1-score']
    cnn_f1 = cnn_report[str(i)]['f1-score']
    print(f"{i:<10} {mlp_f1:<15.4f} {cnn_f1:<15.4f}")


# Визуализация сравнения
fig, axes = plt.subplots(1, 2, figsize=(12, 10))

# 1. Сравнение точности
models = ['MLP', 'CNN']
accuracies = [mlp_accuracy, cnn_accuracy]
bars = axes[0].bar(models, accuracies, color=['blue', 'orange'])
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Сравнение точности моделей')
axes[0].set_ylim([min(accuracies) - 0.05, 1.0])
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{acc:.4f}', ha='center', va='bottom')

# 2. Сравнение F1-score по классам
f1_mlp = [mlp_report[str(i)]['f1-score'] for i in range(10)]
f1_cnn = [cnn_report[str(i)]['f1-score'] for i in range(10)]
x = np.arange(10)
width = 0.35
axes[1].bar(x - width/2, f1_mlp, width, label='MLP', color='blue')
axes[1].bar(x + width/2, f1_cnn, width, label='CNN', color='orange')
axes[1].set_xlabel('Класс (цифра)')
axes[1].set_ylabel('F1-Score')
axes[1].set_title('F1-Score по классам')
axes[1].set_xticks(x)
axes[1].set_xticklabels([str(i) for i in range(10)])
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('Сравнительный анализ моделей', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()


# По всем парамерам лучше CNN
# MLP сам по себе плохо работает с изображениями
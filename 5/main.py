import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import random
import re
import string


class WordGenerator:
    def __init__(self, text_path, seq_length=2):
        self.text_path = text_path
        self.seq_length = seq_length

        # Загрузка текста
        with open(text_path, 'r', encoding='utf-8') as f:
            translator = str.maketrans('', '', string.punctuation)  # Для удаления пунктуации
            text = f.read().lower().translate(translator)

        # Создание словаря
        words = text.split()
        unique_words = sorted(set(words))

        self.word_to_idx = {word: i for i, word in enumerate(unique_words)}
        self.idx_to_word = {i: word for i, word in enumerate(unique_words)}

        self.vocab_size = len(unique_words)

        print(f"Уникальных слов: {self.vocab_size}")
        print(f"Всего слов: {len(words)}")

        # Преобразование текста в индексы
        data = [self.word_to_idx[word] for word in words]

        # Создание обучающих данных
        sequences = []
        next_words = []

        # N-граммы
        for i in range(len(data) - seq_length):
            sequences.append(data[i:i + seq_length])
            next_words.append(data[i + seq_length])

        self.X = np.array(sequences)
        self.y = keras.utils.to_categorical(next_words, num_classes=self.vocab_size)  # Преобразует целевые слова в one-hot encoding

        print(f"Обучающих примеров: {len(sequences)}")

        # Создание простой модели
        self.model = keras.Sequential([
            layers.Embedding(self.vocab_size, 32, input_length=seq_length),
            layers.LSTM(64),
            layers.Dense(32, activation='relu'),
            layers.Dense(self.vocab_size, activation='softmax')
        ])

        self.model.compile(
            loss='categorical_crossentropy',
            optimizer='adam',
            metrics=['accuracy']
        )

        # Пытаемся построить модель
        try:
            dummy_input = np.zeros((1, seq_length), dtype=int)
            _ = self.model.predict(dummy_input, verbose=0)
        except:
            pass

    def train(self, epochs=10, batch_size=16):
        print("\nОбучение модели...")
        self.model.fit(self.X, self.y, epochs=epochs, batch_size=batch_size, verbose=1)

    def generate(self, seed_text, length=20, temperature=1.0):
        # Преобразование seed в индексы
        seed_words = seed_text.lower().split()
        seed_indices = []

        for word in seed_words:
            if word in self.word_to_idx:
                seed_indices.append(self.word_to_idx[word])
            else:
                # Замена неизвестных слов
                seed_indices.append(random.randint(0, self.vocab_size - 1))

        # Дополнение до нужной длины
        if len(seed_indices) < self.seq_length:
            padding = [0] * (self.seq_length - len(seed_indices))
            seed_indices = padding + seed_indices
        elif len(seed_indices) > self.seq_length:
            seed_indices = seed_indices[-self.seq_length:]

        # Генерация
        generated = seed_indices.copy()

        for _ in range(length):
            x = np.array(generated[-self.seq_length:]).reshape(1, self.seq_length)
            preds = self.model.predict(x, verbose=0)[0]

            if temperature == 0:
                next_idx = np.argmax(preds)
            else:
                preds = np.log(preds + 1e-8) / temperature
                exp_preds = np.exp(preds)
                preds = exp_preds / np.sum(exp_preds)
                next_idx = np.random.choice(len(preds), p=preds)

            generated.append(next_idx)

        # Преобразование обратно в слова
        result = ' '.join([self.idx_to_word.get(idx, '?') for idx in generated])

        return result


def main():
    # Создаем и обучаем генератор
    generator = WordGenerator('training_text.txt', seq_length=2)

    # Показываем summary модели
    print("\nАрхитектура модели:")
    generator.model.summary()

    # Обучаем
    generator.train(epochs=15, batch_size=8)

    # Генерируем текст
    print("\nГенерация текста:")

    seeds = ["уже на", "только несколько", "чувство удовольствия"]

    with open('result.txt', 'w', encoding='utf-8') as f:
        for seed in seeds:
            print(f"\nSeed: '{seed}'")
            f.write(f"Seed: '{seed}'\n")
            for temp in [0.3, 0.7, 1.0]:
                result = generator.generate(seed, length=15, temperature=temp)
                print(f"  t={temp}: {result}")
                f.write(f"  t={temp}: {result}\n")





if __name__ == "__main__":
    main()
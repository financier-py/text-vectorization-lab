# NLP News Classification Lab

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-orange)

Это проект по сравнению различных методов векторизации текста на датасете AG News.

## 🚀 Основные этапы:

- **Preprocessing:** Очистка текста, удаление стоп-слов и лемматизация (NLTK).
- **Baselines:** Методы BoW и TF-IDF + Logistic Regression.
- **Embeddings:** Обучение модели Word2Vec (Gensim) и визуализация при помощи UMAP.
- **Deep Learning:** MLP на PyTorch для классификации на основе эмбеддингов.

## 📊 Результаты:

| Метод | Accuracy |
| :--- | :--- |
| TF-IDF (1,2-grams) | 92% |
| BoW | 90% |
| Word2Vec + MLP | 90% |

Однако может появиться вопрос, почему **BoW** и **TF-IDF** дали настолько хорошие результаты. Полагаю, есть несколько причин:

- В датасете AG News достаточно специфичная лексика. Разные категории имеют очень характерные слова-маркеры. То есть если есть, к примеру, если есть слово `olympic`, модель уже понимает, что это относится к спорту.
- У BoW и IF-IDF размерность пространства признаков составила 10000. А у Word2Vec только 128. Конечно, информации у Word2Vec будет сильно меньше. 
- Текста были достаточно короткие.

## 🔎 Data Exploration

Весь анализ данных находится именно в `EDA.ipynb`. Как раз-таки там можно проследить весь последовательный путь очистки, векторизации, построения моделек.

## 📌 TODO

1. Я добавил бы усреднее векторов Word2Vec с учетом их весов из TF-IDF.
2. Подобрал бы оптимальные гиперпараметры при помощи Optuna.
3. Добавил бы трансформеры.

## 🛠 Запуск

Я использую `uv`. При желании можно и pip.

```bash
uv sync
uv run train.py
```

## Прикольные картиночки

[![image](https://s3.firstvds.ru/fotohosting/2026/04/11/image6f27f1a2395d3c15.png)](https://fotohosting.pro/i/image.7POznz)

[![image](https://s3.firstvds.ru/fotohosting/2026/04/11/image58325d471d10899a.png)](https://fotohosting.pro/i/image.7POzsN)

[![image](https://s3.firstvds.ru/fotohosting/2026/04/11/image08b4a1d8b190c62c.png)](https://fotohosting.pro/i/image.7POUXG)
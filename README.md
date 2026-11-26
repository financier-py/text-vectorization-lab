# NLP News Classification Lab

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-orange)

Это проект по сравнению различных методов векторизации текста на датасете AG News.

## Основные этапы

- **Preprocessing:** Очистка текста, удаление стоп-слов и лемматизация (NLTK).
- **Baselines:** Методы BoW и TF-IDF + Logistic Regression.
- **Embeddings:** Обучение модели Word2Vec (Gensim) и визуализация при помощи UMAP.
- **Deep Learning:** MLP на PyTorch для классификации на основе эмбеддингов.

## Результаты

| Метод | Accuracy |
| :--- | :--- |
| TF-IDF (1,2-grams) | 92% |
| BoW | 90% |
| Word2Vec + MLP | 90% |

Однако может появиться вопрос, почему **BoW** и **TF-IDF** дали настолько хорошие результаты. Полагаю, есть несколько причин:

- В датасете AG News достаточно специфичная лексика. Разные категории имеют очень характерные слова-маркеры. То есть, к примеру, если есть слово `olympic`, модель уже понимает, что это относится к спорту.
- У BoW и TF-IDF размерность пространства признаков составила 10 000. А у Word2Vec - только 128. Конечно, информации у Word2Vec будет сильно меньше.
- Тексты были достаточно короткие.

## Data Exploration

Весь анализ данных находится именно в `EDA.ipynb`. Как раз-таки там можно проследить весь последовательный путь очистки, векторизации, построения моделек.

## TODO

1. Я добавил бы усреднение векторов Word2Vec с учетом их весов из TF-IDF.
2. Подобрал бы оптимальные гиперпараметры при помощи Optuna.
3. Добавил бы трансформеры.

## Запуск

Я использую `uv`. При желании можно и `pip`.

```bash
uv sync
uv run train.py
```

## Прикольные картиночки

![Облако слов: спорт](images/wordcloud-sport.png)

![Облако слов: IT](images/wordcloud-it.png)

![Проекция эмбеддингов UMAP](images/umap.png)

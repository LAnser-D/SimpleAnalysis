import matplotlib
matplotlib.use('Agg')  # Используем бэкенд без окон (сохранение в файлы)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

def clean_series(raw):
    """Оставляет целые числа в диапазоне от −10 000 до 10 000."""
    values = pd.to_numeric(raw, errors='coerce')
    in_range = values[values.between(-10000, 10000)]
    integers = in_range[in_range.mod(1).eq(0)]
    return integers.astype('int64').reset_index(drop=True)


def round_to_hundreds(value):
    """Округление числа до сотен по математическому правилу"""
    return int(math.copysign((abs(value) + 50) // 100 * 100, value))

def main():
    print("=" * 70)
    print("ПРОГРАММА ВЫПОЛНЕНИЯ ИНДИВИДУАЛЬНОГО ЗАДАНИЯ «SimpleAnalysis»")
    print("=" * 70)

    # ========================================================
    # 2.1 ПОЛУЧЕНИЕ ДАННЫХ DATASET (ДАННЫЕ)
    # ========================================================
    print("\n[2.1] ГЕНЕРАЦИЯ ДАННЫХ...")

    # Установка зерна генератора случайных чисел для воспроизводимости
    np.random.seed(42)

    # Генерация 1000 целых чисел в диапазоне от -10000 до 10000
    data_array = np.random.randint(-10000, 10001, size=1000)

    # Формирование объекта Series
    raw_series = pd.Series(data_array, name='Случайные данные')
    series_data = clean_series(raw_series)
    print(f"Удалено некорректных записей: {len(raw_series) - len(series_data)}")
    if len(series_data) < 2:
        raise ValueError("Для выборочного стандартного отклонения нужны хотя бы два числа")

    print("Первые 10 значений сгенерированного ряда:")
    print(series_data.head(10))
    print(f"Количество элементов: {len(series_data)}")
    print(f"Тип данных: {series_data.dtype}")

    # ========================================================
    # 2.2 РАСЧЕТ СТАНДАРТНЫХ ЧИСЛОВЫХ ХАРАКТЕРИСТИК
    # ========================================================
    print("\n[2.2] РАСЧЕТ СТАТИСТИЧЕСКИХ ХАРАКТЕРИСТИК...")

    min_value = series_data.min()           # Минимальное значение
    unique_count = series_data.nunique()    # Количество уникальных значений
    max_value = series_data.max()           # Максимальное значение
    sum_value = series_data.sum()           # Сумма значений
    std_value = np.std(series_data.values, ddof=1)  # Среднеквадратическое отклонение

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ КОЛИЧЕСТВЕННОГО АНАЛИЗА")
    print("=" * 60)
    print(f"1. Минимальное значение:                       {min_value}")
    print(f"2. Количество различных значений: {unique_count}")
    print(f"3. Максимальное значение:                      {max_value}")
    print(f"4. Сумма всех элементов:                       {sum_value}")
    print(f"5. Среднеквадратическое отклонение:            {std_value:.2f}")
    print("=" * 60)

    # Дополнительная статистика
    print(f"\nДополнительные сведения:")
    print(f"Среднее арифметическое значение:               {series_data.mean():.2f}")
    print(f"Размах вариации (max - min):                   {max_value - min_value}")

    # ========================================================
    # 3.1 ВИЗУАЛИЗАЦИЯ (ЛИНЕЙНЫЙ ГРАФИК + ГИСТОГРАММА)
    # ========================================================
    print("\n[3.1] ПОСТРОЕНИЕ ЛИНЕЙНОГО ГРАФИКА И ГИСТОГРАММЫ...")

    # Функция округления до сотен по математическому правилу
    # Создание фигуры с двумя подграфиками
    plt.figure(figsize=(14, 6))

    # ---- Линейный график (первые 100 значений) ----
    plt.subplot(1, 2, 1)
    plt.plot(series_data.head(100).index, series_data.head(100).values,
             marker='o', linestyle='-', markersize=3, linewidth=1, color='blue')
    plt.title('Линейный график первых 100 значений', fontsize=12, fontweight='bold')
    plt.xlabel('Индекс элемента', fontsize=10)
    plt.ylabel('Числовое значение', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axhline(y=0, color='red', linestyle='-', linewidth=0.5, alpha=0.5)

    # ---- Гистограмма (с округлением до сотен) ----
    plt.subplot(1, 2, 2)
    rounded_data = series_data.apply(round_to_hundreds)
    plt.hist(rounded_data, bins=30, edgecolor='black', alpha=0.7, color='green')
    plt.title('Гистограмма распределения значений\n(округление до сотен)', fontsize=12, fontweight='bold')
    plt.xlabel('Диапазоны (округленные значения)', fontsize=10)
    plt.ylabel('Частота встречаемости', fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()

    # Сохранение графика в файл
    plt.savefig('graphics_p_3_1.png', dpi=150)
    plt.close()
    print("График сохранен в файл: graphics_p_3_1.png")

    # Вывод статистики по округленным данным
    print(f"\nСтатистика после округления до сотен:")
    print(f"Уникальных округленных значений: {rounded_data.nunique()}")
    print(f"Диапазон округленных значений: от {rounded_data.min()} до {rounded_data.max()}")

    # ========================================================
    # 3.2 ФОРМИРОВАНИЕ DATAFRAME И ДОБАВЛЕНИЕ СТОЛБЦОВ
    # ========================================================
    print("\n[3.2] ФОРМИРОВАНИЕ DATAFRAME И ДОБАВЛЕНИЕ СТОЛБЦОВ...")

    # Создание DataFrame на основе исходного Series
    df = pd.DataFrame({
        'Исходные данные': series_data
    })

    # Добавление столбца с сортировкой по возрастанию
    df['Сортировка по возрастанию'] = df['Исходные данные'].sort_values().values

    # Добавление столбца с сортировкой по убыванию
    df['Сортировка по убыванию'] = df['Исходные данные'].sort_values(ascending=False).values

    # Вывод первых 10 строк
    print("\nПервые 10 строк сформированного DataFrame:")
    print(df.head(10))

    # Вывод информации о DataFrame
    print(f"\nИнформация о DataFrame:")
    print(f"Размер: {df.shape[0]} строк x {df.shape[1]} столбцов")
    print(f"Столбцы: {list(df.columns)}")

    # ========================================================
    # 3.3 ВИЗУАЛИЗАЦИЯ (ГРАФИКИ ОТСОРТИРОВАННЫХ ДАННЫХ)
    # ========================================================
    print("\n[3.3] ПОСТРОЕНИЕ ГРАФИКОВ ОТСОРТИРОВАННЫХ ДАННЫХ...")

    # Создание фигуры
    plt.figure(figsize=(12, 6))

    # Построение графика для отсортированных по возрастанию значений
    plt.plot(df['Сортировка по возрастанию'].values,
             label='Сортировка по возрастанию',
             color='green', linewidth=1.5, alpha=0.8)

    # Построение графика для отсортированных по убыванию значений
    plt.plot(df['Сортировка по убыванию'].values,
             label='Сортировка по убыванию',
             color='red', linewidth=1.5, alpha=0.8)

    # Настройка оформления
    plt.title('Линейные графики отсортированных данных', fontsize=14, fontweight='bold')
    plt.xlabel('Индекс в отсортированном списке', fontsize=12)
    plt.ylabel('Числовое значение', fontsize=12)
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)

    # Добавление аннотации с информацией о данных
    plt.text(0.02, 0.95, f'Min = {min_value}, Max = {max_value}',
             transform=plt.gca().transAxes, fontsize=9,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Сохранение графика в файл
    plt.savefig('graphics_p_3_3.png', dpi=150)
    plt.close()
    print("График сохранен в файл: graphics_p_3_3.png")

    # ========================================================
    # ЗАВЕРШЕНИЕ ПРОГРАММЫ
    # ========================================================
    print("\n" + "=" * 70)
    print("ВЫПОЛНЕНИЕ ПРОГРАММЫ УСПЕШНО ЗАВЕРШЕНО!")
    print("=" * 70)
    print("\nСОЗДАННЫЕ ФАЙЛЫ:")
    print("  - graphics_p_3_1.png (линейный график + гистограмма)")
    print("  - graphics_p_3_3.png (графики отсортированных данных)")
    print("\nРезультаты расчетов представлены выше в консоли.")
    print("=" * 70)

if __name__ == "__main__":
    main()

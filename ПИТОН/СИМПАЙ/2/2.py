import numpy as np
import matplotlib.pyplot as plt

def solve_system_and_plot(filename):
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Ошибка: Файл '{filename}' не найден в текущей директории.")
        return

    lines = [line.strip() for line in lines if line.strip()]

    if not lines:
        print("Ошибка: Файл пуст!")
        return

    N = int(lines[0])
    
    A = []
    for i in range(1, N + 1):
        row = [float(x) for x in lines[i].split()]
        A.append(row)
    A = np.array(A)
    
    b = np.array([float(x) for x in lines[N + 1].split()])

    if A.shape != (N, N) or b.shape[0] != N:
        print("Ошибка: Размерность матрицы или вектора не совпадает с указанной N!")
        return

    try:
        x = np.linalg.solve(A, b)
        print("Вектор неизвестных x:")
        for i, val in enumerate(x):
            print(f"x[{i}] = {val:.4f}")
    except np.linalg.LinAlgError:
        print("Ошибка: Матрица вырождена (определитель равен 0), решений нет или бесконечно много.")
        return

    plt.figure(figsize=(8, 5))
    
    indices = np.arange(N)
    
    bars = plt.bar(indices, x, color='tab:blue', edgecolor='black', width=0.6)
    
    plt.title(f'Решение системы из файла {filename}')
    plt.xlabel('Индекс i')
    plt.ylabel('Значение x[i]')
    plt.xticks(indices)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        yval = bar.get_height()
        va = 'bottom' if yval >= 0 else 'top'
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.2f}', 
                 ha='center', va=va, fontsize=10)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    solve_system_and_plot('large.txt')

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Значения, полученные из предыдущего фита U_H(B) для каждого тока
# (из лога вашей программы)
I_mA = np.array([0.14, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
alpha_mV_T = np.array([-0.0592, -0.0897, -0.1349, -0.1775, -0.2207, 
                       -0.2665, -0.3132, -0.3562, -0.4042, -0.4467])
alpha_err = np.array([0.0005, 0.0012, 0.0018, 0.0026, 0.0027, 
                      0.0036, 0.0040, 0.0047, 0.0050, 0.0056])

# Исключаем выброс 0.14 мА для аппроксимации
mask = I_mA >= 0.20
I_fit = I_mA[mask]
alpha_fit = alpha_mV_T[mask]

# Линейная аппроксимация (свободный член b должен быть близок к 0)
slope, intercept, r, p, se = linregress(I_fit, alpha_fit)

# Расчет R_H из наклона (a = 1.5 мм = 1.5e-3 м)
a = 1.5e-3
# slope имеет размерность мВ/(Тл*мА) -> переводим в В/(Тл*А) = мВ/(Тл*мА)
R_H_alpha = slope * a * 1e-3 # результат в м^3/Кл

print(f"Наклон прямой alpha(I): {slope:.4f} мВ/(Тл*мА)")
print(f"Свободный член: {intercept:.4f} мВ/Тл")
print(f"R_H из наклона: {R_H_alpha:.4e} м^3/Кл")

# Построение
fig, ax = plt.subplots(figsize=(8, 5.5))

# Точки
ax.errorbar(I_mA[mask], alpha_mV_T[mask], yerr=alpha_err[mask], 
            fmt='o', color='C0', capsize=4, label='Использовано в фите', zorder=3)
ax.errorbar(I_mA[~mask], alpha_mV_T[~mask], yerr=alpha_err[~mask], 
            fmt='s', color='C3', capsize=4, label='Выброс (0.14 мА)', zorder=3)

# Прямая
x_fit = np.linspace(0, 1.1, 100)
ax.plot(x_fit, slope * x_fit + intercept, 'k--', lw=1.5, 
        label=f'Аппроксимация: y = {slope:.3f}x + {intercept:.3f}')

ax.axhline(0, color='gray', lw=0.8, ls='-')
ax.axvline(0, color='gray', lw=0.8, ls='-')

ax.set_xlabel('Ток через образец $I$, мА')
ax.set_ylabel('Наклон $\\alpha = dU_H/dB$, мВ/Тл')
ax.set_title('Зависимость наклона ВАХ Холла от тока через образец')
ax.legend(loc='lower left')
ax.set_xlim(0, 1.1)
fig.tight_layout()
fig.savefig('alpha_vs_I.png', dpi=150)
plt.close(fig)

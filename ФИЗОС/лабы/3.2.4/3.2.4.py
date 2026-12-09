import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.grid': True,
    'grid.alpha': 0.4,
})

L = 100e-3
pi = np.pi

print("="*70)
print("ОБРАБОТКА ДАННЫХ ДЛЯ ЛАБОРАТОРНОЙ РАБОТЫ 3.2.4")
print("="*70)

# ============================================================
# 2.2 Зависимость периода от емкости
# ============================================================
T0_mks = 71.2
C_vals_uF = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009])
T_vals_mks = np.array([94.8, 114.0, 130.0, 145.0, 158.0, 170.0, 180.0, 190.0, 200.0])

d_T = 0.5 # мкс
d_C = 0.0001 # мкФ

T_s = T_vals_mks * 1e-6
C_F = C_vals_uF * 1e-6
T2 = T_s**2

slope, intercept, r, p, se = linregress(C_F, T2)
C0_F = intercept / (4 * pi**2 * L)
L_exp = slope / (4 * pi**2)
T0_theor = 2 * pi * np.sqrt(L * C0_F) * 1e6

print("\n--- 2.2 Период свободных колебаний ---")
print(f"  Угловой коэффициент (slope): {slope:.3e} с^2/Ф")
print(f"  Свободный член (intercept):  {intercept:.3e} с^2")
print(f"  Собственная ёмкость C0 = {C0_F*1e9:.2f} нФ")
print(f"  Экспериментальная L = {L_exp*1e3:.2f} мГн")
print(f"  Расчетный T0 = {T0_theor:.2f} мкс (измеренный T0 = {T0_mks} мкс)")

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.errorbar(C_vals_uF, T_vals_mks, xerr=d_C, yerr=d_T, fmt='o', capsize=4, label='Эксперимент')
x_fit = np.linspace(0, C_vals_uF.max()*1.1, 100)
y_fit = 2*pi*np.sqrt(L*(x_fit*1e-6 + C0_F))*1e6
ax.plot(x_fit, y_fit, 'r-', label=f'Теория: $T = 2\\pi\\sqrt{{L(C+C_0)}}$')
ax.axhline(T0_mks, color='gray', ls='--', alpha=0.5, label=f'$T_0 = {T0_mks}$ мкс')
ax.set_xlabel('$C$, мкФ')
ax.set_ylabel('$T$, мкс')
ax.set_title('Зависимость периода от емкости')
ax.legend()
fig.tight_layout()
fig.savefig('plot_3_2_4_T_C.png', dpi=150)
plt.close(fig)

# ============================================================
# 2.3 Логарифмический декремент от сопротивления
# ============================================================
R_all = np.array([410, 820, 1230, 1630, 2040, 600, 1400])
Um_all = np.array([592, 472, 364, 286, 220, 530, 324]) # мВ
Umn_all = np.array([184, 100, 120, 66, 36, 100, 100]) # мВ
n_all = np.array([3, 2, 1, 1, 1, 3, 1]) 

Theta_all = (1/n_all) * np.log(Um_all / Umn_all)
d_Theta_all = (1/n_all) * np.sqrt((1.0/Um_all)**2 + (1.0/Umn_all)**2)

# Сортировка
sort_idx = np.argsort(R_all)
R = R_all[sort_idx]
Theta = Theta_all[sort_idx]
d_Theta = d_Theta_all[sort_idx]

print("\n--- 2.3 Логарифмический декремент ---")
print(f"{'R, Ом':>6} | {'Um, мВ':>8} | {'Um+n, мВ':>8} | {'n':>2} | {'Theta':>8} | {'d_Theta':>8}")
print("-" * 70)
for i in range(len(R)):
    idx = sort_idx[i]
    print(f"{R[i]:6.0f} | {Um_all[idx]:8.0f} | {Umn_all[idx]:8.0f} | {n_all[idx]:2.0f} | {Theta[i]:8.3f} | {d_Theta[i]:8.3f}")

coef, cov = np.polyfit(R, Theta, 1, w=1/d_Theta, cov=True)
slope_t, intercept_t = coef
d_slope_t = np.sqrt(cov[0,0])
d_intercept_t = np.sqrt(cov[1,1])

print("-" * 70)
print(f"Аппроксимация: Theta(R) = ({slope_t:.3e} ± {d_slope_t:.1e})*R + ({intercept_t:.3e} ± {d_intercept_t:.1e})")

# Теоретическое критическое сопротивление (при C* = 6 нФ)
C_star = 6e-9
R_cr_theor = 2 * np.sqrt(L / C_star)
R_cr_exp = 2660

print(f"Критическое сопротивление (теория при C*=6 нФ): {R_cr_theor:.0f} Ом")
print(f"Критическое сопротивление (эксперимент): {R_cr_exp} Ом")

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.errorbar(R, Theta, xerr=10, yerr=d_Theta, fmt='o', capsize=4, label='Эксперимент')
x_fit = np.linspace(300, 2100, 100)
ax.plot(x_fit, slope_t * x_fit + intercept_t, 'r-', label='Аппроксимация')
ax.set_xlabel('$R$, Ом')
ax.set_ylabel('$\\Theta$')
ax.set_title('Зависимость логарифмического декремента от сопротивления')
ax.legend()
fig.tight_layout()
fig.savefig('plot_3_2_4_Theta_R.png', dpi=150)
plt.close(fig)

# ============================================================
# 2.5 АЧХ и ФЧХ
# ============================================================
freq_R1 = np.array([5.25, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.1])
Uc_R1 = np.array([3.52, 4.42, 6.12, 8.2, 8.96, 7.72, 6.14, 5.06, 4.22, 3.7, 3.56]) / 2 / 1000
dx_R1 = np.array([77.6, 72, 62.4, 49.6, 34, 21.6, 14.8, 10.4, 8, 5.6, 5.2])

freq_R2 = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
Uc_R2 = np.array([970, 1680, 2290, 2210, 1950, 1760, 1600, 1530, 1470, 1400, 3320]) / 2 / 1000
dx_R2 = np.array([78, 51, 28, 15.2, 7.2, 3.6, 2.2, 1.4, 0.8, 0.6, 0.6])

freq_R3 = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
Uc_R3 = np.array([376, 620, 840, 960, 1000, 960, 908, 860, 870, 810, 760]) / 2 / 1000
dx_R3 = np.array([108, 61.6, 36.4, 21.2, 11.8, 6.6, 4.2, 2.8, 2, 1.2, 1])

print("\n--- 2.5 Резонансные кривые ---")
print(f"R1=410 Ом:  рез. частота = {freq_R1[np.argmax(Uc_R1)]} кГц, макс Uc = {np.max(Uc_R1):.3f} В")
print(f"R2=2040 Ом: рез. частота = {freq_R2[np.argmax(Uc_R2)]} кГц, макс Uc = {np.max(Uc_R2):.3f} В")
print(f"R3=3410 Ом: рез. частота = {freq_R3[np.argmax(Uc_R3)]} кГц, макс Uc = {np.max(Uc_R3):.3f} В")

d_Uc = 0.05
d_freq = 0.05
d_phi_R1 = 2*pi*freq_R1*1e3 * 0.1e-6
d_phi_R2 = 2*pi*freq_R2*1e3 * 0.1e-6
d_phi_R3 = 2*pi*freq_R3*1e3 * 0.1e-6

phi_R1 = 2 * pi * freq_R1 * 1e3 * dx_R1 * 1e-6
phi_R2 = 2 * pi * freq_R2 * 1e3 * dx_R2 * 1e-6
phi_R3 = 2 * pi * freq_R3 * 1e3 * dx_R3 * 1e-6

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.errorbar(freq_R1, Uc_R1, xerr=d_freq, yerr=d_Uc, fmt='o-', capsize=4, label='$R_1 = 410$ Ом')
ax.errorbar(freq_R2, Uc_R2, xerr=d_freq, yerr=d_Uc, fmt='s-', capsize=4, label='$R_2 = 2040$ Ом')
ax.errorbar(freq_R3, Uc_R3, xerr=d_freq, yerr=d_Uc, fmt='^-', capsize=4, label='$R_3 = 3410$ Ом')
ax.set_xlabel('$\\nu$, кГц')
ax.set_ylabel('$U_C$, В')
ax.set_title('Амплитудно-частотные характеристики')
ax.legend()
fig.tight_layout()
fig.savefig('plot_3_2_4_AFC.png', dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.errorbar(freq_R1, phi_R1, xerr=d_freq, yerr=d_phi_R1, fmt='o-', capsize=4, label='$R_1 = 410$ Ом')
ax.errorbar(freq_R2, phi_R2, xerr=d_freq, yerr=d_phi_R2, fmt='s-', capsize=4, label='$R_2 = 2040$ Ом')
ax.errorbar(freq_R3, phi_R3, xerr=d_freq, yerr=d_phi_R3, fmt='^-', capsize=4, label='$R_3 = 3410$ Ом')
ax.set_xlabel('$\\nu$, кГц')
ax.set_ylabel('$\\Delta\\varphi$, рад')
ax.set_title('Фазово-частотные характеристики')
ax.legend()
fig.tight_layout()
fig.savefig('plot_3_2_4_PFC.png', dpi=150)
plt.close(fig)

# ============================================================
# 2.6 Процессы установления и затухания
# ============================================================
print("\n--- 2.6 Процессы установления и затухания ---")

# R1 = 410 Ом
U0_1 = 3.2
k_1 = np.array([2, 1, 7])
kn_1 = np.array([4, 3, 9])
Uk_1 = np.array([1.58, 0.38, 3.02])
Ukn_1 = np.array([2.92, 2.48, 2.8])
Theta_rise_1 = (1/(kn_1 - k_1)) * np.log((U0_1 - Uk_1) / (U0_1 - Ukn_1))

Um_1 = np.array([2.38, 1.06, 0.5])
Umn_1 = np.array([1.6, 0.72, 0.32])
n_fall_1 = np.array([1, 1, 1])
Theta_fall_1 = (1/n_fall_1) * np.log(Um_1 / Umn_1)

print(f"R1 = {R[0]} Ом (расчет для 410 Ом):")
print(f"  Рост:    Theta = {np.mean(Theta_rise_1):.3f} (отдельные: {Theta_rise_1.round(3)})")
print(f"  Падение: Theta = {np.mean(Theta_fall_1):.3f} (отдельные: {Theta_fall_1.round(3)})")

# R2 = 2040 Ом
U0_2 = 1.2
k_2 = np.array([1, 2, 1])
kn_2 = np.array([2, 3, 3])
Uk_2 = np.array([0.38, 1.01, 0.38])
Ukn_2 = np.array([1.01, 1.14, 1.14])
Theta_rise_2 = (1/(kn_2 - k_2)) * np.log((U0_2 - Uk_2) / (U0_2 - Ukn_2))

Um_2 = np.array([0.864, 0.864, 0.14])
Umn_2 = np.array([0.14, 0.028, 0.028])
n_fall_2 = np.array([1, 2, 1])
Theta_fall_2 = (1/n_fall_2) * np.log(Um_2 / Umn_2)

print(f"R2 = {R[-1]} Ом (расчет для 2040 Ом):")
print(f"  Рост:    Theta = {np.mean(Theta_rise_2):.3f} (отдельные: {Theta_rise_2.round(3)})")
print(f"  Падение: Theta = {np.mean(Theta_fall_2):.3f} (отдельные: {Theta_fall_2.round(3)})")

print("\n" + "="*70)
print("ГРАФИКИ СОХРАНЕНЫ В ПАПКЕ С ПРОГРАММОЙ")
print("="*70)

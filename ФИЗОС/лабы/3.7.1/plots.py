import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import warnings

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.grid': True,
    'grid.alpha': 0.4,
})

# ============================================================
# Параметры установки
# ============================================================
a = 22.5e-3
h = 1.5e-3
mu0 = 4 * np.pi * 1e-7

dU = 1e-3
dI = 0.1e-3
dnu = 1.0
dx_osc = 0.2
dL = 0.05

sigma_table = 5e7
sigma_est = 5e7

print("="*72)
print("ОБРАБОТКА ПО МЕТОДИЧКЕ 3.7.1 (СКИН-ЭФФЕКТ)")
print("="*72)

# ============================================================
# П.1
# ============================================================
nu_h = 1.0 / (np.pi * h**2 * sigma_est * mu0)
print(f"\n[П.1] ν_h = {nu_h:.1f} Гц ≈ {nu_h/1e3:.2f} кГц")

# ============================================================
# ДАННЫЕ
# ============================================================
freq_low = np.array([22.5, 23, 33, 43, 53, 63, 73, 83, 93, 103, 113])
I_low = np.array([452.5, 451.63, 447.85, 442.9, 436.91, 430.34, 423.53,
                  416.63, 409.86, 403.31, 397.05]) * 1e-3
U_low = np.array([0.1471, 0.1499, 0.211, 0.2684, 0.3212, 0.369, 0.4121,
                  0.4506, 0.4846, 0.5146, 0.541])
xi_low  = U_low / (freq_low * I_low)
dxi_low = xi_low * np.sqrt((dU/U_low)**2 + (dI/I_low)**2 + (dnu/freq_low)**2)

freq_mid = np.array([113, 129, 145, 161, 177, 193, 209, 225, 315, 405,
                     495, 585, 675, 765, 855, 945, 1035])
I_mid = np.array([393.91, 384.56, 376.32, 368.95, 362.53, 356.82, 351.77,
                  347.31, 329.73, 318.67, 310.45, 303.21, 296.49, 289.94,
                  284.03, 277.29, 270.54]) * 1e-3
U_mid = np.array([0.5384, 0.574, 0.6031, 0.6264, 0.6452, 0.6607, 0.6734,
                  0.6837, 0.7149, 0.7236, 0.7221, 0.7151, 0.7053, 0.6945,
                  0.6814, 0.6672, 0.6523])
x0_mid = np.array([4.4, 3.9, 3.4, 3.1, 2.8, 2.6, 2.4, 2.2, 3.2, 2.5, 2.0,
                   1.7, 1.5, 3.3, 2.9, 5.3, 4.8])
x_mid  = np.array([3.0, 2.7, 2.5, 2.3, 2.2, 2.0, 1.9, 1.8, 2.7, 2.2, 1.9,
                   1.6, 1.4, 3.2, 2.8, 5.1, 4.7])
xi_mid  = U_mid / (freq_mid * I_mid)
dxi_mid = xi_mid * np.sqrt((dU/U_mid)**2 + (dI/I_mid)**2 + (dnu/freq_mid)**2)
delta_phi_mid = (x_mid / x0_mid) * np.pi
psi_mid       = delta_phi_mid - np.pi/2
tg_psi_mid    = np.tan(psi_mid)
d_phi_mid = (np.pi / x0_mid) * np.sqrt(dx_osc**2 + (x_mid/x0_mid * dx_osc)**2)
d_tg_mid  = d_phi_mid / np.cos(psi_mid)**2

freq_sweep = np.array([1373, 1677, 2047, 2500, 3052, 3727, 4551, 5557,
                       6785, 8285, 10116, 12351, 15081, 18414, 22484, 27453])
I_sweep = np.array([245.67, 224.56, 201.38, 177.15, 153.19, 130.55, 109.89,
                    91.57, 75.64, 62.02, 50.25, 39.698, 30.971, 23.117,
                    15.873, 8.847]) * 1e-3
U_sweep = np.array([0.5945, 0.543, 0.4857, 0.4251, 0.3646, 0.3068, 0.2536,
                    0.2059, 0.164, 0.1279, 0.0971, 0.0708, 0.0502, 0.034,
                    0.0239, 0.0131])
x0_sweep = np.array([3.6, 5.9, 4.8, 4.0, 3.2, 2.7, 2.2, 4.4, 3.6, 3.0, 2.5,
                     4.0, 3.3, 2.7, 2.2, 3.5])
x_sweep  = np.array([3.7, 6.1, 5.1, 4.3, 3.6, 3.1, 2.6, 5.4, 4.7, 4.0, 3.5,
                     5.9, 5.1, 4.5, 4.0, 4.0])
delta_phi_sweep = (x_sweep / x0_sweep) * np.pi
psi_sweep       = delta_phi_sweep - np.pi/2
d_phi_sweep = (np.pi / x0_sweep) * np.sqrt(dx_osc**2 + (x_sweep/x0_sweep * dx_osc)**2)

freq_L = np.array([40, 50, 60, 75, 100, 120, 150, 200, 250, 300, 400, 500,
                   600, 800, 1000, 1500, 2000, 2500, 3000])
L_L = np.array([10.337, 10.163, 9.9219, 9.5223, 8.7916, 8.2242, 7.4176,
                6.2853, 5.4682, 4.8817, 4.1563, 3.7575, 3.5194, 3.2655,
                3.1285, 3.0107, 2.9656, 2.9472, 2.9376])
Lmax = 10.337
Lmin = 2.9326

# ============================================================
# П.7
# ============================================================
nu_p7_cut = 0.2 * nu_h
all_freq = np.concatenate([freq_low, freq_mid])
all_xi   = np.concatenate([xi_low, xi_mid])
all_dxi  = np.concatenate([dxi_low, dxi_mid])
mask7 = all_freq <= nu_p7_cut
f_p7   = all_freq[mask7]
xi_p7  = all_xi[mask7]
dxi_p7 = all_dxi[mask7]
x_p7   = f_p7**2
dx_p7  = 2 * f_p7 * dnu
y_p7   = 1.0 / xi_p7**2
dy_p7  = 2 * dxi_p7 / xi_p7**3

K1, b, r1, _, dK1 = linregress(x_p7, y_p7)

if b > 0 and K1 > 0:
    xi0     = 1.0 / np.sqrt(b)
    sigma1  = np.sqrt(K1 / b) / (np.pi * a * h * mu0)
    db = np.sqrt(
        np.sum((y_p7 - (K1*x_p7 + b))**2) / (len(x_p7) - 2)
        * np.sum(x_p7**2) / (len(x_p7) * np.sum((x_p7 - np.mean(x_p7))**2))
    )
    d_xi0   = 0.5 * xi0 * db / b
    dsigma1 = sigma1 * 0.5 * np.sqrt((dK1/K1)**2 + (db/b)**2)
else:
    xi0 = sigma1 = dsigma1 = d_xi0 = db = np.nan
    warnings.warn("П.7: b или K₁ не положительны")

print(f"\n[П.7] σ₁ = ({sigma1:.2e} ± {dsigma1:.2e}) См/м, N = {len(x_p7)}")

# ============================================================
# П.8
# ============================================================
mask8 = freq_mid <= 0.2 * nu_h
f_p8  = freq_mid[mask8]
tg_p8 = tg_psi_mid[mask8]
dtg_p8 = d_tg_mid[mask8]

k2, _, r2, _, dk2 = linregress(f_p8, tg_p8)
sigma2  = k2 / (np.pi * a * h * mu0)
dsigma2 = sigma2 * (dk2 / k2)

print(f"[П.8] σ₂ = ({sigma2:.2e} ± {dsigma2:.2e}) См/м, N = {len(f_p8)}")

# ============================================================
# П.9 — исключаем точку на максимальной частоте (27453 Гц)
# ============================================================
mask9_freq = freq_sweep < freq_sweep.max()
freq9   = freq_sweep[mask9_freq]
psi9    = psi_sweep[mask9_freq]
d_phi9  = d_phi_sweep[mask9_freq]

mask9 = freq9 > 5 * nu_h
f_p9     = freq9[mask9]
sq_p9    = np.sqrt(f_p9)
y_p9     = psi9[mask9] - np.pi/4

k3 = np.sum(sq_p9 * y_p9) / np.sum(sq_p9**2)
sigma3  = k3**2 / (h**2 * np.pi * mu0)
if len(f_p9) > 1:
    resid = y_p9 - k3 * sq_p9
    dk3   = np.sqrt(np.sum(resid**2) / (len(y_p9) - 1) / np.sum(sq_p9**2))
    dsigma3 = 2 * sigma3 * dk3 / abs(k3)
else:
    dk3 = dsigma3 = np.nan

print(f"[П.9] σ₃ = ({sigma3:.2e} ± {dsigma3:.2e}) См/м, N = {len(f_p9)}")
print(f"      точки фита: {f_p9}")

# ============================================================
# П.10
# ============================================================
y_L   = (Lmax - L_L) / (L_L - Lmin)
dy_L  = (Lmax - Lmin) / (L_L - Lmin)**2 * dL
x_L   = freq_L**2
dx_L  = 2 * freq_L * dnu

mask10 = freq_L <= 1000
x_p10  = x_L[mask10]
y_p10  = y_L[mask10]

K4, _, r4, _, dK4 = linregress(x_p10, y_p10)
sigma4  = np.sqrt(K4) / (np.pi * a * h * mu0)
dsigma4 = sigma4 * 0.5 * (dK4 / K4)

print(f"[П.10] σ₄ = ({sigma4:.2e} ± {dsigma4:.2e}) См/м, N = {mask10.sum()}")

# ============================================================
# П.11
# ============================================================
print("\n" + "="*72)
print("[П.11] ИТОГОВАЯ ТАБЛИЦА σ:")
print("-"*72)
rows = [
    ("1: 1/ξ² = f(ν²)",       sigma1, dsigma1, "П.7"),
    ("2: tgψ = f(ν)",         sigma2, dsigma2, "П.8"),
    ("3: ψ−π/4 = f(√ν)",      sigma3, dsigma3, "П.9"),
    ("4: L(ν)",               sigma4, dsigma4, "П.10"),
]
for name, s, ds, p in rows:
    if np.isfinite(s) and np.isfinite(ds):
        print(f"  {name:22s} [{p}] σ = ({s:.2e} ± {ds:.2e}) См/м")
    else:
        print(f"  {name:22s} [{p}] — ")
print(f"  {'Табличное':22s}      σ = {sigma_table:.2e} См/м")
print("="*72)

# ============================================================
# П.7: график
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(x_p7, y_p7, xerr=dx_p7, yerr=dy_p7,
            fmt='o', capsize=3, label='эксперимент')
xf = np.linspace(0, x_p7.max()*1.1, 100)
ax.plot(xf, K1*xf + b, 'r-', label='аппроксимация')
ax.set_xlabel(r'$\nu^2$, Гц$^2$')
ax.set_ylabel(r'$1/\xi^2$, (Гц·А/В)$^2$')
ax.set_title(r'П.7: $1/\xi^2(\nu^2)$')
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig('plot_p7.png', dpi=150); plt.close(fig)

# ============================================================
# П.8: график
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(f_p8, tg_p8, xerr=dnu, yerr=dtg_p8,
            fmt='o', capsize=3, label='эксперимент')
xf = np.linspace(0, f_p8.max()*1.1, 100)
ax.plot(xf, k2*xf, 'r-', label='аппроксимация')
ax.set_xlabel(r'$\nu$, Гц')
ax.set_ylabel(r'$\operatorname{tg}\psi$')
ax.set_title(r'П.8: $\operatorname{tg}\psi(\nu)$')
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig('plot_p8.png', dpi=150); plt.close(fig)

# ============================================================
# П.9: график — без точки на максимальной частоте
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
sq_all = np.sqrt(freq9)
ax.errorbar(sq_all, psi9 - np.pi/4,
            xerr=dnu / (2*sq_all), yerr=d_phi9,
            fmt='o', capsize=3, label='эксперимент')
xf = np.linspace(0, sq_all.max()*1.05, 100)
ax.plot(xf, k3*xf, 'r-', label='аппроксимация')
ax.axhline(0, color='gray', lw=0.5)
ax.set_xlabel(r'$\sqrt{\nu}$, $\sqrt{Гц}$')
ax.set_ylabel(r'$\psi-\pi/4$, рад')
ax.set_title(r'П.9: $\psi-\pi/4(\sqrt{\nu})$')
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig('plot_p9.png', dpi=150); plt.close(fig)

# ============================================================
# П.10: график
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(x_L, y_L, xerr=dx_L, yerr=dy_L,
            fmt='o', capsize=3, label='эксперимент')
xf = np.linspace(0, x_L.max()*1.1, 100)
ax.plot(xf, K4*xf, 'r-', label='аппроксимация')
ax.set_xlabel(r'$\nu^2$, Гц$^2$')
ax.set_ylabel(r'$(L_{max}-L)/(L-L_{min})$')
ax.set_title(r'П.10: индуктивность')
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig('plot_p10.png', dpi=150); plt.close(fig)

# ============================================================
# П.12: график
# ============================================================
ratio_low = xi_low / xi0
ratio_mid = xi_mid / xi0
d_ratio_low = ratio_low * np.sqrt((dxi_low/xi_low)**2 + (d_xi0/xi0)**2)
d_ratio_mid = ratio_mid * np.sqrt((dxi_mid/xi_mid)**2 + (d_xi0/xi0)**2)

all_freq_plot   = np.concatenate([freq_low, freq_mid])
all_ratio_plot  = np.concatenate([ratio_low, ratio_mid])
all_dratio_plot = np.concatenate([d_ratio_low, d_ratio_mid])

def theory_ratio(nu, sigma):
    omega = 2*np.pi*nu
    alpha = (1 + 1j) * np.sqrt(omega * sigma * mu0 / 2)
    denom = np.cosh(alpha*h) + 0.5*alpha*a*np.sinh(alpha*h)
    return np.abs(1 / denom)

nu_theory = np.logspace(np.log10(10), np.log10(1500), 500)
ratio_th = theory_ratio(nu_theory, sigma4)

fig, ax = plt.subplots(figsize=(10, 6))
ax.errorbar(all_freq_plot, all_ratio_plot,
            xerr=dnu, yerr=all_dratio_plot,
            fmt='o', color='C0', ms=7, capsize=3, label='эксперимент')
ax.plot(nu_theory, ratio_th, 'k-', lw=1.5,
        label=f'теория ($\\sigma = {sigma4:.2e}$ См/м)')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'$\nu$, Гц')
ax.set_ylabel(r'$|H_1|/|H_0|$')
ax.set_title(r'П.12: коэффициент ослабления поля')
ax.legend(loc='best', fontsize=10)
fig.tight_layout()
fig.savefig('plot_p12.png', dpi=150)
plt.close(fig)

print("\nСохранены: plot_p7.png, plot_p8.png, plot_p9.png, plot_p10.png, plot_p12.png")

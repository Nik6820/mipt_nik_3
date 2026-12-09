import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import scipy.integrate as spi

x = sp.Symbol('x')
y = sp.Function('y')

eq = sp.Eq(y(x).diff(x), -2 * y(x))
sol = sp.dsolve(eq, y(x), ics={y(0): sp.sqrt(2)})
print("Символьное решение SymPy:")
print(sol)

x_vals = np.linspace(0, 10, 200)

f_sympy = sp.lambdify(x, sol.rhs, 'numpy')
y_sympy = f_sympy(x_vals)

def ode_func(x, y): 
    return [-2 * y[0]]

sol_scipy = spi.solve_ivp(ode_func, [0, 10], [np.sqrt(2)], t_eval=x_vals)
y_scipy = sol_scipy.y[0]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

ax1.plot(x_vals, y_sympy, label='SymPy (Символьное)', linewidth=3, alpha=0.7)
ax1.plot(x_vals, y_scipy, '--', label='SciPy (Численное)', color='black')
ax1.set_title('Оба решения на отрезке [0, 10]')
ax1.set_xlabel('x')
ax1.set_ylabel('y(x)')
ax1.legend()
ax1.grid(True)

diff = y_sympy - y_scipy
ax2.plot(x_vals, diff, color='red', label='Разность (SymPy - SciPy)')
ax2.set_title('Разность решений на отрезке [0, 10]')
ax2.set_xlabel('x')
ax2.set_ylabel('Погрешность')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

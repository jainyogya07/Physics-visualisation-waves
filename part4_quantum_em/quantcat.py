import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

plt.style.use('dark_background')

x = np.linspace(-8, 8, 800)
dx = x[1] - x[0]

def gauss(x, x0, sigma):
    return np.exp(-(x - x0)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

fig, ax = plt.subplots(figsize=(10,5))
line_total, = ax.plot(x, np.zeros_like(x), color='cyan', lw=2, label='|Ψ(x)|')
line_left, = ax.plot(x, np.zeros_like(x), color='lime', ls='--', label='Left packet')
line_right, = ax.plot(x, np.zeros_like(x), color='magenta', ls='--', label='Right packet')
ax.legend()
ax.set_title("Schrödinger 'Cat' Superposition Wave (Unimaginable Quantum State)")
ax.set_xlabel("x")
ax.set_ylabel("Amplitude")
ax.set_ylim(-0.3, 1.5)
ax.grid(True, alpha=0.3)

ax_sep = plt.axes([0.35, 0.02, 0.4, 0.03])
slider_sep = Slider(ax_sep, "Separation a", 0.5, 5.5, valinit=3)

ax_phase = plt.axes([0.15, 0.02, 0.15, 0.03])
slider_phase = Slider(ax_phase, "Phase φ", 0, 2*np.pi, valinit=0)

def update(val):
    a = slider_sep.val
    phi = slider_phase.val
    psi_left = gauss(x, -a, 1.2)
    psi_right = gauss(x, a, 1.2)
    psi = (psi_left + np.exp(1j * phi) * psi_right) / np.sqrt(2)
    line_left.set_ydata(psi_left)
    line_right.set_ydata(psi_right)
    line_total.set_ydata(np.abs(psi))
    plt.tight_layout(rect=[0, 0.1, 1, 1])

slider_sep.on_changed(update)
slider_phase.on_changed(update)
update(None)
plt.show()
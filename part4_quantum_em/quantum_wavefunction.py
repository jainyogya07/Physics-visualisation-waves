import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite
import math

from matplotlib.widgets import Slider

plt.style.use('dark_background')

# --- Constants ---
hbar = 1.0
m = 1.0
omega = 1.0
x = np.linspace(-5, 5, 1000)

def psi_ho(x, n):
    alpha = np.sqrt(m * omega / hbar)
    xi = alpha * x
    Hn = hermite(n)(xi)
    norm = (alpha/np.pi)**0.25 / np.sqrt(2**n * math.factorial(n))
    psi = norm * Hn * np.exp(-xi**2/2)
    return psi

# --- Setup Figure ---
fig, ax = plt.subplots(figsize=(10, 6))
plt.subplots_adjust(bottom=0.25)

n_init = 0
psi = psi_ho(x, n_init)

line_real, = ax.plot(x, psi, color='cyan', lw=2, label="Re(ψ)")
line_prob, = ax.plot(x, np.abs(psi)**2, color='lime', lw=2, label="|ψ|²")
fill_prob = ax.fill_between(x, 0, np.abs(psi)**2, color='lime', alpha=0.3)

ax.set_title(f"Harmonic Oscillator State n={n_init}")
ax.set_xlabel("Position x")
ax.set_ylabel("Amplitude / Probability")
ax.set_ylim(-1, 1.5)
ax.legend()
ax.grid(True, alpha=0.3)

# --- Slider ---
ax_n = plt.axes([0.2, 0.1, 0.6, 0.03], facecolor='#333333')
slider_n = Slider(ax_n, 'Quantum Level n', 0, 15, valinit=n_init, valstep=1, color='magenta')

def update(val):
    n = int(slider_n.val)
    psi = psi_ho(x, n)
    
    line_real.set_ydata(psi)
    line_prob.set_ydata(np.abs(psi)**2)
    
    # Update fill
    global fill_prob
    fill_prob.remove()
    fill_prob = ax.fill_between(x, 0, np.abs(psi)**2, color='lime', alpha=0.3)
    
    ax.set_title(f"Harmonic Oscillator State n={n}")
    fig.canvas.draw_idle()

slider_n.on_changed(update)

plt.show()
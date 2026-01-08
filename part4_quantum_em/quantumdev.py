import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.special import hermite
import math

# --- Constants ---
hbar = 1.0
m = 1.0
omega = 1.0
x = np.linspace(-5, 5, 1000)
dx = x[1] - x[0]
dt = 0.05

def psi_ho(x, n, t=0):
    alpha = np.sqrt(m * omega / hbar)
    xi = alpha * x
    Hn = hermite(n)(xi)
    norm = (alpha / np.pi)**0.25 / np.sqrt(2**n * math.factorial(n))
    psi = norm * Hn * np.exp(-xi**2 / 2)
    energy = hbar * omega * (n + 0.5)
    phase = np.exp(-1j * energy * t / hbar)
    return psi * phase

fig, (ax_prob, ax_real, ax_imag) = plt.subplots(3, 1, figsize=(13, 10))
line_prob, = ax_prob.plot(x, np.zeros_like(x), lw=2, color='purple', label='|Ψ|² (superposition)')
ax_prob.set_ylim(0, 1.2)
ax_prob.legend()
ax_prob.grid(True)
ax_prob.set_title("""Quantum Superposition: |a₀ψ₀ + a₁ψ₁|²
More description here if needed.
""") 

line_real, = ax_real.plot(x, np.zeros_like(x), lw=2, color='blue', label='Re Ψ')
ax_real.set_ylim(-1.2, 1.2)
ax_real.legend()
ax_real.set_title('Real part (Re Ψ)')
ax_real.grid(True)

line_imag, = ax_imag.plot(x, np.zeros_like(x), lw=2, color='red', label='Im Ψ')
ax_imag.set_ylim(-1.2, 1.2)
ax_imag.legend()
ax_imag.set_title('Imaginary part (Im Ψ)')
ax_imag.grid(True)

# Sliders for superposition
a0_ax = plt.axes([0.18, 0.03, 0.28, 0.03])
a1_ax = plt.axes([0.6, 0.03, 0.28, 0.03])
phase_ax = plt.axes([0.36, 0.01, 0.28, 0.02])
slider_a0 = Slider(a0_ax, 'a₀ (ψ₀)', 0, 1, valinit=0.8)
slider_a1 = Slider(a1_ax, 'a₁ (ψ₁)', 0, 1, valinit=0.5)
slider_phase = Slider(phase_ax, 'Δϕ', 0, 2*np.pi, valinit=0)

current_time = 0

def update(frame):
    global current_time
    current_time = frame * dt
    a0 = slider_a0.val
    a1 = slider_a1.val
    phase = slider_phase.val

    psi0 = psi_ho(x, 0, current_time)
    psi1 = psi_ho(x, 1, current_time)
    psi_combo = a0 * psi0 + a1 * np.exp(1j * phase) * psi1

    prob_density = np.abs(psi_combo)**2
    line_prob.set_ydata(prob_density)
    line_real.set_ydata(np.real(psi_combo))
    line_imag.set_ydata(np.imag(psi_combo))

    # --- Uncertainty calculations ---
    x_mean = np.sum(x * prob_density) * dx
    x2_mean = np.sum(x**2 * prob_density) * dx
    dx_std = np.sqrt(x2_mean - x_mean**2)

    # Momentum space with FFT
    psi_ft = np.fft.fft(psi_combo)
    k = np.fft.fftfreq(len(x), d=dx) * 2 * np.pi
    p = hbar * k
    p = np.fft.fftshift(p)
    p_density = np.abs(np.fft.fftshift(psi_ft))**2
    p_density /= np.sum(p_density)*(p[1] - p[0])  # normalize
    p_mean = np.sum(p * p_density) * (p[1] - p[0])
    p2_mean = np.sum(p**2 * p_density) * (p[1] - p[0])
    dp_std = np.sqrt(p2_mean - p_mean**2)

    # --- Display in window ---
    heisenberg = dx_std * dp_std
    ax_prob.set_title(f'Superposition |Ψ|² -- Uncertainty: Δx={dx_std:.2f}, Δp={dp_std:.2f}, Δx·Δp={heisenberg:.2f}, H/2={hbar/2:.2f}')
    return line_prob, line_real, line_imag

def slider_update(val):
    update(int(current_time / dt))
    fig.canvas.draw_idle()

slider_a0.on_changed(slider_update)
slider_a1.on_changed(slider_update)
slider_phase.on_changed(slider_update)

import matplotlib.animation as animation
ani = animation.FuncAnimation(fig, update, frames=300, interval=20)
plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()
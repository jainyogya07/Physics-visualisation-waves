import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider
from scipy.special import hermite
import math

plt.style.use('dark_background')

# --- Physics constants ---
hbar = 1.0
m = 1.0
omega = 1.0
MAX_N = 5  # highest state to visualize

# --- Domain ---
x = np.linspace(-5, 5, 1000)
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

fig = plt.figure(figsize=(14, 10))
ax1 = plt.subplot2grid((3, 1), (0, 0))
ax2 = plt.subplot2grid((3, 1), (1, 0))
ax3 = plt.subplot2grid((3, 1), (2, 0))

line_real, = ax1.plot(x, np.zeros_like(x), lw=2, color='cyan', label='Re(ψ)')
ax1.set_ylim(-1.2, 1.2)
ax1.set_title('Real Part of Wavefunction - Re(ψ)')
ax1.legend()
ax1.grid(True)

line_imag, = ax2.plot(x, np.zeros_like(x), lw=2, color='orange', label='Im(ψ)')
ax2.set_ylim(-1.2, 1.2)
ax2.set_title('Imaginary Part of Wavefunction - Im(ψ)')
ax2.legend()
ax2.grid(True)

line_prob, = ax3.plot(x, np.zeros_like(x), lw=2, color='lime', label='|ψ|²')
fill_prob = ax3.fill_between(x, 0, np.zeros_like(x), color='lime', alpha=0.3)
ax3.set_ylim(0, 1.2)
ax3.set_title('Probability Density - |ψ|² (Where particle is likely found)')
ax3.legend()
ax3.grid(True)

# --- Slider for quantum number ---
ax_n = plt.axes([0.13, 0.03, 0.74, 0.03])
slider_n = Slider(ax_n, 'Quantum Number n', 0, MAX_N, valinit=0, valstep=1)

current_time = 0
def update(frame):
    global current_time
    current_time = frame * dt
    n = int(slider_n.val)
    psi = psi_ho(x, n, current_time)
    psi_real = np.real(psi)
    psi_imag = np.imag(psi)
    prob_density = np.abs(psi)**2

    line_real.set_ydata(psi_real)
    line_imag.set_ydata(psi_imag)
    line_prob.set_ydata(prob_density)

    # Remove previous fills before drawing new
    for coll in ax3.collections:
        coll.remove()
    ax3.fill_between(x, 0, prob_density, color='lime', alpha=0.3)

    return line_real, line_imag, line_prob

def on_slider(val):
    update(int(current_time/dt))
    fig.canvas.draw_idle()

slider_n.on_changed(on_slider)
ani = animation.FuncAnimation(fig, update, frames=200, interval=20)
plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()

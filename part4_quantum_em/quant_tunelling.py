import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply
import math

plt.style.use('dark_background')

# --- Physical parameters ---
hbar = 1.0
m = 1.0
L = 10.0  # Domain size
N = 500   # Grid points
x = np.linspace(-L/2, L/2, N)
dx = x[1] - x[0]
dt = 0.01

# Initial wavepacket (Gaussian)
def gaussian_wavepacket(x, x0, k0, sigma):
    """Create a Gaussian wavepacket centered at x0, momentum k0, width sigma"""
    return (1/(sigma*np.sqrt(np.pi)))**0.5 * np.exp(1j*k0*x) * np.exp(-(x-x0)**2/(2*sigma**2))

# Potential barrier
def potential_barrier(x, V0, x_barrier, width):
    """Square potential barrier"""
    V = np.zeros_like(x)
    V[(x > x_barrier - width/2) & (x < x_barrier + width/2)] = V0
    return V

# --- Setup figure ---
fig = plt.figure(figsize=(14, 10))
ax1 = plt.subplot2grid((3, 1), (0, 0))  # Wavefunction
ax2 = plt.subplot2grid((3, 1), (1, 0))  # Probability density
ax3 = plt.subplot2grid((3, 1), (2, 0))  # Potential

# Initial parameters
V0_init = 2.0
width_init = 1.0
x_barrier = 1.0
x0_init = -3.0
k0_init = 5.0
sigma_init = 0.5

# Create initial wavepacket
psi = gaussian_wavepacket(x, x0_init, k0_init, sigma_init)
V = potential_barrier(x, V0_init, x_barrier, width_init)

# Plot setup
line_real, = ax1.plot(x, np.real(psi), 'c-', lw=2, label='Re(ψ)')
line_imag, = ax1.plot(x, np.imag(psi), 'orange', ls='--', lw=2, label='Im(ψ)')
ax1.set_ylim(-1.5, 1.5)
ax1.set_title('Quantum Tunneling: Wavefunction Evolution')
ax1.legend()
ax1.grid(True)

line_prob, = ax2.plot(x, np.abs(psi)**2, 'lime', lw=2.5)
ax2.fill_between(x, 0, np.abs(psi)**2, color='lime', alpha=0.3)
ax2.set_ylim(0, 2)
ax2.set_title('Probability Density |ψ|² - Watch Tunneling!')
ax2.grid(True)

line_potential, = ax3.plot(x, V, 'white', lw=3, label='Potential Barrier')
ax3.fill_between(x, 0, V, color='gray', alpha=0.5)
ax3.set_ylim(0, 5)
ax3.set_title('Potential Energy Barrier')
ax3.set_xlabel('Position (x)')
ax3.legend()
ax3.grid(True)

# --- Sliders ---
ax_v0 = plt.axes([0.15, 0.04, 0.3, 0.02])
ax_width = plt.axes([0.6, 0.04, 0.3, 0.02])
ax_k0 = plt.axes([0.15, 0.02, 0.3, 0.02])
slider_v0 = Slider(ax_v0, 'Barrier Height V₀', 0.5, 5.0, valinit=V0_init)
slider_width = Slider(ax_width, 'Barrier Width', 0.2, 2.0, valinit=width_init)
slider_k0 = Slider(ax_k0, 'Particle Momentum k₀', 1.0, 10.0, valinit=k0_init)

# --- Time evolution (Crank-Nicolson method) ---
def make_hamiltonian(V):
    """Create Hamiltonian matrix for Schrödinger equation"""
    # Kinetic energy: -ℏ²/(2m) * d²/dx²
    diagonal = np.ones(N) * (hbar**2 / (m * dx**2)) + V
    off_diagonal = np.ones(N-1) * (-hbar**2 / (2*m*dx**2))
    H = diags([off_diagonal, diagonal, off_diagonal], [-1, 0, 1])
    return H

# Store initial state
psi_initial = psi.copy()

def update(frame):
    global psi, V
    
    # Get slider values and reset if changed
    V0 = slider_v0.val
    width = slider_width.val
    k0 = slider_k0.val
    
    # Recreate potential
    V = potential_barrier(x, V0, x_barrier, width)
    
    # Time evolution using simple explicit method (for speed)
    # In real simulation, use Crank-Nicolson or split-operator
    H = make_hamiltonian(V)
    psi[:] = expm_multiply(-1j * dt * H / hbar, psi)
    
    # Apply boundary conditions (absorbing)
    psi[0] = psi[-1] = 0
    
    # Update plots
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))
    prob = np.abs(psi)**2
    line_prob.set_ydata(prob)
    
    # Clear and refill probability
    ax2.collections.clear()
    ax2.fill_between(x, 0, prob, color='lime', alpha=0.3)
    
    line_potential.set_ydata(V)
    ax3.collections.clear()
    ax3.fill_between(x, 0, V, color='gray', alpha=0.5)
    
    # Calculate transmission and reflection coefficients
    barrier_idx = np.where((x > x_barrier - width/2) & (x < x_barrier + width/2))[0]
    if len(barrier_idx) > 0:
        left_prob = np.sum(prob[:barrier_idx[0]]) * dx
        right_prob = np.sum(prob[barrier_idx[-1]:]) * dx
        total = left_prob + right_prob
        if total > 0.01:
            reflection = left_prob / (left_prob + right_prob) * 100
            transmission = right_prob / (left_prob + right_prob) * 100
            ax2.set_title(f'|ψ|² — Reflection: {reflection:.1f}% | Transmission (Tunneling): {transmission:.1f}%')
    
    return line_real, line_imag, line_prob, line_potential

def reset_psi(val):
    """Reset wavepacket when sliders change"""
    global psi
    k0 = slider_k0.val
    psi[:] = gaussian_wavepacket(x, x0_init, k0, sigma_init)

slider_v0.on_changed(reset_psi)
slider_width.on_changed(reset_psi)
slider_k0.on_changed(reset_psi)

import matplotlib.animation as animation
ani = animation.FuncAnimation(fig, update, frames=500, interval=20, blit=False)
plt.tight_layout(rect=[0, 0.12, 1, 1])
plt.show()
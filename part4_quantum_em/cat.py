import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d import Axes3D

plt.style.use('dark_background')

x = np.linspace(-10, 10, 1200)
dx = x[1] - x[0]

def gauss(x, x0, sigma, k=0, phase=0):
    """A shifted, width-controlled, momentum-k Gaussian envelope with phase."""
    return np.exp(-(x - x0) ** 2 / (2 * sigma ** 2)) * np.exp(1j * (k * x + phase))

fig = plt.figure(figsize=(15, 8))
gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.3)

# Main 2D probability plot
ax1 = fig.add_subplot(gs[0, :2])
line_prob, = ax1.plot(x, np.zeros_like(x), color='cyan', lw=2, label='|Ψ(x)|')
line_real, = ax1.plot(x, np.zeros_like(x), color='lime', ls='--', label='Re Ψ')
line_imag, = ax1.plot(x, np.zeros_like(x), color='magenta', ls='--', label='Im Ψ')
ax1.legend()
ax1.set_title("Unimaginable Quantum Cat State – Probability & Components")
ax1.set_xlabel("x")
ax1.set_ylabel("Amplitude")
ax1.set_ylim(-0.4, 1.6)
ax1.grid(True, alpha=0.3)

# Live phase plot
ax2 = fig.add_subplot(gs[1, :2])
line_phase, = ax2.plot(x, np.zeros_like(x), 'cyan')
ax2.set_title("Local Quantum Phase: arg[Ψ(x)]")
ax2.set_xlabel("x")
ax2.set_ylabel("Phase [radians]")
ax2.set_ylim(-np.pi-0.2, np.pi+0.2)
ax2.grid(True, alpha=0.3)

# 3D View: "Quantum Probability Landscape"
ax3 = fig.add_subplot(gs[:, 2], projection="3d")

def plot_3d_prob(x, psi):
    X, Y = np.meshgrid(x, x)
    # joint probability is often used to show entanglement/non-locality
    P = np.abs(np.outer(psi, psi.conj()))
    ax3.clear()
    ax3.plot_surface(X, Y, P, cmap="magma", alpha=0.75, rstride=12, cstride=12, linewidth=0, antialiased=True)
    ax3.set_title("3D Probability 'Cloud'")
    ax3.set_xlabel("x (left packet)")
    ax3.set_ylabel("x (right packet)")
    ax3.set_zlabel("|Ψ(x)|²")
    ax3.set_zlim(0, 1.5)

# Sliders for all quantum params
ax_sep = plt.axes([0.15, 0.07, 0.25, 0.03])
slider_sep = Slider(ax_sep, "Separation a", 0.5, 6.0, valinit=3, valstep=0.05)

ax_phase = plt.axes([0.45, 0.07, 0.15, 0.03])
slider_phase = Slider(ax_phase, "Phase φ", 0, 2 * np.pi, valinit=0, valstep=0.01)

ax_width = plt.axes([0.15, 0.03, 0.25, 0.03])
slider_width = Slider(ax_width, "Width σ", 0.5, 3.0, valinit=1.2)

ax_k = plt.axes([0.45, 0.03, 0.15, 0.03])
slider_k = Slider(ax_k, "Packet k", -5, 5, valinit=0, valstep=0.05)

btn_reset = plt.axes([0.8, 0.025, 0.13, 0.045])
button = Button(btn_reset, "Decoherence (Collapse)", color='#444444', hovercolor='red')

def update(val):
    # Read slider values
    a = slider_sep.val
    phi = slider_phase.val
    width = slider_width.val
    k = slider_k.val

    # Quantum "cat" state: two Gaussian packets, separated, with phase difference and added momentum
    psi_left = gauss(x, -a, width, k)
    psi_right = gauss(x, a, width, -k, phi)
    psi = (psi_left + psi_right) / np.sqrt(2)

    # Update 2D plots
    line_prob.set_ydata(np.abs(psi))
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))
    line_phase.set_ydata(np.angle(psi))

    # 3D cloud - highlight nonlocality
    plot_3d_prob(x, psi)

    # Optional: print main quantum uncertainty info in console
    prob_density = np.abs(psi) ** 2
    x_mean = np.sum(x * prob_density) * dx
    dx_std = np.sqrt(np.sum((x - x_mean) ** 2 * prob_density) * dx)
    print(f'<x>={x_mean:.3f}, Δx={dx_std:.3f}, <k>={k:.3f}, φ={phi:.2f}')

    fig.canvas.draw_idle()

def decohere(event):
    # Simulated collapse: randomly "pick" either left or right packet
    p = np.random.rand()
    a = slider_sep.val
    width = slider_width.val
    k = slider_k.val
    if p < 0.5:
        psi = gauss(x, -a, width, k)
    else:
        psi = gauss(x, a, width, -k)
    line_prob.set_ydata(np.abs(psi))
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))
    line_phase.set_ydata(np.angle(psi))
    plot_3d_prob(x, psi)
    ax1.set_title("DECOHERED: Classical outcome (one packet survives)")
    fig.canvas.draw_idle()

slider_sep.on_changed(update)
slider_phase.on_changed(update)
slider_width.on_changed(update)
slider_k.on_changed(update)
button.on_clicked(decohere)

update(None)
plt.tight_layout(rect=[0, 0.15, 1, 1])
plt.show()
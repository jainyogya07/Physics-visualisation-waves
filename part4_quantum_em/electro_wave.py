"""
PART 4B: ELECTROMAGNETIC WAVE VISUALIZATION
==========================================
This program visualizes electromagnetic waves showing the relationship
between electric and magnetic field oscillations.

Author: Your Name
Date: October 2025
Course: Physics Assignment - Wave Visualization (Advanced)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D
plt.style.use('dark_background')

# ============================================================================
# ELECTROMAGNETIC WAVE PARAMETERS
# ============================================================================

# Speed of light (arbitrary units)
C = 3.0

# Initial wave parameters
INITIAL_AMPLITUDE = 1.0
INITIAL_WAVELENGTH = 2.0
INITIAL_FREQUENCY = C / INITIAL_WAVELENGTH  # c = fÎ»

# ============================================================================
# SPATIAL DOMAIN
# ============================================================================

z = np.linspace(0, 4 * np.pi, 200)  # Propagation direction
dt = 0.03

# ============================================================================
# FIGURE SETUP - 2D VIEW
# ============================================================================

fig = plt.figure(figsize=(16, 12))

# Create subplots
ax1 = plt.subplot2grid((4, 2), (0, 0), colspan=2)  # Electric field
ax2 = plt.subplot2grid((4, 2), (1, 0), colspan=2)  # Magnetic field
ax3 = plt.subplot2grid((4, 2), (2, 0), colspan=2)  # Both fields together
ax4 = plt.subplot2grid((4, 2), (3, 0), projection='3d')  # 3D view E-field
ax5 = plt.subplot2grid((4, 2), (3, 1), projection='3d')  # 3D view B-field

# 2D Plot lines
line_E, = ax1.plot(z, np.zeros_like(z), lw=2.5, color='cyan', label='Electric Field (E)')
line_B, = ax2.plot(z, np.zeros_like(z), lw=2.5, color='magenta', label='Magnetic Field (B)')
line_E_both, = ax3.plot(z, np.zeros_like(z), lw=2, color='cyan', label='E-field', alpha=0.7)
line_B_both, = ax3.plot(z, np.zeros_like(z), lw=2, color='magenta', label='B-field', alpha=0.7)

# Setup 2D axes
axes_2d = [ax1, ax2, ax3]
titles_2d = [
    'Electric Field (E) - Oscillates in y-direction',
    'Magnetic Field (B) - Oscillates in x-direction (perpendicular to E)',
    'Combined EM Wave - E and B perpendicular to each other and propagation'
]

for ax, title in zip(axes_2d, titles_2d):
    ax.set_xlim(0, 4 * np.pi)
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Position along z-axis (propagation direction)')
    ax.set_ylabel('Field Amplitude')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.axhline(y=0, color='black', linewidth=0.8, alpha=0.5)
    ax.legend(loc='upper right')

# Setup 3D axes
ax4.set_title('3D Electric Field', fontsize=10, fontweight='bold')
ax5.set_title('3D Magnetic Field', fontsize=10, fontweight='bold')

for ax in [ax4, ax5]:
    ax.set_xlabel('z (propagation)')
    ax.set_ylabel('x')
    ax.set_zlabel('y / Field')
    ax.set_xlim(0, 4 * np.pi)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(-1.5, 1.5)

# ============================================================================
# SLIDER CONTROLS
# ============================================================================

slider_height = 0.015
slider_left = 0.15
slider_width = 0.3

ax_amp = plt.axes([slider_left, 0.04, slider_width, slider_height])
ax_wlen = plt.axes([slider_left, 0.02, slider_width, slider_height])

slider_amplitude = Slider(ax_amp, 'Amplitude', 0.1, 2.0, 
                         valinit=INITIAL_AMPLITUDE, valfmt='%.2f')
slider_wavelength = Slider(ax_wlen, 'Wavelength', 0.5, 4.0, 
                          valinit=INITIAL_WAVELENGTH, valfmt='%.2f')

# ============================================================================
# ELECTROMAGNETIC WAVE FUNCTIONS
# ============================================================================

def em_wave_fields(z, t, amplitude, wavelength):
    """
    Calculate electric and magnetic fields for EM wave.

    For a plane wave propagating in +z direction:
    E(z,t) = Eâ‚€ sin(kz - Ï‰t) Å·   (Electric field in y-direction)
    B(z,t) = Bâ‚€ sin(kz - Ï‰t) xÌ‚   (Magnetic field in x-direction)

    Where Bâ‚€ = Eâ‚€/c (in SI units)

    Parameters:
    -----------
    z : array
        Position along propagation axis
    t : float
        Time
    amplitude : float
        Wave amplitude
    wavelength : float
        Wavelength

    Returns:
    --------
    E, B : arrays
        Electric and magnetic field values
    """
    k = 2 * np.pi / wavelength  # Wave number
    omega = k * C                # Angular frequency (Ï‰ = kc)

    # Electric field (oscillates in y-direction)
    E = amplitude * np.sin(k * z - omega * t)

    # Magnetic field (oscillates in x-direction, in phase with E)
    # Bâ‚€ = Eâ‚€/c
    B = (amplitude / C) * np.sin(k * z - omega * t)

    return E, B

# ============================================================================
# ANIMATION FUNCTIONS
# ============================================================================

current_time = 0
lines_3d_E = []
lines_3d_B = []

def update_em_wave(frame):
    """
    Update electromagnetic wave animation.

    Shows propagating EM wave with perpendicular E and B fields.
    """
    global current_time, lines_3d_E, lines_3d_B
    current_time = frame * dt

    # Get parameters
    amplitude = slider_amplitude.val
    wavelength = slider_wavelength.val
    frequency = C / wavelength

    # Calculate fields
    E_field, B_field = em_wave_fields(z, current_time, amplitude, wavelength)

    # Update 2D plots
    line_E.set_ydata(E_field)
    line_B.set_ydata(B_field)
    line_E_both.set_ydata(E_field)
    line_B_both.set_ydata(B_field)

    # Update y-limits for 2D plots
    max_E = amplitude * 1.2
    max_B = (amplitude / C) * 1.2
    max_field = max(max_E, max_B)

    for ax in axes_2d:
        ax.set_ylim(-max_field, max_field)

    # Clear previous 3D lines
    for line in lines_3d_E:
        line.remove()
    for line in lines_3d_B:
        line.remove()
    lines_3d_E = []
    lines_3d_B = []

    # Update 3D plots
    # Electric field in y-direction
    x_E = np.zeros_like(z)
    y_E = E_field
    lines_3d_E.append(ax4.plot(z, x_E, y_E, 'b-', lw=2)[0])

    # Draw field vectors at selected points
    num_arrows = 15
    indices = np.linspace(0, len(z)-1, num_arrows, dtype=int)
    for idx in indices:
        # E-field arrows (pointing in y-direction)
        arrow_E = ax4.quiver(z[idx], 0, 0, 0, 0, E_field[idx],
                            color='blue', arrow_length_ratio=0.3, alpha=0.6, lw=1.5)
        lines_3d_E.append(arrow_E)

    # Magnetic field in x-direction
    x_B = B_field * C  # Scale up for visibility
    y_B = np.zeros_like(z)
    lines_3d_B.append(ax5.plot(z, x_B, y_B, 'r-', lw=2)[0])

    # B-field arrows (pointing in x-direction)
    for idx in indices:
        arrow_B = ax5.quiver(z[idx], 0, 0, 0, B_field[idx]*C, 0,
                            color='red', arrow_length_ratio=0.3, alpha=0.6, lw=1.5)
        lines_3d_B.append(arrow_B)

    # Update 3D limits
    ax4.set_ylim(-max_field, max_field)
    ax4.set_zlim(-max_field, max_field)
    ax5.set_ylim(-max_field, max_field)
    ax5.set_zlim(-max_field, max_field)

    return [line_E, line_B, line_E_both, line_B_both] + lines_3d_E + lines_3d_B

def on_slider_change(val):
    """Update when sliders change"""
    update_em_wave(int(current_time / dt))
    fig.canvas.draw()

slider_amplitude.on_changed(on_slider_change)
slider_wavelength.on_changed(on_slider_change)

# ============================================================================
# INFORMATION DISPLAY
# ============================================================================

info_text = fig.text(0.52, 0.08, '', fontsize=8.5, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='#222222', edgecolor='0.5', alpha=0.8))

def update_info():
    """Update EM wave information"""
    amplitude = slider_amplitude.val
    wavelength = slider_wavelength.val
    frequency = C / wavelength
    period = 1 / frequency

    # Energy density (proportional to EÂ²)
    energy_density = amplitude ** 2

    info_text.set_text(
        f"EM WAVE PROPERTIES:\n"
        f"Amplitude: Eâ‚€ = {amplitude:.2f}\n"
        f"Wavelength: Î» = {wavelength:.2f}\n"
        f"Frequency: f = {frequency:.2f} Hz\n"
        f"Period: T = {period:.3f} s\n"
        f"Speed: c = {C:.1f} (Î»f = {wavelength*frequency:.2f})\n"
        f"Energy Density âˆ EÂ² = {energy_density:.2f}\n\n"
        f"Key Relations:\n"
        f"â€¢ c = fÎ» (wave equation)\n"
        f"â€¢ E âŠ¥ B âŠ¥ direction\n"
        f"â€¢ |B| = |E|/c\n"
        f"â€¢ E and B in phase\n\n"
        f"Time: {current_time:.2f} s"
    )

slider_amplitude.on_changed(lambda val: update_info())
slider_wavelength.on_changed(lambda val: update_info())
update_info()

# ============================================================================
# CREATE ANIMATION
# ============================================================================

ani = animation.FuncAnimation(fig, update_em_wave, frames=200,
                            interval=40, blit=False, repeat=True)

# plt.subplots_adjust(left=0.05, right=0.95, bottom=0.08, top=0.96, hspace=0.4, wspace=0.3)
plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()

# ============================================================================
# ELECTROMAGNETIC WAVE CONCEPTS
# ============================================================================
"""
ELECTROMAGNETIC WAVE CONCEPTS:

1. MAXWELL'S EQUATIONS:
   - Predict existence of EM waves
   - Waves propagate at speed of light c
   - Self-propagating oscillations of E and B fields

2. FIELD RELATIONSHIPS:
   - E and B perpendicular to each other
   - Both perpendicular to direction of propagation
   - Transverse wave (not longitudinal)
   - |B| = |E|/c in SI units

3. WAVE EQUATION:
   - Speed: c = fÎ» = 3Ã—10â¸ m/s (in vacuum)
   - Frequency f and wavelength Î» inversely related
   - All EM waves travel at same speed in vacuum

4. ENERGY TRANSPORT:
   - Energy density: u = Îµâ‚€EÂ²/2 + BÂ²/(2Î¼â‚€)
   - Poynting vector: S = (E Ã— B)/Î¼â‚€ (energy flow)
   - Intensity proportional to Eâ‚€Â²

5. EM SPECTRUM:
   - Radio waves: Î» > 1 m
   - Microwaves: 1 mm - 1 m
   - Infrared: 700 nm - 1 mm
   - Visible light: 400-700 nm
   - UV: 10-400 nm
   - X-rays: 0.01-10 nm
   - Gamma rays: Î» < 0.01 nm

6. POLARIZATION:
   - Direction of E-field oscillation
   - Linear polarization (shown here)
   - Can also be circular or elliptical

APPLICATIONS:
- Radio/TV broadcasting
- Wireless communication
- Radar technology
- Optical fibers
- Medical imaging (X-rays, MRI)
- Astronomy and cosmology
- Solar energy
- Laser technology

QUANTUM CONNECTION:
- EM waves can be quantized as photons
- Energy: E = hf = â„Ï‰
- Wave-particle duality
- Foundation for quantum electrodynamics
"""
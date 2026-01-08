"""
PART 2: INTERACTIVE WAVE WITH PARAMETER CONTROLS
===============================================
This program creates an interactive wave animation with sliders to control
amplitude, wavelength, and frequency in real-time.

Author: Your Name
Date: October 2025
Course: Physics Assignment - Wave Visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider

# ============================================================================
# INITIAL WAVE PARAMETERS
# ============================================================================

# Initial values (will be controlled by sliders)
INITIAL_AMPLITUDE = 1.0
INITIAL_WAVELENGTH = 2.0
INITIAL_FREQUENCY = 1.0

# ============================================================================
# SPATIAL AND TEMPORAL SETUP
# ============================================================================

# Create spatial domain
x = np.linspace(0, 4 * np.pi, 1000)
dt = 0.05

# ============================================================================
# MATPLOTLIB FIGURE SETUP WITH SLIDERS
# ============================================================================

# Create figure with extra space for sliders
fig = plt.figure(figsize=(14, 8))

# Main plot area (leave space at bottom for sliders)
ax_wave = plt.subplot2grid((4, 1), (0, 0), rowspan=3)
line, = ax_wave.plot(x, np.zeros_like(x), lw=2.5, color='#2E86AB')

# Set up the wave plot
ax_wave.set_xlim(0, 4 * np.pi)
ax_wave.set_ylim(-3, 3)
ax_wave.set_title('Interactive Wave - Control Parameters with Sliders', 
                 fontsize=16, fontweight='bold')
ax_wave.set_xlabel('Position (x)', fontsize=12)
ax_wave.set_ylabel('Wave Amplitude (y)', fontsize=12)
ax_wave.grid(True, linestyle='--', alpha=0.3)
ax_wave.axhline(y=0, color='black', linewidth=0.8, alpha=0.5)

# Add parameter display text
param_text = ax_wave.text(0.02, 0.95, '', transform=ax_wave.transAxes,
                         fontsize=10, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

# ============================================================================
# SLIDER SETUP
# ============================================================================

# Create slider axes (positioned at bottom)
slider_height = 0.03
slider_bottom = 0.05
slider_spacing = 0.06

ax_amp = plt.axes([0.15, slider_bottom + 2*slider_spacing, 0.5, slider_height])
ax_wave_len = plt.axes([0.15, slider_bottom + slider_spacing, 0.5, slider_height])
ax_freq = plt.axes([0.15, slider_bottom, 0.5, slider_height])

# Create sliders
slider_amplitude = Slider(ax_amp, 'Amplitude', 0.1, 3.0, 
                         valinit=INITIAL_AMPLITUDE, valfmt='%.2f')
slider_wavelength = Slider(ax_wave_len, 'Wavelength', 0.5, 5.0, 
                          valinit=INITIAL_WAVELENGTH, valfmt='%.2f')
slider_frequency = Slider(ax_freq, 'Frequency', 0.1, 3.0, 
                         valinit=INITIAL_FREQUENCY, valfmt='%.2f')

# ============================================================================
# ANIMATION AND INTERACTION FUNCTIONS
# ============================================================================

# Global time variable
current_time = 0

def update_wave(frame):
    """
    Animation update function that uses current slider values.

    Parameters:
    -----------
    frame : int
        Animation frame number
    """
    global current_time
    current_time = frame * dt

    # Get current slider values
    amplitude = slider_amplitude.val
    wavelength = slider_wavelength.val
    frequency = slider_frequency.val

    # Calculate wave using current parameters
    y = amplitude * np.sin(2 * np.pi * (x / wavelength - frequency * current_time))

    # Update the plot
    line.set_ydata(y)

    # Update y-axis limits based on amplitude
    ax_wave.set_ylim(-amplitude * 1.2, amplitude * 1.2)

    # Update parameter text
    wave_speed = wavelength * frequency
    period = 1 / frequency if frequency > 0 else 0

    param_text.set_text(
        f'Amplitude: {amplitude:.2f}\n'
        f'Wavelength: {wavelength:.2f}\n'
        f'Frequency: {frequency:.2f} Hz\n'
        f'Wave Speed: {wave_speed:.2f}\n'
        f'Period: {period:.2f} s\n'
        f'Time: {current_time:.2f} s'
    )

    return line, param_text

def on_slider_change(val):
    """
    Called when any slider value changes.
    Forces plot update without waiting for animation frame.
    """
    # Update the current frame manually
    update_wave(int(current_time / dt))
    fig.canvas.draw()

# Connect sliders to update function
slider_amplitude.on_changed(on_slider_change)
slider_wavelength.on_changed(on_slider_change)
slider_frequency.on_changed(on_slider_change)

# ============================================================================
# CREATE ANIMATION
# ============================================================================

# Create animation
ani = animation.FuncAnimation(fig, update_wave, frames=200,
                            interval=20, blit=False, repeat=True)

# Adjust layout to prevent overlap
plt.subplots_adjust(bottom=0.25, top=0.9)

# Display the interactive animation
plt.show()

# ============================================================================
# PHYSICS CONCEPTS DEMONSTRATED
# ============================================================================
"""
INTERACTIVE CONCEPTS:

1. AMPLITUDE CONTROL:
   - Changes wave height
   - Affects energy carried by wave
   - Demonstrates wave intensity

2. WAVELENGTH CONTROL:
   - Changes spatial period of wave
   - Affects wave number k = 2Ï€/Î»
   - Shows relationship to frequency

3. FREQUENCY CONTROL:
   - Changes temporal oscillation rate
   - Affects wave speed (v = fÎ»)
   - Demonstrates pitch in sound waves

4. REAL-TIME PHYSICS:
   - Live parameter adjustment
   - Immediate visual feedback
   - Explore wave relationships interactively

5. APPLICATIONS:
   - Tuning musical instruments
   - Radio wave frequency adjustment
   - Understanding wave phenomena
"""
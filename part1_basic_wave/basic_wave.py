import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Parameters for the wave (modifiable)
amplitude = 1.0    # Amplitude of the wave
wavelength = 2.0   # Wavelength
frequency = 1.0    # Frequency

# Spatial domain
x = np.linspace(0, 4 * np.pi, 1000)  # x values (space)

# Time step between animation frames
dt = 0.05

# Set up the figure and axis for the animation
fig, ax = plt.subplots()
line, = ax.plot(x, np.zeros_like(x), lw=2)
ax.set_ylim(-2.5, 2.5)
ax.set_title('2D Wave Animation')
ax.set_xlabel('Position (x)')
ax.set_ylabel('Wave Amplitude')
ax.grid(True, linestyle='--', alpha=0.5)

def update_wave(i):
    """
    Update function for animation frames.
    Computes the wave displacement y at time frame i, based on sine wave parameters.
    
    y = amplitude * sin(2π * (x / wavelength - frequency * t))
    """
    y = amplitude * np.sin(2 * np.pi * (x / wavelength - frequency * i * dt))
    line.set_ydata(y)
    return line,

# Create the animation object
ani = animation.FuncAnimation(fig, update_wave, frames=200, interval=20, blit=True)

plt.show()
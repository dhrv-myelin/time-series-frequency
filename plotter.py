import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import re
from collections import deque
import time

# --- Configuration ---
SERIAL_PORT = "/dev/ttyUSB0"  # !!! CHANGE THIS TO YOUR PORT (e.g., /dev/ttyUSB0) !!!
BAUD_RATE = 115200
MAX_POINTS = 100

# --- Data Structure ---
time_data = deque(maxlen=MAX_POINTS)
temp_data = deque(maxlen=MAX_POINTS)
pressure_data = deque(maxlen=MAX_POINTS)
altitude_data = deque(maxlen=MAX_POINTS)

# --- Serial Setup ---
try:
    # Setting a timeout is crucial for non-blocking serial read
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
    print(f"✅ Connected to {SERIAL_PORT} at {BAUD_RATE} baud.")
except serial.SerialException as e:
    print(f"❌ Error opening serial port {SERIAL_PORT}: {e}")
    print("Check port name and permissions (e.g., 'dialout' group on Linux).")
    exit()

# --- Matplotlib Setup ---
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
plt.subplots_adjust(hspace=0.4)
fig.suptitle("QMP6988 Sensor Readings (Real-time)")

# Line variables for updating the plots
(line1,) = ax1.plot(time_data, temp_data, "r-", label="Temperature")
ax1.set_ylabel("Temperature (°C)", color="red")
ax1.grid(True)

(line2,) = ax2.plot(time_data, pressure_data, "b-", label="Pressure")
ax2.set_ylabel("Pressure (Pa)", color="blue")
ax2.grid(True)

(line3,) = ax3.plot(time_data, altitude_data, "g-", label="Altitude")
ax3.set_ylabel("Altitude (m)", color="green")
ax3.set_xlabel("Time (Reading Index)")
ax3.grid(True)


# Regex pattern to capture the three lines which form one block of data.
# The `s` flag allows '.' to match newlines, treating the whole output as one block.
# This is the most reliable way to parse your inconsistent, multi-line output.
DATA_PATTERN = re.compile(
    r".*Altitude:\s*(-?\d+\.\d+)\s*m\s*\(Approx\).*"  # Altitude Line (must be first line in block)
    r"Temperature:\s*(-?\d+\.\d+)\s*\*C\s*"  # Temperature Line
    r"Pressure:\s*(\d+\.\d+)\s*Pa.*",  # Pressure Line (must be last line in block)
    re.DOTALL,  # Allows .* to match across multiple lines
)

# Buffer to accumulate serial data until a full block is received
serial_buffer = ""


def read_and_parse_data():
    """Reads all available serial data and tries to find a complete sensor block."""
    global serial_buffer

    # Read available data
    while ser.in_waiting:
        serial_buffer += ser.read(ser.in_waiting).decode("utf-8", errors="ignore")

    # Check if a complete data block is in the buffer
    match = DATA_PATTERN.search(serial_buffer)

    if match:
        # The sensor data block is extracted. Note the order: Altitude, Temp, Pressure
        altitude = float(match.group(1))
        temp = float(match.group(2))
        pressure = float(match.group(3))

        # Remove the matched block from the buffer to prepare for the next read
        serial_buffer = serial_buffer[match.end() :]

        return temp, pressure, altitude
    else:
        return None


def animate(i):
    """Update function for the Matplotlib animation."""
    data = read_and_parse_data()

    if data:
        temp, pressure, altitude = data

        # Append data to deques
        current_time = len(time_data)
        if time_data:
            current_time = time_data[-1] + 1

        time_data.append(current_time)
        temp_data.append(temp)
        pressure_data.append(pressure)
        altitude_data.append(altitude)

        # Update the plots
        x_data = list(time_data)

        line1.set_data(x_data, list(temp_data))
        line2.set_data(x_data, list(pressure_data))
        line3.set_data(x_data, list(altitude_data))

        # Adjust X-axis limits
        ax1.set_xlim(time_data[0], time_data[-1] + 1)

        # Adjust Y-axis limits dynamically
        ax1.set_ylim(min(temp_data) - 0.5, max(temp_data) + 0.5)
        ax2.set_ylim(min(pressure_data) - 50, max(pressure_data) + 50)
        ax3.set_ylim(min(altitude_data) - 0.5, max(altitude_data) + 0.5)


# --- Start Animation ---
# interval=100 because your Arduino delay is 100ms
ani = animation.FuncAnimation(fig, animate, interval=100)
plt.show()

# --- Cleanup ---
ser.close()
print("Serial port closed. Plotter terminated.")

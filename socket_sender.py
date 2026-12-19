"""Socket sender - sends an array of floats over TCP.

Usage: python socket_sender.py [host] [port]
Defaults: host=192.168.1.13 (Raspberry Pi 4B), port=5000
"""
import socket
import struct
import sys
import time

try:
    import keyboard
except ImportError:
    keyboard = None


def clamp(value, min_val, max_val):
    """Clamp value to [min_val, max_val] — prevents driving servo past limits."""
    return max(min_val, min(max_val, value))


def send_floats(host, port, floats):
    """Connect to host:port and send a list of floats as binary data.

    Protocol: 4-byte little-endian int count, followed by count * 4-byte
    little-endian floats.
    """
    data = struct.pack("<i", len(floats)) + struct.pack(f"<{len(floats)}f", *floats)
    try:
        with socket.create_connection((host, port), timeout=5) as sock:
            sock.sendall(data)
            print(f"Sent {len(floats)} floats: {floats}")
    except ConnectionRefusedError:
        print(f"Connection refused — is the receiver running on {host}:{port}?")
    except OSError as e:
        print(f"Socket error: {e}")


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "192.168.1.13"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 5000

    # Servo-safe limits: 10 deg to 170 deg (90 = straight up)
    MIN_ANGLE = 10
    MAX_ANGLE = 170

    angle = 90
    step = 5

    print(f"Controls: w = increase angle, s = decrease angle, q = quit")
    print(f"Angle range clamped to [{MIN_ANGLE}, {MAX_ANGLE}] deg")

    try:
        while True:
            if keyboard and keyboard.is_pressed('w'):
                angle += step
            if keyboard and keyboard.is_pressed('s'):
                angle -= step

            # Clamp to servo-safe range — this is the safety guard
            angle = clamp(angle, MIN_ANGLE, MAX_ANGLE)

            test_floats = [float(angle), float(angle), float(angle), float(angle)]
            send_floats(host, port, test_floats)

            time.sleep(0.1)  # don't spam the receiver with new connections

    except KeyboardInterrupt:
        print("\nExiting.")

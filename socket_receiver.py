"""
Socket receiver - receives an array of floats over TCP.

Usage: python socket_receiver.py [port]
Default: port=5000, binds to 0.0.0.0 (all interfaces)
"""

"""
 RASPBERRY PI RUNS A DIFFERENT PIECE OF CODE
 UPDATE NEXT SESSION
"""

import socket
import struct
import sys


def recv_exact(sock, n):
    """Read exactly n bytes from the socket."""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("Connection closed before all data received")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def receive_floats(port=5000):
    """Bind to 0.0.0.0:port, accept one connection, receive and print floats."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("0.0.0.0", port))
        server.listen(1)
        print(f"Listening on 0.0.0.0:{port} ...")
        conn, addr = server.accept()
        with conn:
            print(f"Connection from {addr}")
            # Read 4-byte count
            count_bytes = recv_exact(conn, 4)
            count = struct.unpack("<i", count_bytes)[0]
            print(f"Expecting {count} floats")
            # Read count * 4-byte floats
            float_bytes = recv_exact(conn, count * 4)
            floats = struct.unpack(f"<{count}f", float_bytes)
            print(f"Received {count} floats: {list(floats)}")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    receive_floats(port)

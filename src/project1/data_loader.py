import os
import numpy as np


class DataLoader:
    """Simple data loader that simulates plaintext sources and slices 32KB windows.

    Mirrors the behavior in the original script but provides a small API for the
    notebook and downstream modules.
    """

    def __init__(self, window_size=32 * 1024):
        self.window_size = window_size

    def generate_dummy_plaintext_windows(self, num_windows):
        """Generate a list of byte windows (each window_size bytes)."""
        WINDOW_SIZE = self.window_size

        # 1. Source Code (repetitive, structured)
        src_code = ("def main():\n"
                    "    # This is a comment\n"
                    "    x = 10 * (5 + 3)\n"
                    "    print(f'Result: {x}')\n" * (WINDOW_SIZE // 68))

        # 2. Text/Markdown (natural language)
        readme_text = ("This project aims to build a binary classifier. "
                       "We will use features like entropy and chi-square. "
                       "The two classes are 'plaintext' and 'high-entropy'. " * (WINDOW_SIZE // 156))

        # 3. CSV Data (columnar structure)
        csv_data = ("id,name,value,timestamp\n"
                    "1,alpha,100,2023-01-01T12:00:00Z\n"
                    "2,beta,105,2023-01-01T12:01:00Z\n"
                    "3,gamma,98,2023-01-01T12:02:00Z\n" * (WINDOW_SIZE // 131))

        # 4. Binary (highly structured, e.g., zeros)
        binary_zeros = b'\x00' * WINDOW_SIZE

        # 5. Binary (less structured, e.g., raw pixels)
        pixels = b"".join([bytes([i % 256]) for i in range(WINDOW_SIZE)])

        sources = [
            src_code.encode('utf-8'),
            readme_text.encode('utf-8'),
            csv_data.encode('utf-8'),
            binary_zeros,
            pixels
        ]

        windows = []
        for i in range(num_windows):
            source = sources[i % len(sources)]
            if len(source) > WINDOW_SIZE:
                start = np.random.randint(0, len(source) - WINDOW_SIZE)
                windows.append(source[start:start + WINDOW_SIZE])
            else:
                windows.append(source)

        return windows

    @staticmethod
    def slice_blob(blob, window_size):
        """Slice a large blob into exact-sized windows (no overlap)."""
        windows = []
        for i in range(0, len(blob) - window_size + 1, window_size):
            windows.append(blob[i:i + window_size])
        return windows

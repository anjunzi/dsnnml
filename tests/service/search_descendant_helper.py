"""CPU-free, bounded three-generation fixture; always exits after 25 seconds."""
import os
from pathlib import Path
import signal
import sys
import time


if __name__ == '__main__':
    root = Path(sys.argv[1])
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for depth in range(3):
        temporary = root / ('descendant-%d.pending' % depth)
        temporary.write_text(str(os.getpid()))
        os.replace(str(temporary), str(root / ('descendant-%d.pid' % depth)))
        if depth == 2 or os.fork() != 0:
            break
        os.setsid()
    deadline = time.monotonic() + 25
    while not (root / 'release-node').exists() and time.monotonic() < deadline:
        time.sleep(.05)

"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.

Fix: under `spawn` every child starts a fresh interpreter and re-imports this module.
Code at module level (creating the pool) would run again in each child, so it lives
behind the `if __name__ == "__main__":` guard. `square` stays at module level so the
child can find it by name when unpickling.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


def main():
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

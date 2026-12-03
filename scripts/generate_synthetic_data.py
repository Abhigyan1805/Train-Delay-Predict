"""Write data/sample_synthetic.csv (synthetic rows, not CRIS data)."""

from train_delay.synthetic import write

if __name__ == "__main__":
    print(f"wrote {write('data/sample_synthetic.csv')}")

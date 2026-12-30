"""Secondary comparisons on common matches, bootstrap resampling whole episodes."""
from suite53 import load_rows, paired, read, residual, write

if __name__ == "__main__":
    base = load_rows("final")
    cnn = residual(base, "B5")
    others = {"B2": read("B2.pkl"), "B3": residual(base, "B3"),
              "B6": residual(base, "B6")}
    write("contrasts", [dict(method="B5", ref=k, **paired(seq, cnn))
                        for k, seq in others.items()])

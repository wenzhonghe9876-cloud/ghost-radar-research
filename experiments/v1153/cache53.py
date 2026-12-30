import front50, front51, pickle, sys
from multiprocessing import Pool
from reference50 import run


def alternate(item):
    return run(item, (0.16, 0.00872665, 0.00872665, 0.25))


if __name__ == "__main__":
    with Pool(3) as pool:
        for tag in sys.argv[1:]:
            items = pickle.load(open(tag + "50.pkl", "rb"))
            if tag == "final":
                pickle.dump(pool.map(alternate, items), open("B2.pkl", "wb"))
            if tag != "train":
                pickle.dump(
                    pool.map(front51.extract, items), open(tag + "51early.pkl", "wb")
                )
            if tag != "final":
                pickle.dump(
                    pool.map(front50.extract, items), open(tag + "50early.pkl", "wb")
                )
            print(tag, flush=True)

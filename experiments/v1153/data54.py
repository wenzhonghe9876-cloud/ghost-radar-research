from generate50 import *
import front51
import reference50


def job(j):
    item = generate(j)
    return item, front51.extract(item), reference50.run(item)


if __name__ == "__main__":
    with Pool(3) as pool:
        for tag, seed, split, n in [
            ("cal", 2554050, "val", 5),
            ("dev", 3554050, "val", 2),
            ("shift", 4554050, "ood", 4),
        ]:
            base = plan(seed)
            jobs = [
                dict(j, frames=48)
                for e in ENV
                for j in [
                    r for r in base if r["split"] == split and r["environment"] == e
                ][:n]
            ]
            for name, obj in zip(["50", "51early", "53"], zip(*pool.map(job, jobs))):
                pickle.dump(obj, open(tag + name + ".pkl", "wb"))
            print(tag, flush=True)

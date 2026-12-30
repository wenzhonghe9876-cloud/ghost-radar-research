from generate50 import *
import reference50


def build(job):
    item = generate(job)
    return item, reference50.run(item)


if __name__ == "__main__":
    with Pool(3) as pool:
        for tag, seed, split, n, t in [
            ("train", 514050, "train", 20, 48),
            ("val", 614050, "val", 6, 48),
            ("final", 1552050, "test", 10, 64),
        ]:
            base = plan(seed)
            jobs = [
                dict(j, frames=t)
                for env in ENV
                for j in [
                    q for q in base if q["split"] == split and q["environment"] == env
                ][:n]
            ]
            data, rows = zip(*pool.map(build, jobs))
            pickle.dump(data, open(tag + "50.pkl", "wb"))
            pickle.dump(rows, open(tag + "53.pkl", "wb"))
            print(tag, len(data), flush=True)

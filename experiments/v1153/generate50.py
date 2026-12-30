import sys, pickle, torch
from multiprocessing import Pool

sys.path.insert(0, "sim")
from v11.pilot44 import plan, ENV, Flight, Config
import radar_torch as rt

torch.set_num_threads(1)


def generate(j):
    cfg = Config(
        mode="rd", micro_doppler=False, sensor_tile=8, path_tile=4, max_paths=12
    )
    scene = Flight(j, cfg, "cpu")
    old = rt.render_rd
    try:
        rt.render_rd = lambda *args: torch.zeros((1, 1), dtype=torch.complex64)
        x = rt.generate_chunk(scene, 0, j["frames"])
    finally:
        rt.render_rd = old
    return (
        j,
        x["point_cloud"][..., :7].numpy(),
        x["point_mask"].numpy(),
        scene.bs.numpy(),
        x["truth_state"][..., :3].numpy(),
    )

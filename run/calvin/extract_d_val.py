"""Extract compact arrays from CALVIN-D validation (h5 from iambestfeed/Calvin-D):
run/calvin/d_val/frames64.npy (N,64,64,3 uint8, area-downsampled rgb_static), frame_ids.npy (N,),
robot_obs.npy (N,15), scene_obs.npy (N,24). Frames in the 4 recordings of ep_start_end_ids.npy."""
import numpy as np, h5py, time, sys
from multiprocessing import Pool
from PIL import Image
H5 = "run/calvin/d_val/h5_task_D_D/validation/validation_0000000.h5"
D = "run/calvin/d_val"
rec = np.load(f"{D}/all_scale_D/scale_100/validation/ep_start_end_ids.npy")
ids = np.concatenate([np.arange(lo, hi + 1) for lo, hi in rec])
def work(chunk):
    h = h5py.File(H5, "r"); out = []
    for f in chunk:
        g = h[f"episode_{f:07d}"]
        img = g["rgb_static"][()]
        out.append((np.asarray(Image.fromarray(img).resize((64, 64), Image.BOX)), g["robot_obs"][()], g["scene_obs"][()]))
    return out
if __name__ == "__main__":
    t = time.time(); chunks = np.array_split(ids, 400)
    F = np.zeros((len(ids), 64, 64, 3), np.uint8); RO = np.zeros((len(ids), 15)); SO = np.zeros((len(ids), 24)); k = 0
    with Pool(16) as p:
        for i, res in enumerate(p.imap(work, chunks)):
            for a, b, c in res: F[k], RO[k], SO[k] = a, b, c; k += 1
            if i % 40 == 0: print(f"{k}/{len(ids)} {time.time() - t:.0f}s", flush=True)
    np.save(f"{D}/frames64.npy", F); np.save(f"{D}/frame_ids.npy", ids); np.save(f"{D}/robot_obs.npy", RO); np.save(f"{D}/scene_obs.npy", SO)
    # sanity: the locally stored start frames equal the h5 frames
    import glob
    h = h5py.File(H5, "r"); bad = 0; fs = sorted(glob.glob("run/eval_inputs/task_D_D/validation/episode_*.npz"))[:30]
    for fp in fs:
        f = int(fp[-11:-4]); z = np.load(fp)
        bad += not (np.array_equal(z["rgb_static"], h[f"episode_{f:07d}"]["rgb_static"][()]) and np.allclose(z["scene_obs"], h[f"episode_{f:07d}"]["scene_obs"][()]))
    print(f"done {k} frames in {time.time() - t:.0f}s; local npz vs h5 mismatches {bad}/{len(fs)}")

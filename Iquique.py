from seisbench.data import Iquique
import h5py
import numpy as np
from sklearn.model_selection import train_test_split
import math
'''
ds = Iquique(download=True)
print(type(ds.metadata))
print(ds.metadata)

indices = ds.metadata['index'].astype(str).tolist()  
print("id:", indices[:3])

print(dir(ds))
print("keys:" if hasattr(ds, "keys") else "no keys method")
print("len:", len(ds))
try:
    print([k for k in ds][:3])
except Exception as e:
    print("error", e)
'''
# 1.Iquique

# 1. load Iquique
ds = Iquique(download=True)
'''
print("✓ finish，number =", len(ds))
df_meta = ds.metadata
df_meta.to_excel("Iquique_metadata.xlsx", index=False)
print("✓ metadata save Iquique_metadata.xlsx")
'''
# 2.  train/test
all_indices = np.arange(len(ds))
train_idx, test_idx = train_test_split(all_indices, test_size=0.2, random_state=42)
splits = {"train": train_idx, "test": test_idx}

# 3.  HDF5
with h5py.File("Iquique_earthquake_data.h5", "w") as f:
    for split, indices in splits.items():
        grp_split = f.create_group(split)
        for idx in indices:
            waveform_array, meta = ds.get_sample(idx)
            evid = str(idx)
            grp_ev = grp_split.create_group(evid)

            grp_ev.create_dataset("data", data=waveform_array.astype(np.float32))

            raw_pp = meta.get("trace_P_arrival_sample", np.nan)
            if isinstance(raw_pp, float) and math.isnan(raw_pp):
                pp = -1
            else:
                pp = int(raw_pp)
            grp_ev.create_dataset("ppks", data=np.array([pp], dtype=np.int32))

            raw_sp = meta.get("trace_S_arrival_sample", np.nan)
            if isinstance(raw_sp, float) and math.isnan(raw_sp):
                sp = -1
            else:
                sp = int(raw_sp)
            grp_ev.create_dataset("spks", data=np.array([sp], dtype=np.int32))

            # 3.5 mag）
            mg = meta.get("mag", -1.0)
            grp_ev.create_dataset("emg", data=np.array([mg], dtype=np.float32))

            # 3.6  polarity
            pm = meta.get("polarity", 0)
            grp_ev.create_dataset("pmp", data=np.array([pm], dtype=np.int32))

            # 3.7 clr
            grp_ev.create_dataset("clr", data=np.array([0], dtype=np.int32))

            # 3.8 snr
            sn = meta.get("snr", -1.0)
            grp_ev.create_dataset("snr", data=np.array([sn], dtype=np.float32))

print("✓ Finish HDF5 ")



# MST-FuseNet: A Multi-Scale Temporal Fusion Network for Robust Phase Picking from Noisy Seismic Data

<img width="13926" height="8406" alt="wave" src="https://github.com/user-attachments/assets/9aad0673-7605-4f20-b09a-9dacb04ddcfa" />


> MST-FuseNet is a lightweight network for picking **P/S phases** from Noisy seismic recordings.  MST-FuseNet not only achieves a signiffcantly higher number of correctly picked phases but also demonstrates superior control over false alarms and missed detections, underscoring its precision and reliability in seismic phase picking.  <!-- summary -->

---

## 🚀 Highlights

- **High-precision P- and S-wave picking**
- **Robustness under strong noise conditions**
- **Superior generalization capability**
- **Efficient**

---

## 📦 Requirements

- Python ≥ 3.7
- PyTorch ≥ 1.7

---

## 📥 Pretrained Models

Pretrained checkpoints are stored in `ckpt/miniPNW.seismonetpro.jit` and include **7 models**:

---

## 📚 Data

Use the **The Paciffc Northwest Curated Seismic Dataset** and **The aftershock sequence of the 2014 Iquique earthquak** dataset:

- https://github.com/niyiyu/PNW-ML
- https://geofon.gfz.de/doi/network/IQ
- After download, copy the `.csv` and `.h5` into the `data/` folder.

---

## 🛠️ Training

Run the training script (example):

```bash
python3 train.py 
```
For convenience, we can directly use the trained models for inference tests. The trained models are located in the ckpt/ folder.
---

## ✅ Validation

Single model validation:

```bash
python3 valid.py 
```
Output format (example at odata/miniPNW.seismonetpro.txt):

#phase,True P,True S(sampling point),Mean SNR 
Type of phase (1 for P and 2 for S),Predicted time,Probability 
#phase,4893,5429,1.0
1,4885,0.7143553495407104
2,5434,0.6243420839309692

---
## 🌊 Evaluation
Use P_R_F1.py:
```bash
python3 P_R_F1.py 
```
we computed the following performance metrics: MAE, standard deviation (Std), precision (P), recall(R), and F1 score (F1).

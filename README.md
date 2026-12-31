# Neural networks fused with interictal spikes map the seizure onset zone and show how far each map can be trusted

Code, patient-level reliability scoring, and verification scripts for cross-hospital seizure onset zone (SOZ) localization from three minutes of interictal intracranial EEG.

- **Code archive (Zenodo):** https://doi.org/10.5281/zenodo.25826527
- **Patient maps, source data, and trained networks (Figshare):** https://doi.org/10.6084/m9.figshare.35527246

## Main contributions

1. **Cross-hospital late fusion without hospital retraining or brain imaging.** Fusing interictal neural-network scores with a localized interictal spike detector achieves a mean AUROC of **0.797** across eight hospitals (**349 patients**, leave-one-hospital-out evaluation), outperforming the neural networks (**0.777**) and spikes (**0.766**) alone while remaining within **0.011** of the better reader at every hospital.
2. **Label-free patient-level trust scoring.** Three signs derived directly from the fused map—map peak prominence (*height*), spatial *compactness* of top-ranked contacts, and inter-reader *agreement*—stratify single-patient accuracy into low, middle, and high trust thirds (**0.71**, **0.80**, and **0.88** mean AUROC). Evaluated with all parameters frozen on **41 further held-out patients**, trust tracks map accuracy again (**Spearman ρ = 0.61**, **p < 0.001**). The same signs generalize across all **19** localization methods tested, hold when surgical resection masks define the reference, and drop when an implant misses the onset zone.
3. **Error-diversity principle for multi-reader fusion.** An analytic identity links inter-reader agreement to map quality whenever two readers make partially independent errors, verified across **55** method pairs and **16** alternative fusion rules (including learned and trusted-decision rules).
4. **Trained cross-hospital models and complete patient maps.** All **30** leave-one-hospital-out trained `convT` and `resnet` checkpoints, contact-level maps for all **403** evaluated patients (349 eight-hospital, 13 bitemporal, and 41 held-out), and source data behind every figure and table are archived on Figshare.

## Quick start

```bash
pip install -r requirements.txt

# Run a self-contained synthetic patient fusion and model smoke test
python -m seizure_onset_trust demo

# Run the unit test suite
python -m pytest -q tests
```

To verify every headline metric directly from the Figshare archive, unpack `patient_maps.zip`, `source_data.zip`, and `trained_networks.zip` into a folder (for example `data_release/`) and run:

```bash
python -m seizure_onset_trust verify data_release/
```

## Python API

```python
from seizure_onset_trust import fuse_scores, compute_patient_trust

fused = fuse_scores(net_scores, log_spike_rates, contact_names)
reliability = compute_patient_trust(fused, net_scores, log_spike_rates, xyz=contact_xyz)
# returns {'height': ..., 'compact': ..., 'agree': ..., 'trust': ..., 'tier': 0|1|2}
```

When 3D contact coordinates are not available (`xyz=None`), `compute_patient_trust` automatically scores reliability from map height and inter-reader agreement alone.

## Public data sources

All underlying intracranial EEG recordings are de-identified public releases hosted by their original clinical contributors (no raw recordings are redistributed here):

| Accession | Repository | Role in study |
|---|---|---|
| `ds005398`, `ds004551`, `ds007118` | OpenNeuro | Detroit and Los Angeles pediatric surgical cohorts |
| `ds004100`, `ds003876` | OpenNeuro | Philadelphia (HUP) surgical cohort |
| `ds007119`, `ds007120` | OpenNeuro | Sendai, Tokyo, and 41 held-out Detroit validation patients |
| `nm000360` | NEMAR | Bethesda (NIH), Baltimore (Johns Hopkins), and Miami surgical cohorts |
| `nm000362` | NEMAR | MNI Open iEEG Atlas (healthy physiological baseline) |

## Package layout

- `seizure_onset_trust/models.py`: `convT` and `resnet` neural architectures, checkpoint loader, and ensemble contact inference (CPU and CUDA).
- `seizure_onset_trust/fusion.py`: contact-name electrode parser, intra-electrode smoothing, late fusion, three label-free trust signs, frozen seven-hospital calibration constants, and tie-aware evaluation metrics.
- `seizure_onset_trust/verify.py`: end-to-end verification of headline numbers and checkpoint loading against the Figshare release.
- `tests/test_seizure_onset_trust.py`: unit tests covering electrode parsing, fusion, trust signs with and without coordinates, AUROC, and neural forward passes.

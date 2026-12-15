# LFHCal test beam FHI reconstruction

## First hadronic interaction (FHI) selection

The FHI layer is the calorimeter layer containing the interaction vertex with the smallest z among those where the secondaries, excluding the leading one, carry at least one third of the parent’s kinetic energy.

## Example pion sample.

Run this command from the project root.

```bash
ddsim \
    --compactFile "$DETECTOR_PATH/epic_lfhcal_2026_TB_opt2.xml" \
    --outputFile "data/pi-_4GeV_lfhcal_2026_opt2.edm4hep.root" \
    --enableGun \
    --gun.particle pi- \
    --gun.energy "4*GeV" \
    --gun.position "0*cm 5.05*cm -200*cm" \
    --gun.direction "0 0 1" \
    --numberOfEvents 50000
```

## Required Python packages

`numpy`, `awkward`, `uproot`, `torch`, `torch-geometric`

## Export the 4 GeV hits

Both workflows start from the hit and FHI label export in `data/`.

```bash
root -l -b -q 'scripts/export_events.C("data/pi-_4GeV_lfhcal_2026_opt2.edm4hep.root", "data/hits_4GeV.root")'
```

## kNN workflow

Build the graphs and split them **60/20/20** into `train.npz`, `val.npz`, and `test.npz`.

```bash
python kNN/build_graphs.py \
  data/hits_4GeV.root \
  kNN/datasets/4GeV

python kNN/train.py \
  --train kNN/datasets/4GeV/train.npz \
  --val kNN/datasets/4GeV/val.npz \
  --checkpoint kNN/checkpoints/4GeV/fhi.pt

python kNN/evaluate.py \
  kNN/datasets/4GeV/test.npz \
  kNN/checkpoints/4GeV/fhi.pt
```

Append `--smoke` to the training command for a three-epoch CUDA check. A full run stops after 10 epochs without improvement in validation loss, up to 100 epochs, and saves the best weights.

Evaluation reports exact-layer accuracy, mean absolute error in layers, and cumulative accuracy within several layer tolerances. Each evaluation writes the `TH1D` histogram `fhi_layer_difference` (reconstructed minus true layer) to `plots/kNN_fhi_layer_difference.root` or `plots/CNN_fhi_layer_difference.root`.

## CNN workflow

Build the CNN profiles directly from the hit export. The builder uses the same event selection and split as kNN. The channels are `log1p` of total energy in MeV, `log1p` of hit count, and the energy-weighted transverse RMS radius in cm. Empty layers have zero in all three channels. The convolutions preserve depth and produce one score per layer.

```bash
python CNN/build_profiles.py \
  data/hits_4GeV.root \
  CNN/datasets/4GeV

python CNN/train.py \
  --train CNN/datasets/4GeV/train.npz \
  --val CNN/datasets/4GeV/val.npz \
  --checkpoint CNN/checkpoints/4GeV/fhi.pt

python CNN/evaluate.py \
  CNN/datasets/4GeV/test.npz \
  CNN/checkpoints/4GeV/fhi.pt
```

The CNN and kNN have separate CUDA training loops and report the same test metrics. The hit cut comes from the ROOT export used to build the split files.



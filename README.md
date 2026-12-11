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

## kNN workflow

### Required python packages

`numpy`, `awkward`, `uproot`, `torch`, `torch-geometric`

### Prepare the 4 GeV datasets

Export the hits and FHI labels from a raw simulation file. For example:

```bash
root -l -b -q 'kNN/export_events.C("data/pi-_4GeV_lfhcal_2026_opt2.edm4hep.root", "kNN/datasets/hits_4GeV.root")'
```

Build the graphs and split them **60/20/20** into `train.npz`, `val.npz`, and `test.npz`.

```bash
python kNN/build_graphs.py \
  kNN/datasets/hits_4GeV.root \
  kNN/datasets/4GeV
```

### Train

```bash
python kNN/train.py \
  --train kNN/datasets/4GeV/train.npz \
  --val kNN/datasets/4GeV/val.npz \
  --checkpoint kNN/checkpoints/4GeV/fhi.pt
```

Append `--smoke` for a three-epoch CUDA check. A full run stops after 10 epochs without improvement in validation loss, up to 100 epochs, and saves the best weights.

### Evaluate a checkpoint

```bash
python kNN/evaluate.py \
  kNN/datasets/4GeV/test.npz \
  kNN/checkpoints/4GeV/fhi.pt
```

The script reports exact-layer accuracy, mean absolute error in layers, and cumulative accuracy within several layer tolerances.



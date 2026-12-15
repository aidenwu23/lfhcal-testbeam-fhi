from pathlib import Path

import numpy as np
import uproot
from uproot.writing.identify import to_TAxis, to_TH1x


def save_layer_difference(model_name, differences):
    output = Path(f"plots/{model_name}_fhi_layer_difference.root")
    output.parent.mkdir(exist_ok=True)

    # Center one bin on each possible layer difference.
    counts, edges = np.histogram(differences, bins=119, range=(-59.5, 59.5))
    entries = len(differences)

    # Include ROOT's underflow and overflow bins and unweighted event statistics.
    histogram = to_TH1x(
        fName="fhi_layer_difference",
        fTitle=f"{model_name} FHI Layer Difference",
        data=np.pad(counts.astype(np.float64), 1),
        fEntries=entries,
        fTsumw=entries,
        fTsumw2=entries,
        fTsumwx=np.sum(differences),
        fTsumwx2=np.sum(np.square(differences)),
        fSumw2=None,
        fXaxis=to_TAxis("xaxis", "FHI Layer Difference (Reco - Truth)", len(counts), edges[0], edges[-1]),
        fYaxis=to_TAxis("yaxis", "Number of Events", 1, 0, 1),
    )
    with uproot.recreate(output) as root_file:
        root_file["fhi_layer_difference"] = histogram
    print(f"Saved {output}")


def report_results(model_name, loss, differences):
    absolute_layer_errors = abs(differences)
    exact_layer_accuracy = (absolute_layer_errors == 0).mean()
    mean_absolute_error = absolute_layer_errors.mean()
    print(
        f"Test loss {loss:.4f} | exact-layer accuracy {exact_layer_accuracy:.2%} "
        f"| MAE {mean_absolute_error:.2f} layers"
    )

    total_events = len(absolute_layer_errors)

    # Loop over layer tolerances.
    for tolerance in (0, 1, 2, 3, 4, 5, 10):
        within_tolerance = absolute_layer_errors <= tolerance
        matching_events = within_tolerance.sum()
        matching_fraction = matching_events / total_events
        print(f"Within {tolerance:2d} layers | {matching_events}/{total_events} | {matching_fraction:.2%}")

    save_layer_difference(model_name, differences)

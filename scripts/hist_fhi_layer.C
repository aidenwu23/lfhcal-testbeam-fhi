/*
root -l -b -q 'scripts/hist_fhi_layer.C("data/pi-_4GeV_lfhcal_2026_opt2.edm4hep.root")'
*/

#include "fhi_selection.h"

#include <TFile.h>
#include <TH1D.h>

#include <podio/Frame.h>
#include <podio/ROOTReader.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>

#ifdef __CLING__
R__LOAD_LIBRARY(libpodioRootIO)
R__LOAD_LIBRARY(libedm4hep)
#endif

void hist_fhi_layer(const char* input_file, const char* output_file = "plots/hist_fhi_layer.root") {

  // Open the simulation file.
  podio::ROOTReader reader;
  reader.openFile(input_file);
  const auto event_count = reader.getEntries("events");
  if (event_count == 0) throw std::runtime_error("No events in the input ROOT file");

  TH1D histogram("fhi_z", "First hadronic interaction;Vertex z [mm];Events", 125,
                 fhi::z_front_mm, fhi::z_back_mm);
  TH1D layer_histogram("fhi_layer", "First hadronic interaction;Physical layer;Events",
                       fhi::layer_count, -0.5, fhi::layer_count - 0.5);
  histogram.SetDirectory(nullptr);
  layer_histogram.SetDirectory(nullptr);

  // Loop over events.
  for (std::size_t event = 0; event < event_count; ++event) {
    podio::Frame frame(reader.readEntry("events", event));
    const auto& particles = frame.get<edm4hep::MCParticleCollection>("MCParticles");
    const double z = fhi::find_first_interaction(particles).z;

    // Fill once if the event has a qualifying vertex.
    if (!std::isfinite(z)) continue;
    histogram.Fill(z);

    // Fill the layer histogram for vertices in the sampling stack.
    const int layer = fhi::layer_from_z(z);
    if (layer >= 0) layer_histogram.Fill(layer);
  }

  // Save both histograms.
  TFile output(output_file, "RECREATE");
  if (output.IsZombie() || histogram.Write() <= 0 || layer_histogram.Write() <= 0) {
    throw std::runtime_error("Could not write the FHI histograms");
  }
  std::cout << "Filled " << histogram.GetEntries() << " of " << event_count
            << " events in " << output_file << '\n';
}

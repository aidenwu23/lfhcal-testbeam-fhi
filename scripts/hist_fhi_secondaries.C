/*
root -l -b -q 'scripts/hist_fhi_secondaries.C("data/pi-_4GeV_lfhcal_2026_opt2.edm4hep.root")'
*/

#include "fhi_selection.h"

#include <TFile.h>
#include <TH2D.h>

#include <podio/Frame.h>
#include <podio/ROOTReader.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef __CLING__
R__LOAD_LIBRARY(libpodioRootIO)
R__LOAD_LIBRARY(libedm4hep)
#endif

void hist_fhi_secondaries(const char* input_file,
                          const char* output_file = "plots/hist_fhi_secondaries.root") {
  podio::ROOTReader reader;
  reader.openFile(input_file);
  const auto event_count = reader.getEntries("events");
  if (event_count == 0) throw std::runtime_error("No events in the input ROOT file");

  std::vector<fhi::FirstInteraction> selected;
  double max_energy = 0.0;
  std::size_t max_count = 0;

  // Loop over events.
  for (std::size_t event = 0; event < event_count; ++event) {
    podio::Frame frame(reader.readEntry("events", event));
    const auto& particles = frame.get<edm4hep::MCParticleCollection>("MCParticles");
    const auto first = fhi::find_first_interaction(particles);
    if (!std::isfinite(first.z)) continue;

    selected.push_back(first);
    max_energy = std::max(max_energy, first.secondary_energy);
    max_count = std::max(max_count, first.secondary_count);
  }

  // Give each particle count its own bin.
  TH2D histogram("fhi_secondaries",
                 "FHI secondaries excluding leading hadron;"
                 "Sum of secondary kinetic energy [GeV];Number of secondaries",
                 100, 0.0, std::floor(max_energy) + 1.0,
                 static_cast<int>(max_count + 1), -0.5, max_count + 0.5);
  histogram.SetDirectory(nullptr);
  histogram.SetOption("COLZ");

  // Loop over selected interactions.
  for (const auto& first : selected) {
    histogram.Fill(first.secondary_energy, first.secondary_count);
  }

  // Save the histogram.
  TFile output(output_file, "RECREATE");
  if (output.IsZombie() || histogram.Write() <= 0) {
    throw std::runtime_error("Could not write the FHI secondary histogram");
  }
  std::cout << "Filled " << histogram.GetEntries() << " of " << event_count
            << " events in " << output_file << '\n';
}

/*
root -l -b -q 'kNN/export_events.C("data/pi-_4GeV_lfhcal_2026_opt2.edm4hep.root", "kNN/datasets/hits_4GeV.root")'
*/

#include "../macros/fhi_selection.h"

#include <TFile.h>
#include <TObjString.h>
#include <TTree.h>

#include <edm4hep/SimCalorimeterHitCollection.h>
#include <podio/Frame.h>
#include <podio/ROOTReader.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef __CLING__
R__LOAD_LIBRARY(libpodioRootIO)
R__LOAD_LIBRARY(libedm4hep)
#endif

void export_events(const char* input_file, const char* output_file) {
  constexpr double keV_to_GeV = 1e-6;
  // Use 0.1 MIP for a 4 mm scintillator layer with a most probable loss of 160 keV/mm.
  constexpr float MIP_threshold = 0.1 * (160 * 4) * keV_to_GeV;

  podio::ROOTReader reader;
  reader.openFile(input_file);
  const auto event_count = reader.getEntries("events");
  if (event_count == 0) throw std::runtime_error("No events in the input ROOT file");

  TFile output(output_file, "RECREATE");
  if (output.IsZombie()) throw std::runtime_error("Could not create the output ROOT file");

  Long64_t entry = 0;
  int fhi_layer = -1;
  std::vector<float> hit_x, hit_y, hit_z, hit_energy;
  std::vector<int> hit_layer;

  TTree events("events", "LFHCAL hits and FHI truth by event");
  events.Branch("entry", &entry, "entry/L");
  events.Branch("fhi_layer", &fhi_layer, "fhi_layer/I");
  events.Branch("hit_x", &hit_x);
  events.Branch("hit_y", &hit_y);
  events.Branch("hit_z", &hit_z);
  events.Branch("hit_layer", &hit_layer);
  events.Branch("hit_energy", &hit_energy);

  std::size_t missing_labels = 0;
  for (std::size_t index = 0; index < event_count; ++index) {
    podio::Frame frame(reader.readEntry("events", index));
    const auto& particles = frame.get<edm4hep::MCParticleCollection>("MCParticles");
    const auto& hits = frame.get<edm4hep::SimCalorimeterHitCollection>("LFHCALHits");
    entry = static_cast<Long64_t>(index);
    fhi_layer = fhi::layer_from_z(fhi::find_first_interaction(particles).z);
    if (fhi_layer < 0) ++missing_labels;

    hit_x.clear();
    hit_y.clear();
    hit_z.clear();
    hit_layer.clear();
    hit_energy.clear();
    for (const auto& hit : hits) {
      if (hit.getEnergy() < MIP_threshold) continue;
      const auto position = hit.getPosition();
      hit_x.push_back(position.x);
      hit_y.push_back(position.y);
      hit_z.push_back(position.z);
      // Use the full stack depth because opt2 layerz restarts in each readout group.
      hit_layer.push_back(fhi::layer_from_z(position.z));
      hit_energy.push_back(hit.getEnergy());
    }

    if (events.Fill() < 0) throw std::runtime_error("Could not fill the events tree");
  }

  output.cd();
  TObjString source_file(input_file);
  if (source_file.Write("source_file") <= 0 || events.Write() <= 0) {
    throw std::runtime_error("Could not write the event export");
  }
  std::cout << "Exported " << event_count << " events to " << output_file
            << " (" << missing_labels << " without a valid FHI layer)\n";
}

#ifndef FHI_SELECTION_H
#define FHI_SELECTION_H

#include <edm4hep/MCParticleCollection.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

namespace fhi {

inline constexpr double z_front_mm = 0.0;

// Start after the mounting and front plates. Include the air gap in the pitch.
inline constexpr int layer_count = 60;
inline constexpr double first_layer_z_mm = 40.4;
inline constexpr double layer_pitch_mm = 20.5;
inline constexpr double z_back_mm = first_layer_z_mm + layer_count * layer_pitch_mm;

inline int layer_from_z(double z) {
  if (!(z >= first_layer_z_mm && z < z_back_mm)) return -1;
  return static_cast<int>((z - first_layer_z_mm) / layer_pitch_mm);
}

using Vertex = std::tuple<double, double, double>;
using Daughters = std::vector<edm4hep::MCParticle>;

inline bool is_hadron(int pdg) {

  // Check the quark digits in the PDG ID.
  const int id = std::abs(pdg);
  return id >= 100 && id < 10000000 && (id / 10) % 10 != 0 && (id / 100) % 10 != 0;
}

inline double kinetic_energy(const edm4hep::MCParticle& particle) {
  return particle.getEnergy() - particle.getMass();
}

struct FirstInteraction {
  double z = std::numeric_limits<double>::infinity();
  double secondary_energy = 0.0;
  std::size_t secondary_count = 0;
};

inline FirstInteraction find_first_interaction(const edm4hep::MCParticleCollection& particles) {
  FirstInteraction first;

  // Loop over particles.
  for (const auto& primary : particles) {

    // Keep generator hadrons with no parents.
    if (primary.getGeneratorStatus() != 1 || primary.getParents().size() != 0 ||
        !is_hadron(primary.getPDG())) {
      continue;
    }

    std::vector<edm4hep::MCParticle> parents_to_check{primary};

    // Loop over the incident hadron and its lineage of leading secondary hadrons.
    while (!parents_to_check.empty()) {

      // Select the incident hadron or one of the leading secondaries to check.
      const auto parent = parents_to_check.back();
      parents_to_check.pop_back(); // Then remove it from the list.

      // Use one third of the parent's kinetic energy at production for threshold.
      const double threshold = kinetic_energy(parent) / 3.0;
      if (threshold <= 0.0) continue;
      const auto parent_momentum = parent.getMomentum();

      std::map<Vertex, Daughters> vertices;

      // Loop over daughters.
      for (const auto& daughter : parent.getDaughters()) {

        // Group daughters by production vertex.
        const auto vertex = daughter.getVertex();
        vertices[{vertex.x, vertex.y, vertex.z}].push_back(daughter);
      }

      // Loop over vertices.
      for (const auto& [vertex, daughters] : vertices) {
        double total_secondary_energy = 0.0;
        double leading_secondary_energy = 0.0;
        double max_projection = -std::numeric_limits<double>::infinity();
        const edm4hep::MCParticle* leading_secondary_hadron = nullptr;

        // Loop over daughters in this interaction vertex.
        for (const auto& daughter : daughters) {
          const double energy = kinetic_energy(daughter);
          total_secondary_energy += energy;

          // Identify the leading secondary hadron.
          if (daughter.getPDG() != parent.getPDG()) continue;
          const auto momentum = daughter.getMomentum();
          const double projection = parent_momentum.x * momentum.x +
                                    parent_momentum.y * momentum.y +
                                    parent_momentum.z * momentum.z;
          if (projection > max_projection) {
            max_projection = projection;
            leading_secondary_hadron = &daughter;
            leading_secondary_energy = energy;
          }
        }

        // Add the leading secondary hadron to the list of particles to check.
        if (leading_secondary_hadron) {
          parents_to_check.push_back(*leading_secondary_hadron);
        }

        const double secondary_energy = total_secondary_energy - leading_secondary_energy;
        const bool passes_energy_cut = secondary_energy >= threshold;
        const auto [x, y, z] = vertex;
        const bool inside_calorimeter = std::abs(x) <= 201.88 && y >= -101.0 && y <= 202.0 &&
                                        z >= z_front_mm && z < z_back_mm;

        // Keep the smallest qualifying z.
        if (passes_energy_cut && inside_calorimeter && z < first.z) {
          const auto secondary_count = daughters.size() - (leading_secondary_hadron != nullptr);
          first = {z, secondary_energy, secondary_count};
        }
      }
    }
  }
  return first;
}

}

#endif

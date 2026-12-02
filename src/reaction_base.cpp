
#include "../include/reactions_lib/reaction_base.hpp"
#include "reactions/neso_particles_namespace_alias.hpp"

namespace VANTAGE::Reactions {

AbstractReaction::AbstractReaction(NP::SYCLTargetSharedPtr sycl_target,
                                   const PropertiesMap properties_map)
    : device_rate_buffer(
          std::make_shared<NP::LocalArray<REAL>>(sycl_target, 0, 0.0)),
      device_weight_buffer(
          std::make_shared<NP::LocalArray<REAL>>(sycl_target, 0, 0.0)),
      sycl_target_stored(sycl_target),
      pre_req_data(
          std::make_shared<NP::NDLocalArray<REAL, 2>>(sycl_target, 0, 0)),
      max_buffer_size(16384 *
                      NP::get_env_size_t("REACTIONS_CELL_BLOCK_SIZE", 256)) {
  this->total_reaction_rate =
      NP::Sym<REAL>(properties_map.at(default_properties.tot_reaction_rate));
  this->weight_sym =
      NP::Sym<REAL>(properties_map.at(default_properties.weight));

  this->pre_req_data->fill(0.0);
}

void AbstractReaction::calculate_rates(
    NP::ParticleSubGroupSharedPtr particle_sub_group, INT cell_idx_start,
    INT cell_idx_end) {
  NESOASSERT(particle_sub_group != nullptr,
             "particle_sub_group passed to AbstractReaction::calculate_rates "
             "must not be null.");
  auto r0 = this->start_profiling_region(particle_sub_group, "calculate_rates");
  this->calculate_rates_v(particle_sub_group, cell_idx_start, cell_idx_end);
  this->end_profiling_region(particle_sub_group, r0);
}

void AbstractReaction::apply(NP::ParticleSubGroupSharedPtr particle_sub_group,
                             INT cell_idx_start, INT cell_idx_end, double dt,
                             NP::ParticleGroupSharedPtr child_group,
                             bool full_weight) {
  NESOASSERT(particle_sub_group != nullptr,
             "particle_sub_group passed to AbstractReaction::apply must not be "
             "null.");
  NESOASSERT(child_group != nullptr,
             "child_group passed to AbstractReaction::apply must not be null.");
  auto r0 = this->start_profiling_region(particle_sub_group, "apply");
  this->apply_v(particle_sub_group, cell_idx_start, cell_idx_end, dt,
                child_group, full_weight);
  this->end_profiling_region(particle_sub_group, r0);
}

} // namespace VANTAGE::Reactions

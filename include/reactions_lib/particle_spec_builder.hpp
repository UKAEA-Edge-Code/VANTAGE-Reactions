#ifndef REACTIONS_PARTICLE_SPEC_BUILDER
#define REACTIONS_PARTICLE_SPEC_BUILDER

#include "particle_properties_map.hpp"
#include "reaction_kernel_pre_reqs.hpp"
#include "reactions/neso_particles_namespace_alias.hpp"

namespace VANTAGE::Reactions {
/**
 * @brief Helper struct to build custom particle specs based on user provided
 * particle properties (or if necessary extend existing particle specs.)
 */

struct ParticleSpecBuilder {
  ParticleSpecBuilder() = delete;

  /**
   * @brief Constructor for ParticleSpecBuilder.
   *
   * @param particle_spec NP::ParticleSpec that is to be extended (optional pass
   * via a non-recommended constructor for ParticleSpecBuilder).
   */
  ParticleSpecBuilder(NP::ParticleSpec particle_spec);

  /**
   * \overload
   * @brief Recommended constructor, populating the generally required
   * properties in Reactions
   *
   * @param ndim Dimensionality of vector quantities
   * @param properties_map (Optional) A PropertiesMap object to be
   * used when remapping property names.
   */
  ParticleSpecBuilder(int ndim,
                      const PropertiesMap properties_map = PropertiesMap());

  /**
   * \overload
   * @brief Populates the generally required properties in Reactions
   * with independent position and velocity dimensions.
   *
   * @param ndim_position Dimensionality of the position property.
   * @param ndim_velocity Dimensionality of the velocity property.
   * @param properties_map Property name mappings. Pass `{}` to use the
   * default mappings.
   */
  ParticleSpecBuilder(int ndim_position, int ndim_velocity,
                      const PropertiesMap properties_map);

  /**
   * @brief Method to add particle properties to member particle_spec.
   *
   * @tparam PROP_TYPE Specifier for type of property (INT or REAL)
   * @param properties Properties object containing names of the particle
   * properties to be added.
   * @param ndim Number of dimensions for the properties to be added (note this
   * will apply to all properties from properties_)
   * @param positions Boolean to indicate whether the properties to be added are
   * particle position or cell id or not.
   * @param properties_map (Optional) A PropertiesMap object to be
   * used when remapping property names.
   */
  template <typename PROP_TYPE>
  void add_particle_prop(Properties<PROP_TYPE> properties, int ndim = 1,
                         bool positions = false,
                         const PropertiesMap properties_map = PropertiesMap()) {

    auto simple_prop_names = properties.simple_prop_names(properties_map);

    auto species_prop_names = properties.species_prop_names(properties_map);

    for (auto prop_name : simple_prop_names) {
      auto particle_prop =
          NP::ParticleProp(NP::Sym<PROP_TYPE>(prop_name), ndim, positions);
      auto particle_spec_contains = this->particle_spec.contains(particle_prop);
      if (particle_spec_contains) {
        continue;
      } else {
        this->particle_spec.push(particle_prop);
      }
    }

    for (auto prop_name : species_prop_names) {
      auto particle_prop =
          NP::ParticleProp(NP::Sym<PROP_TYPE>(prop_name), ndim, positions);
      auto particle_spec_contains = this->particle_spec.contains(particle_prop);
      if (particle_spec_contains) {
        continue;
      } else {
        this->particle_spec.push(particle_prop);
      }
    }
  }

  /**
   * @brief Method to merge an existing NP::ParticleSpec into the particle_spec
   * member inside the struct.
   *
   * @param new_particle_spec NP::ParticleSpec to merge into internal
   * particle_spec member.
   */
  void add_particle_spec(NP::ParticleSpec new_particle_spec);

  const NP::ParticleSpec &get_particle_spec();

private:
  NP::ParticleSpec particle_spec;
};

// Extern template declarations, so consumers do not re-instantiate what the
// library already provides.
extern template void
ParticleSpecBuilder::add_particle_prop<INT>(Properties<INT>, int, bool,
                                            const PropertiesMap);
extern template void
ParticleSpecBuilder::add_particle_prop<REAL>(Properties<REAL>, int, bool,
                                             const PropertiesMap);

} // namespace VANTAGE::Reactions

#endif

#ifndef REACTIONS_COMMON_MARKERS_H
#define REACTIONS_COMMON_MARKERS_H
#include "particle_properties_map.hpp"
#include "reactions/neso_particles_namespace_alias.hpp"
#include "transformation_wrapper.hpp"
#include "util_functors.hpp"

namespace VANTAGE::Reactions {

/**
 * @brief Marking strategy that selects only those particles in cells containing
 * some minimum number of particles
 *
 */
struct MinimumNPartInCellMarker : MarkingStrategy {

public:
  MinimumNPartInCellMarker() = delete;

  /**
   * @brief Constructor for MinimumNPartInCellMarker.
   *
   * @param min_npart Minimum number of particles in a cell.
   */
  MinimumNPartInCellMarker(INT min_npart);

  /**
   * @brief Helper function to construct a particle sub group that's generated
   * via application of a marking strategy that selects only those particles in
   * cells containing min_npart particles.
   *
   * @param particle_group The particle group to apply the marking strategy to.
   *
   * @return A shared pointer of a ParticleSubGroup that contains the selected
   * particles.
   */
  NP::ParticleSubGroupSharedPtr
  make_marker_subgroup_v(NP::ParticleSubGroupSharedPtr particle_group);

private:
  INT min_npart;
};

/**
 * @brief Marking strategy that selects only those particles with a panic flag >
 * 0
 *
 */
struct PanickedParticleMarker : MarkingStrategy {

public:
  PanickedParticleMarker() = delete;

  /**
   * @brief Constructor for PanickedParticleMarker.
   *
   * @param properties_map (Optional) A PropertiesMap object to be
   * used to remap the NP::Sym for the Panic property.
   */
  PanickedParticleMarker(const PropertiesMap properties_map = PropertiesMap());

  /**
   * @brief Helper function to construct a particle sub group that's generated
   * via application of a marking strategy that selects only those particles
   * that have panicked.
   *
   * @param particle_group The particle group to apply the marking strategy to.
   *
   * @return A shared pointer of a ParticleSubGroup that contains the selected
   * particles.
   */
  NP::ParticleSubGroupSharedPtr
  make_marker_subgroup_v(NP::ParticleSubGroupSharedPtr particle_group);

private:
  NP::Sym<INT> panic_sym;
};

/**
 * @brief Helper function to check if there are any panicked particles in a
 * particle group.
 *
 * @param particle_group The particle group that contains the particles to be
 * counted.
 * @param properties_map (Optional) A PropertiesMap object to be
 * used to remap the NP::Sym for the Panic property.
 *
 * @return Boolean to indicate if any panicked particles exist in the particle
 * group.
 */
bool panicked(NP::ParticleSubGroupSharedPtr particle_group,
              const PropertiesMap properties_map = PropertiesMap());

/**
 * @brief Trait detecting whether a type is a particle property symbol, i.e.
 * an instantiation of NP::Sym. Used by the comparison marker factories below
 * to distinguish scalar operands from property operands.
 *
 * @tparam TYPE The type to test
 */
template <typename TYPE>
struct is_particle_property : std::false_type {};

/**
 * @brief Specialisation: NP::Sym<VALUE> types are particle properties.
 *
 * @tparam VALUE Particle property value type
 */
template <typename VALUE>
struct is_particle_property<NP::Sym<VALUE>> : std::true_type {};

/**
 * @brief Construct a marking strategy that selects particles according to a
 * comparison between one component of a particle property and either a scalar
 * value or the corresponding component of another particle property.
 *
 * This is the generic form; the named comparison factories below (such as
 * make_less_than_marker) wrap it with the corresponding comparison functor
 * from util_functors.
 *
 * @tparam FUNCTOR Stateless comparison functor taking (value, operand) and
 * returning bool, e.g. util_functors::LessThan
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param base_name Prefix for the strategy's profiling name, e.g. "less_than:"
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against; in the latter case the component index applies to both properties
 * and the property name is appended to the profiling name
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles for which the comparison holds
 */
template <typename FUNCTOR, typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_comparison_marker(const std::string &base_name, NP::Sym<T> property,
                       OPERAND operand, int component = 0) {

  static_assert(
      is_particle_property<OPERAND>::value || std::is_arithmetic_v<OPERAND>,
      "Operand of a comparison marker must be a scalar value or an NP::Sym "
      "particle property");

  if constexpr (is_particle_property<OPERAND>::value) {
    // Property operand: read both properties per particle
    return make_direct_marking_strategy(
        base_name + property.name + ":" + operand.name,
        [=](auto lhs, auto rhs) {
          return FUNCTOR{}(lhs[component], rhs[component]);
        },
        NP::Access::read(property), NP::Access::read(operand));
  } else {
    // Scalar operand: capture the value, read one property per particle
    return make_direct_marking_strategy(
        base_name + property.name,
        [=](auto lhs) { return FUNCTOR{}(lhs[component], operand); },
        NP::Access::read(property));
  }
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is strictly less than a scalar value or another property's
 * component.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component < operand
 */
template <typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_less_than_marker(NP::Sym<T> property, OPERAND operand, int component = 0) {

  return make_comparison_marker<util_functors::LessThan>("less_than:", property,
                                                         operand, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is less than or equal to a scalar value or another property's
 * component.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component <= operand
 */
template <typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_less_than_or_equal_marker(NP::Sym<T> property, OPERAND operand,
                               int component = 0) {

  return make_comparison_marker<util_functors::LessThanOrEqualTo>(
      "less_than_or_equal:", property, operand, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is strictly greater than a scalar value or another property's
 * component.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component > operand
 */
template <typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_greater_than_marker(NP::Sym<T> property, OPERAND operand,
                         int component = 0) {

  return make_comparison_marker<util_functors::GreaterThan>(
      "greater_than:", property, operand, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is greater than or equal to a scalar value or another property's
 * component.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component >= operand
 */
template <typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_greater_than_or_equal_marker(NP::Sym<T> property, OPERAND operand,
                                  int component = 0) {

  return make_comparison_marker<util_functors::GreaterThanOrEqualTo>(
      "greater_than_or_equal:", property, operand, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is exactly equal to a scalar value or another property's
 * component.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component == operand
 */
template <typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_equal_to_marker(NP::Sym<T> property, OPERAND operand, int component = 0) {

  return make_comparison_marker<util_functors::EqualTo>("equal_to:", property,
                                                        operand, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is not equal to a scalar value or another property's component.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam OPERAND Type of the comparison operand: a scalar value, or a
 * particle property (NP::Sym)
 * @param property Particle property to compare against the operand
 * @param operand Scalar value, or particle property (NP::Sym), to compare
 * against
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component != operand
 */
template <typename T, typename OPERAND>
inline std::shared_ptr<MarkingStrategy>
make_not_equal_to_marker(NP::Sym<T> property, OPERAND operand,
                         int component = 0) {

  return make_comparison_marker<util_functors::NotEqualTo>(
      "not_equal_to:", property, operand, component);
}

} // namespace VANTAGE::Reactions

#endif

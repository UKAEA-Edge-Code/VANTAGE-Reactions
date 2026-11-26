#ifndef REACTIONS_TRANSFORM_WRAPPER_H
#define REACTIONS_TRANSFORM_WRAPPER_H
#include "reactions/neso_particles_namespace_alias.hpp"
#include <memory>

#include <vector>

#include "../reactions/neso_test_assert.hpp"
#include "profiling_base.hpp"
#include "util_functors.hpp"

namespace VANTAGE::Reactions {

/**
 * @brief Abstract base class for marking strategies. All marking strategies
 produce a NP::ParticleSubGroupSharedPtr from another
 NP::ParticleSubGroupSharedPtr using some selection criterion.
 *
 */
struct MarkingStrategy : ProfilingBase {

  /**
   * Create the marker sub group.
   *
   * @param particle_group Parent `NP::ParticleSubGroup` to create marker sub
   * group from.
   * @returns Marker sub group.
   */
  virtual NP::ParticleSubGroupSharedPtr
  make_marker_subgroup_v(NP::ParticleSubGroupSharedPtr particle_group);

  /**
   * Create the marker sub group. Specialisations should override
   * `make_marker_subgroup_v` instead of this method.
   *
   * @param particle_group Parent `NP::ParticleSubGroup` to create marker sub
   * group from.
   * @returns Marker sub group.
   */
  virtual NP::ParticleSubGroupSharedPtr
  make_marker_subgroup(NP::ParticleSubGroupSharedPtr particle_group);

  virtual ~MarkingStrategy() = default;
};

/**
 * @brief Helper function for generating shared pointers of marking strategies
 * by passing constructor arguments to individual derived classes
 *
 * @tparam MarkingStrategyDerived The class name of the derived class of
 * MarkingStrategy
 * @param args Argument pack to be passed to the constructor of
 * MarkingStrategyDerived
 * @return std::shared_ptr<MarkingStrategy>
 */
template <typename MarkingStrategyDerived, typename... ARGS>
inline std::shared_ptr<MarkingStrategy> make_marking_strategy(ARGS &&...args) {
  auto r =
      std::make_shared<MarkingStrategyDerived>(std::forward<ARGS>(args)...);
  return std::dynamic_pointer_cast<MarkingStrategy>(r);
}

/**
 * @brief Abstract base class for transformation strategies. All transformation
 * strategies take a NP::ParticleSubGroupSharedPtr and perform an arbitrary
 * transformation on it.
 */
struct TransformationStrategy : ProfilingBase {

  TransformationStrategy() = default;

  /**
   * This is the method that downstream specialisations of this class should
   * override. Callers of the transformation strategy should call the
   * `transform` method.
   *
   * @param target_subgroup NP::ParticleSubGroup to be transformed.
   */
  virtual void transform_v(NP::ParticleSubGroupSharedPtr target_subgroup);

  /**
   * This is the method which should be called by downstream code to apply a
   * transformation. This method internall calls `transform_v` to apply the
   * transformation. To implement a transformation in a specialisation class the
   * `transform_v` method should be overridden.
   *
   * @param target_subgroup NP::ParticleSubGroup to be transformed.
   */
  virtual void transform(NP::ParticleSubGroupSharedPtr target_subgroup);

  virtual ~TransformationStrategy() = default;
};

/**
 * @brief Helper function for generating shared pointers of transformation
 * strategies by passing constructor arguments to individual derived classes
 *
 * @tparam TransformationStrategyDerived The class name of the derived class of
 * TransformationStrategy
 * @param args Argument pack to be passed to the constructor of
 * TransformationStrategyDerived
 * @return std::shared_ptr<TransformationStrategy>
 */
template <typename TransformationStrategyDerived, typename... ARGS>
inline std::shared_ptr<TransformationStrategy>
make_transformation_strategy(ARGS &&...args) {
  auto r = std::make_shared<TransformationStrategyDerived>(
      std::forward<ARGS>(args)...);
  return std::dynamic_pointer_cast<TransformationStrategy>(r);
}

/**
 * @brief Wrapper class containing a marking and a transformation strategy to be
 * applied to a NP::ParticleGroup. Its responsibility is to apply the two
 * strategies in order to transform those particles in a NP::ParticleGroup that
 * satisfy some condition.
 *
 */
struct TransformationWrapper {

  TransformationWrapper() = delete;

  /**
   * @brief Constructor for TransformationWrapper.
   *
   * @param marking_strategy A vector of shared pointers of MarkingStrategy
   * objects.
   * @param transformation_strategy A shared pointer of a
   * TransformationStrategy.
   */
  TransformationWrapper(
      std::vector<std::shared_ptr<MarkingStrategy>> marking_strategy,
      std::shared_ptr<TransformationStrategy> transformation_strategy);

  /**
   * \overload
   * @brief Constructor for TransformationWrapper that only sets the
   * transformation strategy.
   *
   * @param transformation_strategy A shared pointer of a
   * TransformationStrategy.
   */
  TransformationWrapper(
      std::shared_ptr<TransformationStrategy> transformation_strategy);

  /**
   * @brief Applies the marking and transformation strategies to a given
   * NP::ParticleGroup or NP::ParticleSubGroup, transforming those particles
   * that satisfy some condition.
   *
   * @param target NP::ParticleGroup or NP::ParticleSubGroup to transform
   */
  template <typename PARENT> void transform(std::shared_ptr<PARENT> target) {

    this->transform(target, -1);
  }

  /**
   * @brief Applies the marking and transformation strategies to a given
   * NP::ParticleGroup or NP::ParticleSubGroup, transforming those particles
   * that satisfy some condition in a given cell.
   *
   * @param target NP::ParticleGroup or NP::ParticleSubGroup to transform
   * @param cell_id Local cell id index to restrict the transformation to
   */
  template <typename PARENT>
  void transform(std::shared_ptr<PARENT> target, int cell_id) {

    this->transform(target, cell_id, cell_id + 1);
  }
  /**
   * @brief Applies the marking and transfomation strategies to a given
   * NP::ParticleGroup, transforming those particle that satisfy some condition
   * in a given block of cells.
   *
   * @param target NP::ParticleGroup to transform
   * @param cell_id_start Local cell id block start index to restrict the
   * transformation to
   * @param cell_id_end Local cell id block end index to restrict the
   * transformation to
   */
  template <typename PARENT>
  void transform(std::shared_ptr<PARENT> target, int cell_id_start,
                 int cell_id_end) {

    NP::ParticleSubGroupSharedPtr marker_subgroup;
    if (cell_id_start >= 0) {

      size_t cell_num;

      if constexpr (std::is_same<NP::ParticleGroup, PARENT>::value) {
        cell_num = target->domain->mesh->get_cell_count();
      } else {

        cell_num = get_particle_group(target)->domain->mesh->get_cell_count();
      }
      NESOASSERT(
          cell_id_start < cell_num,
          "Transformation wrapper transform called with cell id out of range");
      NESOASSERT(
          cell_id_end < cell_num + 1,
          "Transformation wrapper transform called with cell id out of range");
      NESOASSERT(cell_id_start < cell_id_end,
                 "Transformation wrapper transform called with cell_id_end not "
                 "strictly greater than cell_id_start");
      marker_subgroup = particle_sub_group(target, cell_id_start, cell_id_end);
    } else {
      marker_subgroup = particle_sub_group(target);
    }

    for (auto &strat : this->marking_strat) {
      marker_subgroup = strat->make_marker_subgroup(marker_subgroup);
    }

    this->transformation_strat->transform(marker_subgroup);
  }
  /**
   * @brief Add marking strategy to transfomation wrapper, adding its condition
   * to the wrapper.
   *
   * @param marking_strategy Strategy to be added
   */
  void add_marking_strategy(std::shared_ptr<MarkingStrategy> marking_strategy);

  virtual ~TransformationWrapper() = default;

private:
  std::vector<std::shared_ptr<MarkingStrategy>> marking_strat;
  std::shared_ptr<TransformationStrategy> transformation_strat;
};

/**
 * @brief SYCL CRTP base marking strategy host type. Each derived type should be
 * paired with a device type derived from MarkingFunctionWrapperBase which
 * contains only device copyable types.
 *
 * @tparam MarkingStrategyDerived CRTP template argument
 */
template <typename MarkingStrategyDerived>
struct MarkingStrategyBase : MarkingStrategy {

  MarkingStrategyBase() = default;

  /**
   * @brief Constructor for MarkingStrategyBase.
   *
   * @param required_dats_real_read Standard vector of NP::Sym<REAL>s
   * representing those real-valued NESO-Particles ParticleDats to be passed to
   * device type for determining marking function return
   * @param required_dats_int_read Standard vector of NP::Sym<INT>s
   * representing those integer-valued NESO-Particles ParticleDats to be passed
   * to device type for determining marking function return
   */
  MarkingStrategyBase(const std::vector<NP::Sym<REAL>> required_dats_real_read,
                      const std::vector<NP::Sym<INT>> required_dats_int_read)
      : required_particle_dats_real(required_dats_real_read),
        required_particle_dats_int(required_dats_int_read) {}

  NP::ParticleSubGroupSharedPtr make_marker_subgroup_v(
      NP::ParticleSubGroupSharedPtr particle_sub_group) override {

    NESOASSERT(particle_sub_group != nullptr,
               "Passing nullptr for particle_sub_group argument!");

    const auto &underlying = static_cast<MarkingStrategyDerived &>(*this);
    auto device_type = underlying.get_device_data();

    auto marker_subgroup = NP::particle_sub_group(
        particle_sub_group,
        [=](auto req_reals, auto req_ints) {
          return device_type.marking_condition(req_reals, req_ints);
        },
        NP::Access::read(
            NP::sym_vector<REAL>(particle_sub_group->get_particle_group(),
                                 this->required_particle_dats_real)),
        NP::Access::read(
            NP::sym_vector<INT>(particle_sub_group->get_particle_group(),
                                this->required_particle_dats_int)));
    return marker_subgroup;
  }

private:
  std::vector<NP::Sym<REAL>>
      required_particle_dats_real; //!< vector of symbols associated with
                                   //!< real-valued read-only ParticleDats
                                   //!< needed to determine which particles get
                                   //!< marked
  std::vector<NP::Sym<INT>>
      required_particle_dats_int; //!< vector of symbols associated with
                                  //!< integer-valued read-only ParticleDats
                                  //!< needed to determine which particles get
                                  //!< marked
};

/**
 * @brief Device type associated with classes derived from MarkingStrategyBase.
 * Classes derived from this and other device types should never be
 * constructable outside of their corresponding host type.
 *
 * @tparam MarkingFunctionWrapperDerived CRTP template argument
 */
template <typename MarkingFunctionWrapperDerived>
struct MarkingFunctionWrapperBase {

  MarkingFunctionWrapperBase() = default;

  /**
   * @brief Marking condition applied particle-by-particle. To be overriden by
   * the derived function following SYCL CRTP.
   *
   * @param real_vars Read-only accessor to a list of real-valued ParticleDats.
   * Use real_vars.at(v_idx,c_idx) to access the c_idx-th component of v_idx-th
   * NP::ParticleDat in the list
   * @param int_vars  Accessor to a list of integer-valued
   * ParticleDats. Use int_vars.at(v_idx,c_idx) to access the c_idx-th component
   * of v_idx-th NP::ParticleDat in the list
   * @return bool The return value of the marking_condition function on the
   * derived type.
   */
  bool marking_condition(NP::Access::SymVector::Read<REAL> &real_vars,
                         NP::Access::SymVector::Read<INT> &int_vars) const {
    const auto &underlying =
        static_cast<const MarkingFunctionWrapperDerived &>(*this);

    return underlying.marking_condition(real_vars, int_vars);
  }
};

/**
 * @brief Direct marking strategy, providing an escape hatch to the
 * NESO-Particles subgroup constructor interface, and acting as a closure in
 * everything other than the iteration set
 *
 * @tparam KERNEL The NESO-Particle subgroup construction lambda kernel, should
 * return a bool
 * @tparam ARGS Variadic arguments for the NESO-Particle kernel (access
 * descriptors)
 */
template <typename KERNEL, typename... ARGS>
struct MarkingStrategyDirect : MarkingStrategy {

  MarkingStrategyDirect() = default;

  /**
   * @brief Constructor for the direct marking strategy
   *
   * @param name Name of the marking strategy (for profiling)
   * @param kernel Body of the NESO-Particles marking function
   * @param args Accessor arguments for the NP marking function
   */
  MarkingStrategyDirect(const std::string &name, KERNEL &&kernel,
                        ARGS &&...args)
      : stored_args(std::forward_as_tuple(std::forward<ARGS>(args)...)),
        kernel(std::forward<KERNEL>(kernel)), name(name) {}

  NP::ParticleSubGroupSharedPtr
  make_marker_subgroup_v(NP::ParticleSubGroupSharedPtr target) override {

    NESOASSERT(target != nullptr,
               "Passing nullptr for particle_sub_group argument!");

    return std::apply(
        [&](auto &&...args) {
          return particle_sub_group(target, this->kernel,
                                    std::forward<decltype(args)>(args)...);
        },
        this->stored_args);
  }

  virtual std::string get_profiling_name() override { return this->name; }

private:
  std::string name;
  std::tuple<ARGS...> stored_args;
  KERNEL kernel;
};

/**
 * @brief Helper function for constructing a direct MarkingStrategy shared ptr
 *
 */
template <typename KERNEL, typename... ARGS>
inline std::shared_ptr<MarkingStrategy>
make_direct_marking_strategy(std::string &&name, KERNEL &&kernel,
                             ARGS &&...args) {
  auto r = std::make_shared<MarkingStrategyDirect<KERNEL, ARGS...>>(
      std::forward<std::string>(name), std::forward<KERNEL>(kernel),
      std::forward<ARGS>(args)...);
  return std::dynamic_pointer_cast<MarkingStrategy>(r);
}

/**
 * @brief Direct transformation strategy, providing an escape hatch to the
 * NESO-Particles loop constructor interface, and acting as a closure in
 * everything other than the iteration set
 *
 * @tparam KERNEL The NESO-Particle loop construction lambda kernel
 * @tparam ARGS Variadic arguments for the NESO-Particle kernel (access
 * descriptors)
 */
template <typename KERNEL, typename... ARGS>
struct TransformationStrategyDirect : TransformationStrategy {

  TransformationStrategyDirect() = default;

  /**
   * @brief Constructor for the direct transformation strategy
   *
   * @param name Name of the transformation strategy - used as the loop name and
   * for profiling
   * @param kernel Body of the NESO-Particles loop function
   * @param args Accessor arguments for the NP loop function
   */
  TransformationStrategyDirect(std::string &&name, KERNEL &&kernel,
                               ARGS &&...args)
      : loop_name(std::forward<std::string>(name)),
        stored_args(std::forward_as_tuple(std::forward<ARGS>(args)...)),
        kernel(std::forward<KERNEL>(kernel)) {}

  void transform_v(NP::ParticleSubGroupSharedPtr target) override {

    NESOASSERT(target != nullptr,
               "Passing nullptr for particle_sub_group argument!");

    NP::ParticleLoopSharedPtr loop = std::apply(
        [&](auto &&...args) {
          return particle_loop(this->loop_name, target, this->kernel,
                               std::forward<decltype(args)>(args)...);
        },
        this->stored_args);
    loop->execute();
  }

  virtual std::string get_profiling_name() override { return this->loop_name; }

private:
  std::string loop_name;
  std::tuple<ARGS...> stored_args;
  KERNEL kernel;
};

/**
 * @brief Helper function for construcing a direct transformation strategy
 *
 */
template <typename KERNEL, typename... ARGS>
inline std::shared_ptr<TransformationStrategy>
make_direct_transformation_strategy(std::string &&name, KERNEL &&kernel,
                                    ARGS &&...args) {
  auto r = std::make_shared<TransformationStrategyDirect<KERNEL, ARGS...>>(
      std::forward<std::string>(name), std::forward<KERNEL>(kernel),
      std::forward<ARGS>(args)...);
  return std::dynamic_pointer_cast<TransformationStrategy>(r);
}

/**
 * @brief Transformation strategy allowing for an arbitrary lambda function to
 * be applied to a particle subgroup
 *
 * @tparam LAMBDA the function object class
 */
template <typename LAMBDA>
struct TransformationStrategyLambda : TransformationStrategy {

  TransformationStrategyLambda() = default;

  /**
   * @brief TransformationStrategyLambda constructor
   *
   * @param name Name of the transformation strategy (for profiling)
   * @param lambda Function object to be applied to passed particle subgroups
   */
  TransformationStrategyLambda(std::string name, LAMBDA &&lambda)
      : name(name), stored_lambda(std::forward<LAMBDA>(lambda)) {}

  void transform_v(NP::ParticleSubGroupSharedPtr target) override {

    NESOASSERT(target != nullptr,
               "Passing nullptr for particle_sub_group argument!");

    this->stored_lambda(target);
  }

  virtual std::string get_profiling_name() override { return this->name; }

private:
  std::string name;
  LAMBDA stored_lambda;
};

/**
 * @brief Helper function for constructing TransformationStrategy shared ptrs
 * from lambda transformation strategies
 *
 */
template <typename LAMBDA>
inline std::shared_ptr<TransformationStrategy>
make_lambda_transformation_strategy(std::string &&name, LAMBDA &&lambda) {

  auto r = std::make_shared<TransformationStrategyLambda<LAMBDA>>(
      std::forward<std::string>(name), std::forward<LAMBDA>(lambda));
  return std::dynamic_pointer_cast<TransformationStrategy>(r);
}

/**
 * @brief Construct a marking strategy that selects particles according to a
 * comparison between one component of a particle property and a threshold
 * value.
 *
 * This is the generic form; the named comparison factories below (such as
 * make_less_than_marker) wrap it with the corresponding comparison functor
 * from util_functors.
 *
 * @tparam FUNCTOR Stateless comparison functor taking (value, threshold) and
 * returning bool, e.g. util_functors::LessThan
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the threshold value
 * @param base_name Prefix for the strategy's profiling name, e.g. "less_than:"
 * @param property Particle property to compare against the threshold
 * @param threshold Threshold value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles for which the comparison holds
 */
template <typename FUNCTOR, typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_comparison_marker(const std::string &base_name, NP::Sym<T> property,
                       VALUE threshold, int component = 0) {

  return make_direct_marking_strategy(
      base_name + property.name,
      [=](auto value) { return FUNCTOR{}(value[component], threshold); },
      NP::Access::read(property));
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is strictly less than a threshold value.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the threshold value
 * @param property Particle property to compare against the threshold
 * @param threshold Threshold value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component < threshold
 */
template <typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_less_than_marker(NP::Sym<T> property, VALUE threshold, int component = 0) {

  return make_comparison_marker<util_functors::LessThan>("less_than:",
                                                         property, threshold,
                                                         component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is less than or equal to a threshold value.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the threshold value
 * @param property Particle property to compare against the threshold
 * @param threshold Threshold value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component <= threshold
 */
template <typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_less_than_or_equal_marker(NP::Sym<T> property, VALUE threshold,
                               int component = 0) {

  return make_comparison_marker<util_functors::LessThanOrEqualTo>(
      "less_than_or_equal:", property, threshold, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is strictly greater than a threshold value.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the threshold value
 * @param property Particle property to compare against the threshold
 * @param threshold Threshold value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component > threshold
 */
template <typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_greater_than_marker(NP::Sym<T> property, VALUE threshold,
                         int component = 0) {

  return make_comparison_marker<util_functors::GreaterThan>("greater_than:",
                                                            property, threshold,
                                                            component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is greater than or equal to a threshold value.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the threshold value
 * @param property Particle property to compare against the threshold
 * @param threshold Threshold value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component >= threshold
 */
template <typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_greater_than_or_equal_marker(NP::Sym<T> property, VALUE threshold,
                                  int component = 0) {

  return make_comparison_marker<util_functors::GreaterThanOrEqualTo>(
      "greater_than_or_equal:", property, threshold, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is exactly equal to a value.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the comparison value
 * @param property Particle property to compare against the value
 * @param value Value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component == value
 */
template <typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_equal_to_marker(NP::Sym<T> property, VALUE value, int component = 0) {

  return make_comparison_marker<util_functors::EqualTo>("equal_to:", property,
                                                        value, component);
}

/**
 * @brief Construct a marking strategy selecting particles whose property
 * component is not equal to a value.
 *
 * @tparam T Particle property value type, e.g. REAL or INT
 * @tparam VALUE Type of the comparison value
 * @param property Particle property to compare against the value
 * @param value Value for the comparison
 * @param component Index of the property component to compare (default 0)
 * @return std::shared_ptr<MarkingStrategy> Marking strategy selecting the
 * particles with property component != value
 */
template <typename T, typename VALUE>
inline std::shared_ptr<MarkingStrategy>
make_not_equal_to_marker(NP::Sym<T> property, VALUE value, int component = 0) {

  return make_comparison_marker<util_functors::NotEqualTo>("not_equal_to:",
                                                           property, value,
                                                           component);
}

// Extern template declarations, so consumers do not re-instantiate what the
// library already provides.
// Hidden from Doxygen: it cannot match these to the class member template
// (namespace-qualified NP:: arguments), so it emits them as namespace-scope
// entries that Breathe/Sphinx fail to parse ("Expected '<' after 'template'")
// and the docs build treats warnings as errors.
/// \cond
extern template void TransformationWrapper::transform<NP::ParticleGroup>(
    std::shared_ptr<NP::ParticleGroup>);
extern template void TransformationWrapper::transform<NP::ParticleGroup>(
    std::shared_ptr<NP::ParticleGroup>, int);
extern template void TransformationWrapper::transform<NP::ParticleGroup>(
    std::shared_ptr<NP::ParticleGroup>, int, int);
extern template void TransformationWrapper::transform<NP::ParticleSubGroup>(
    std::shared_ptr<NP::ParticleSubGroup>);
extern template void TransformationWrapper::transform<NP::ParticleSubGroup>(
    std::shared_ptr<NP::ParticleSubGroup>, int);
extern template void TransformationWrapper::transform<NP::ParticleSubGroup>(
    std::shared_ptr<NP::ParticleSubGroup>, int, int);
/// \endcond
} // namespace VANTAGE::Reactions

#endif

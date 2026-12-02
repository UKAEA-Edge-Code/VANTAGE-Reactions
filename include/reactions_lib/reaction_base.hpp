#ifndef REACTIONS_REACTION_BASE_H
#define REACTIONS_REACTION_BASE_H
#include "../reactions/neso_particles_namespace_alias.hpp"
#include "../reactions/neso_test_assert.hpp"
#include "data_calculator.hpp"
#include "particle_properties_map.hpp"
#include "profiling_base.hpp"
#include "reaction_data.hpp"
#include "reaction_kernels.hpp"
#include "utils.hpp"
#include <array>
#include <cstring>

#include <type_traits>

#include <vector>

namespace VANTAGE::Reactions {

/**
 * @brief Abstract base class for reactions. All reactions operate on
 * particles in a NP::ParticleSubGroup in a given cell and modify the
 * NP::ParticleSubGroup and, depending on the reaction, produce and
 * process descendants.
 */
struct AbstractReaction : ProfilingBase {
  /**
   * @brief Constructor for AbstractReaction.
   *
   * @param sycl_target Compute device used by the instance. This must be the
   * same sycl_target that is assigned to the NP::ParticleGroup that the
   * Reaction is to be applied to.
   * @param properties_map (Optional) A PropertiesMap object to be
   * used when remapping property names (weight and total_reaction_rate).
   */
  AbstractReaction(NP::SYCLTargetSharedPtr sycl_target,
                   const PropertiesMap properties_map = PropertiesMap());

  virtual ~AbstractReaction() = default;

  /**
   * @brief Virtual functions to be overidden by an implementation in a derived
   * struct.
   */
  virtual void
  calculate_rates_v(NP::ParticleSubGroupSharedPtr particle_sub_group,
                    INT cell_idx_start, INT cell_idx_end) = 0;

  /**
   *  Specialisations should override calculate_rates_v not calculate_rates.
   */
  virtual void calculate_rates(NP::ParticleSubGroupSharedPtr particle_sub_group,
                               INT cell_idx_start, INT cell_idx_end);

  virtual void apply_v(NP::ParticleSubGroupSharedPtr particle_sub_group,
                       INT cell_idx_start, INT cell_idx_end, double dt,
                       NP::ParticleGroupSharedPtr child_group,
                       bool full_weight = false) = 0;

  /**
   *  Specialisations should override apply_v not apply.
   */
  virtual void apply(NP::ParticleSubGroupSharedPtr particle_sub_group,
                     INT cell_idx_start, INT cell_idx_end, double dt,
                     NP::ParticleGroupSharedPtr child_group,
                     bool full_weight = false);

  virtual std::vector<INT> get_in_states() { return std::vector<INT>{0}; }

  virtual std::vector<INT> get_out_states() { return std::vector<INT>{0}; }

  virtual void flush_buffer(size_t buffer_size) = 0;
  virtual void flush_weight_buffer(size_t buffer_size) = 0;

  virtual void flush_pre_req_data() = 0;

  /**
   * @brief Set the maximum size for data buffers on this reaction
   *
   * @param max_size Maximum size (per dimension) of data buffers on this
   * reaction
   */
  void set_max_buffer_size(size_t max_size) {
    this->max_buffer_size = max_size;
  }

  const NP::Sym<REAL> &get_weight_sym() const { return weight_sym; }

  void set_weight_sym(const NP::Sym<REAL> &weight_sym) {
    this->weight_sym = weight_sym;
  }

protected:
  /**
   * @brief Setters and getters for private members.
   */

  const NP::Sym<REAL> &get_total_reaction_rate() { return total_reaction_rate; }

  void set_total_reaction_rate(const NP::Sym<REAL> &total_reaction_rate) {
    this->total_reaction_rate = total_reaction_rate;
  }

  const NP::LocalArraySharedPtr<REAL> &get_device_rate_buffer() {
    return this->device_rate_buffer;
  }

  const NP::LocalArraySharedPtr<REAL> &get_device_weight_buffer() {
    return this->device_weight_buffer;
  }
  void set_device_weight_buffer(
      NP::LocalArraySharedPtr<REAL> &device_weight_buffer) {
    this->device_weight_buffer = device_weight_buffer;
  }
  const size_t &get_device_rate_buffer_size() {
    return this->device_rate_buffer->size;
  }

  void
  set_device_rate_buffer(NP::LocalArraySharedPtr<REAL> &device_rate_buffer) {
    this->device_rate_buffer = device_rate_buffer;
  }

  const NP::SYCLTargetSharedPtr &get_sycl_target() {
    return sycl_target_stored;
  }

  const NP::NDLocalArraySharedPtr<REAL, 2> &get_pre_req_data() {
    return pre_req_data;
  }

  void set_pre_req_data(NP::NDLocalArraySharedPtr<REAL, 2> &pre_req_data) {
    this->pre_req_data = pre_req_data;
  }

  size_t get_max_buffer_size() { return this->max_buffer_size; }

private:
  NP::Sym<REAL> total_reaction_rate;
  NP::LocalArraySharedPtr<REAL> device_rate_buffer;
  NP::LocalArraySharedPtr<REAL> device_weight_buffer;
  NP::SYCLTargetSharedPtr sycl_target_stored;
  NP::NDLocalArraySharedPtr<REAL, 2>
      pre_req_data; //!< Real-valued local matrix for storing
                    //!< any pre-requisite data relating to a
                    //!< derived reaction.
  NP::Sym<REAL> weight_sym;
  size_t max_buffer_size; //!< max buffer size for data on the reactions object
};

/**
 * @brief Calculator-independent template implementation base for linear
 * reactions. Specifically meant for reactions that only involve a single
 * particle at the start of the reaction. A thinner implementation version of
 * LinearReactionBase (the open-ended DataCalculator template parameter is
 * omitted here).
 *
 * @tparam num_products_per_parent The number of products produced per parent
 * by the derived linear reaction.
 * @tparam REACTION_DATA_T typename for reaction_data constructor argument
 * @tparam REACTION_KERNELS_T template class for reaction_kernels constructor
 * argument
 */
template <int num_products_per_parent, typename REACTION_DATA_T,
          typename REACTION_KERNELS_T>
struct LinearReactionBaseImpl : public AbstractReaction {
  static_assert(
      is_loop_reaction_data<REACTION_DATA_T,
                            SingleReactionDataArgumentPack>::value,
      "Linear reaction rates require zero-input AbstractReactionData with "
      "SingleReactionDataArgumentPack and std::array<REAL, DIM> output.");
  static_assert(REACTION_DATA_T::DIM == 1,
                "Linear reaction rates require scalar data (DIM == 1).");
  static_assert(
      is_single_reaction_kernel<REACTION_KERNELS_T>::value,
      "Linear reaction kernels must derive from ReactionKernelsBase.");
  static_assert(REACTION_KERNELS_T::NUM_PRODUCTS == num_products_per_parent,
                "Linear reaction and kernel product counts must agree.");

  /**
   * @brief Constructor for LinearReactionBaseImpl.
   *
   * @param sycl_target Compute device used by the instance.
   * @param in_state Integer specifying the ID of the species on
   * which the derived reaction is acting on.
   * @param out_states Array of integers specifying the species IDs of the
   * descendants produced by the derived reaction.
   * @param reaction_data REACTION_DATA_T object defining the reaction rate
   * (used in calculate_rates)
   * @param reaction_kernels REACTION_KERNELS_T object defining the properties
   * of the products and the feedback on the parent particle and fields (used in
   * apply)
   * @param properties_map (Optional) A PropertiesMap object to be
   * used when remapping property names (weight and total_reaction_rate).
   */
  LinearReactionBaseImpl(NP::SYCLTargetSharedPtr sycl_target, INT in_state,
                         std::array<INT, num_products_per_parent> out_states,
                         REACTION_DATA_T reaction_data,
                         REACTION_KERNELS_T reaction_kernels,
                         const PropertiesMap properties_map = PropertiesMap())
      : AbstractReaction(sycl_target, properties_map), in_state(in_state),
        out_states(out_states), reaction_data(reaction_data),
        reaction_kernels(reaction_kernels) {
    auto reaction_data_buffer = this->reaction_data;
    auto reaction_kernel_buffer = this->reaction_kernels;

    this->calculate_rates_int_syms =
        reaction_data_buffer.get_arg_pack().required_int_props.to_sym_vector();

    this->calculate_rates_real_syms =
        reaction_data_buffer.get_arg_pack().required_real_props.to_sym_vector();

    this->apply_int_syms = reaction_kernel_buffer.get_arg_pack()
                               .required_int_props.to_sym_vector();

    this->apply_real_syms = reaction_kernel_buffer.get_arg_pack()
                                .required_real_props.to_sym_vector();

    auto descendant_matrix_spec =
        reaction_kernel_buffer.get_descendant_matrix_spec();

    this->descendant_particles = std::make_shared<NP::DescendantProducts>(
        this->get_sycl_target(), descendant_matrix_spec,
        num_products_per_parent);
  }

  /**
   * @brief Calculates the reaction rates for all particles in the given
   * particle sub group and cell cell block. Stores the total rate for all
   * particles within a property assigned to each particle (all particles know
   * the total reaction rate) and stores the rate for each particle within a
   * buffer.
   *
   * @param particle_sub_group A NP::ParticleSubGroupSharedPtr that contains
   * particles with the relevant species ID out of the full NP::ParticleGroup
   * @param cell_idx_start The id of the first cell over which to run the
   * principle NP::ParticleLoop to calculate reaction rates.
   * @param cell_idx_end The cell id up to which to run the rate loop over
   */
  void calculate_rates_v(NP::ParticleSubGroupSharedPtr particle_sub_group,
                         INT cell_idx_start, INT cell_idx_end) override {
    NESOASSERT(particle_sub_group != nullptr,
               "particle_sub_group passed to calculate_rates_v must not be "
               "null.");
    auto sycl_target_stored = this->get_sycl_target();
    // The ->get_particle_group() is temporary since NP::ParticleSubGroup
    // doesn't have a sycl_target member
    NESOASSERT(particle_sub_group->get_particle_group()->sycl_target ==
                   sycl_target_stored,
               "sycl_target assigned to particle_group is not the same as "
               "the sycl_target passed to Reaction object...");

    auto reaction_data_on_device = this->reaction_data.get_on_device_obj();

    this->blockwise_flush_buffer(particle_sub_group, cell_idx_start,
                                 cell_idx_end);
    auto device_rate_buffer = this->get_device_rate_buffer();
    auto device_weight_buffer = this->get_device_weight_buffer();

    constexpr auto data_dim = REACTION_DATA_T::get_dim();

    auto weight_loop = particle_loop(
        "store_weights_loop", particle_sub_group,
        [=](auto particle_index, auto weight, auto weight_buffer) {
          INT current_count = particle_index.get_loop_linear_index();
          weight_buffer[current_count] =
              weight[0]; // store the particle weight before the application
                         // of any kernels in case we need to know the total
                         // weight of the particle before any reactions are
                         // applied
        },
        NP::Access::read(NP::ParticleLoopIndex{}),
        NP::Access::read(this->get_weight_sym()),
        NP::Access::write(device_weight_buffer));

    weight_loop->execute(cell_idx_start, cell_idx_end);

    auto rate_loop = particle_loop(
        "calc_data_loop", particle_sub_group,
        [=](auto particle_index, auto req_int_props, auto req_real_props,
            auto tot_rate, auto buffer, auto kernel) {
          INT current_count = particle_index.get_loop_linear_index();
          auto accessors = SingleReactionDataAccessors{
              particle_index, req_int_props, req_real_props};
          std::array<REAL, data_dim> rate =
              reaction_data_on_device.calc_data(accessors, kernel);
          buffer[current_count] = rate[0];
          tot_rate[0] += rate[0];
        },
        NP::Access::read(NP::ParticleLoopIndex{}),
        NP::Access::write(NP::sym_vector<INT>(particle_sub_group,
                                              this->calculate_rates_int_syms)),
        NP::Access::read(NP::sym_vector<REAL>(particle_sub_group,
                                              this->calculate_rates_real_syms)),
        NP::Access::write(this->get_total_reaction_rate()),
        NP::Access::write(device_rate_buffer),
        NP::Access::read(this->reaction_data.get_rng_kernel()));

    rate_loop->execute(cell_idx_start, cell_idx_end);

    return;
  }

  /**
   * @brief Creates and processes any descendant products from the reaction
   * and modifies the appropriate background fields and/or parent particle
   * properties based on a weight modification calculation that utilises
   * results from calculate_rates(...)
   *
   * @param particle_sub_group NP::ParticleSubGroupSharedPtr that contains
   * particles with the relevant species ID out of the full NP::ParticleGroup
   * @param cell_idx_start The id of the first cell over which to run the
   * principle NP::ParticleLoop to determine the effect of reactions.
   * @param cell_idx_end The cell id up to which to run the product loop over
   * @param dt The current time step size.
   * @param child_group NP::ParticleGroupSharedPtr that contains a particle
   * group into which descendants are placed after generation.
   * @param full_weight If true, will consume the full weight of the particles,
   * regardless of timestep
   */
  void apply_v(NP::ParticleSubGroupSharedPtr particle_sub_group,
               INT cell_idx_start, INT cell_idx_end, double dt,
               NP::ParticleGroupSharedPtr child_group,
               bool full_weight = false) override {
    NESOASSERT(particle_sub_group != nullptr,
               "particle_sub_group passed to apply_v must not be null.");
    NESOASSERT(child_group != nullptr,
               "child_group passed to apply_v must not be null.");
    auto sycl_target_stored = this->get_sycl_target();
    // The ->get_particle_group() is temporary since NP::ParticleSubGroup
    // doesn't have a sycl_target member
    NESOASSERT(particle_sub_group->get_particle_group()->sycl_target ==
                   sycl_target_stored,
               "sycl_target assigned to particle_group is not the same as "
               "the sycl_target passed to Reaction object...");
    NESOASSERT(child_group->sycl_target == sycl_target_stored,
               "sycl_target assigned to child_group is not the same as "
               "the sycl_target passed to Reaction object...");

    auto device_rate_buffer = this->get_device_rate_buffer();
    auto device_weight_buffer = this->get_device_weight_buffer();

    auto reaction_kernel_on_device = this->reaction_kernels.get_on_device_obj();

    std::array<INT, num_products_per_parent> out_states_arr = this->out_states;
    this->blockwise_flush_pre_req_data(particle_sub_group, cell_idx_start,
                                       cell_idx_end);

    auto pre_req_data = this->get_pre_req_data();
    this->fill_pre_req_data(pre_req_data, particle_sub_group, cell_idx_start,
                            cell_idx_end);
    auto loop = particle_loop(
        "descendant_products_loop", particle_sub_group,
        [=](auto descendant_particle, auto particle_index, auto req_int_props,
            auto req_real_props, auto rate_buffer, auto pre_req_data,
            auto weight_buffer, auto total_reaction_rate) {
          INT current_count = particle_index.get_loop_linear_index();
          REAL rate = rate_buffer.at(current_count);
          REAL initial_weight = weight_buffer.at(current_count);
          REAL total_rate = total_reaction_rate.at(0);

          REAL max_weight =
              (total_rate > 0.0) ? initial_weight * (rate / total_rate) : 0.0;
          REAL modified_weight =
              full_weight ? max_weight : NP::Kernel::min(dt * rate, max_weight);

          if (modified_weight > 0.0) {
            REAL modified_dt = modified_weight / rate;
            for (int childx = 0; childx < num_products_per_parent; childx++) {

              descendant_particle.set_parent(particle_index, childx);
            }

            auto accessors = SingleReactionKernelAccessors{
                particle_index, req_int_props, req_real_props,
                descendant_particle, pre_req_data};
            reaction_kernel_on_device.scattering_kernel(
                modified_weight, accessors, out_states_arr, modified_dt);
            reaction_kernel_on_device.weight_kernel(
                modified_weight, accessors, out_states_arr, modified_dt);
            reaction_kernel_on_device.transformation_kernel(
                modified_weight, accessors, out_states_arr, modified_dt);
            reaction_kernel_on_device.feedback_kernel(
                modified_weight, accessors, out_states_arr, modified_dt);
          }
        },
        NP::Access::write(this->descendant_particles),
        NP::Access::read(NP::ParticleLoopIndex{}),
        NP::Access::write(
            NP::sym_vector<INT>(particle_sub_group, this->apply_int_syms)),
        NP::Access::write(
            NP::sym_vector(particle_sub_group, this->apply_real_syms)),
        NP::Access::read(device_rate_buffer),
        NP::Access::read(this->get_pre_req_data()),
        NP::Access::read(device_weight_buffer),
        NP::Access::read(this->get_total_reaction_rate()));

    INT npart_block = 0;
    for (INT cx = cell_idx_start; cx < cell_idx_end; cx++) {
      npart_block += particle_sub_group->get_npart_cell(cx);
    }

    this->descendant_particles->reset(npart_block);

    loop->execute(cell_idx_start, cell_idx_end);

    child_group->add_particles_local(this->descendant_particles,
                                     particle_sub_group->get_particle_group());

    return;
  }

  /**
   * @brief Creates an empty rate buffer of a specified size
   *
   * @param buffer_size Size of the empty buffer that needs to be created and
   * stored.
   */
  void flush_buffer(size_t buffer_size) override {
    auto empty_device_rate_buffer = std::make_shared<NP::LocalArray<REAL>>(
        AbstractReaction::get_sycl_target(), buffer_size, 0);
    AbstractReaction::set_device_rate_buffer(empty_device_rate_buffer);
  }

  /**
   * @brief Creates an empty weight buffer of a specified size
   *
   * @param buffer_size Size of the empty buffer that needs to be created and
   * stored.
   */
  void flush_weight_buffer(size_t buffer_size) override {
    auto empty_device_buffer = std::make_shared<NP::LocalArray<REAL>>(
        AbstractReaction::get_sycl_target(), buffer_size, 0);
    AbstractReaction::set_device_weight_buffer(empty_device_buffer);
  }
  /**
   * @brief Flushes the rate and weight buffers blockwise, allocating extra
   * memory if necessary.
   *
   * @param particle_sub_group Particle subgroup used to infer the number of
   * particles in the cell
   * @param cell_idx_start Index of the first cell for which the buffer flush is
   * performed
   * @param cell_idx_end Loop end index - cell up to which the buffer is flushed
   */
  void blockwise_flush_buffer(NP::ParticleSubGroupSharedPtr particle_sub_group,
                              INT cell_idx_start, INT cell_idx_end) {
    NESOASSERT(particle_sub_group != nullptr,
               "particle_sub_group passed to blockwise_flush_buffer must not "
               "be null.");
    const size_t device_rate_buffer_size = this->get_device_rate_buffer_size();
    INT npart_block = 0;
    for (INT cx = cell_idx_start; cx < cell_idx_end; cx++) {
      npart_block += particle_sub_group->get_npart_cell(cx);
    }
    NESOASSERT(npart_block >= 0, "Block particle count must be non-negative.");

    const size_t target_capacity = utils::select_reaction_buffer_capacity(
        device_rate_buffer_size, static_cast<size_t>(npart_block),
        this->get_max_buffer_size());
    if (target_capacity != device_rate_buffer_size) {
      this->flush_buffer(target_capacity);
      this->flush_weight_buffer(target_capacity);
    }
  }

  /**
   * @brief Flushes the stored pre_req_data by setting all values to 0.0.
   */
  void flush_pre_req_data() override { this->get_pre_req_data()->fill(0.0); }

  /**
   * @brief Creates an empty pre_req_data buffer of a specified size, keeping
   * the current number of columns
   *
   * @param buffer_size Number of the empty buffer rows that need to be created
   * and stored.
   */
  void flush_pre_req_data(size_t buffer_size) {
    auto shape = this->get_pre_req_data()->index.shape;
    auto empty_pre_req_data = std::make_shared<NP::NDLocalArray<REAL, 2>>(
        AbstractReaction::get_sycl_target(), buffer_size, shape[1]);
    empty_pre_req_data->fill(0);
    AbstractReaction::set_pre_req_data(empty_pre_req_data);
  }

  /**
   * @brief Flushes the pre_req_data buffer blockwise, allocating extra memory
   * if necessary.
   *
   * @param particle_sub_group Particle subgroup used to infer the number of
   * particles in the cell
   * @param cell_idx_start Index of the first cell for which the buffer flush is
   * performed
   * @param cell_idx_end Loop end index - cell up to which the buffer is flushed
   */
  void
  blockwise_flush_pre_req_data(NP::ParticleSubGroupSharedPtr particle_sub_group,
                               INT cell_idx_start, INT cell_idx_end) {
    NESOASSERT(particle_sub_group != nullptr,
               "particle_sub_group passed to blockwise_flush_pre_req_data must "
               "not be null.");
    const size_t pre_req_buffer_size = this->get_pre_req_data()->index.shape[0];
    INT npart_block = 0;
    for (INT cx = cell_idx_start; cx < cell_idx_end; cx++) {
      npart_block += particle_sub_group->get_npart_cell(cx);
    }
    NESOASSERT(npart_block >= 0, "Block particle count must be non-negative.");

    const size_t target_capacity = utils::select_reaction_buffer_capacity(
        pre_req_buffer_size, static_cast<size_t>(npart_block),
        this->get_max_buffer_size());
    if (target_capacity != pre_req_buffer_size) {
      this->flush_pre_req_data(target_capacity);
    }
  }
  /**
   * @brief Getter for in_states that define which species the reaction is to
   * be applied to.
   * @return std::vector<INT> Integer vector of species IDs.
   */
  std::vector<INT> get_in_states() override {
    return std::vector<INT>{this->in_state};
  }

  /**
   * @brief Getter for out_states that define which species the reaction is to
   * produce.
   * @return std::vector<INT> Integer vector of species IDs.
   */
  std::vector<INT> get_out_states() override {
    return std::vector<INT>(out_states.begin(), out_states.end());
  }

  virtual void
  fill_pre_req_data(NP::NDLocalArraySharedPtr<REAL, 2> &pre_req_data,
                    NP::ParticleSubGroupSharedPtr particle_sub_group,
                    INT cell_idx_start, INT cell_idx_end) = 0;

  virtual ~LinearReactionBaseImpl() = default;

protected:
  INT in_state;
  std::array<INT, num_products_per_parent> out_states;
  REACTION_DATA_T reaction_data;
  REACTION_KERNELS_T reaction_kernels;
  std::shared_ptr<NP::DescendantProducts> descendant_particles;

  std::vector<NP::Sym<INT>> calculate_rates_int_syms;
  std::vector<NP::Sym<REAL>> calculate_rates_real_syms;

  std::vector<NP::Sym<INT>> apply_int_syms;
  std::vector<NP::Sym<REAL>> apply_real_syms;
};

/**
 * @brief Base linear reaction type. Specifically meant for
 * reactions that only involve a single particle at the start of the reaction.
 *
 * @tparam num_products_per_parent The number of products produced per parent
 * by the derived linear reaction.
 * @tparam REACTION_DATA_T typename for reaction_data constructor argument
 * @tparam REACTION_KERNELS_T template class for reaction_kernels constructor
 * argument
 * @tparam DATA_CALC_T typename for the DataCalculator object used to calculate
 * prerequisite data (defaults to DataCalculator<>)
 */
template <int num_products_per_parent, typename REACTION_DATA_T,
          typename REACTION_KERNELS_T, typename DATA_CALC_T = DataCalculator<>>
struct LinearReactionBase
    : LinearReactionBaseImpl<num_products_per_parent, REACTION_DATA_T,
                             REACTION_KERNELS_T> {

  /**
   * @brief Constructor for LinearReactionBase.
   *
   * @param sycl_target Compute device used by the instance.
   * @param in_state Integer specifying the ID of the species on
   * which the derived reaction is acting on.
   * @param out_states Array of integers specifying the species IDs of the
   * descendants produced by the derived reaction.
   * @param reaction_data REACTION_DATA_T object defining the reaction rate
   * (used in calculate_rates)
   * @param reaction_kernels REACTION_KERNELS_T object defining the properties
   * of the products and the feedback on the parent particle and fields (used in
   * apply)
   * @param data_calculator DataCalculator object defining any additional
   * required data for the kernels, in addition to the rate
   * @param properties_map (Optional) A PropertiesMap object to be
   * used when remapping property names (weight and total_reaction_rate).
   */
  LinearReactionBase(NP::SYCLTargetSharedPtr sycl_target, INT in_state,
                     std::array<INT, num_products_per_parent> out_states,
                     REACTION_DATA_T reaction_data,
                     REACTION_KERNELS_T reaction_kernels,
                     DATA_CALC_T data_calculator,
                     const PropertiesMap properties_map = PropertiesMap())
      : LinearReactionBaseImpl<num_products_per_parent, REACTION_DATA_T,
                               REACTION_KERNELS_T>(
            sycl_target, in_state, out_states, reaction_data, reaction_kernels,
            properties_map),
        data_calculator(data_calculator) {
    static_assert(std::is_base_of_v<AbstractDataCalculator, DATA_CALC_T>,
                  "Template parameter DATA_CALC_T is not derived from "
                  "AbstractDataCalculator...");
    NESOASSERT(this->data_calculator.get_data_size() ==
                   this->reaction_kernels.get_pre_ndims(),
               "The total prerequisite data dimensionality in DataCalculator "
               "does not match the required number of dimensions for the "
               "provided REACTION_KERNELS_T object.");

    auto empty_pre_req_data = std::make_shared<NP::NDLocalArray<REAL, 2>>(
        AbstractReaction::get_sycl_target(), 0,
        this->data_calculator.get_data_size());
    empty_pre_req_data->fill(0);

    this->set_pre_req_data(empty_pre_req_data);
  }

  /**
   * \overload
   * @brief Constructor with no explicit DataCalculator
   *
   * @param sycl_target Compute device used by the instance.
   * @param in_state Integer specifying the ID of the species on
   * which the derived reaction is acting on.
   * @param out_states Array of integers specifying the species IDs of the
   * descendants produced by the derived reaction.
   * @param reaction_data REACTION_DATA_T object defining the reaction rate
   * (used in calculate_rates)
   * @param reaction_kernels REACTION_KERNELS_T object defining the properties
   * of the products and the feedback on the parent particle and fields (used in
   * apply)
   * @param properties_map (Optional) A PropertiesMap object to be
   * used when remapping property names (weight and total_reaction_rate).
   */
  template <typename U = DATA_CALC_T,
            std::enable_if_t<std::is_default_constructible_v<U>, int> = 0>
  LinearReactionBase(NP::SYCLTargetSharedPtr sycl_target, INT in_state,
                     std::array<INT, num_products_per_parent> out_states,
                     REACTION_DATA_T reaction_data,
                     REACTION_KERNELS_T reaction_kernels,
                     const PropertiesMap properties_map = PropertiesMap())
      : LinearReactionBase(sycl_target, in_state, out_states, reaction_data,
                           reaction_kernels, DATA_CALC_T(), properties_map) {}

  /**
   * @brief Function to fill pre_req_data
   *
   * @param pre_req_data NP::NDLocalArraySharedPtr<REAL, 2> object to contain
   * pre calculated data needed for reaction_kernels.
   * @param particle_sub_group Shared pointer of a ParticleSubGroup to apply the
   * ReactionData objects in data_calculator to.
   * @param cell_idx_start The id of the first cell over which to run the
   * NP::ParticleLoop in data_calculator.
   * @param cell_idx_end The cell id up to which to run the loop in
   * data_calculator.
   */
  void fill_pre_req_data(NP::NDLocalArraySharedPtr<REAL, 2> &pre_req_data,
                         NP::ParticleSubGroupSharedPtr particle_sub_group,
                         INT cell_idx_start, INT cell_idx_end) override {
    this->data_calculator.fill_buffer(pre_req_data, particle_sub_group,
                                      cell_idx_start, cell_idx_end);
  }

private:
  DATA_CALC_T data_calculator;
};
} // namespace VANTAGE::Reactions

#endif

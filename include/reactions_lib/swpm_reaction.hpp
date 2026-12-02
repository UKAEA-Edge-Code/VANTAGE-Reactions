#ifndef REACTIONS_SWPM_REACTION_H
#define REACTIONS_SWPM_REACTION_H
#include "pair_data_calculator.hpp"
#include "pair_reaction_data/cs_pair_reaction_data.hpp"
#include "pair_reaction_kernels.hpp"
#include "profiling_base.hpp"
#include "reactions/neso_particles_namespace_alias.hpp"
#include "reactions/neso_test_assert.hpp"
#include "utils.hpp"
#include <array>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

namespace VANTAGE::Reactions {

struct AbstractPairReaction : ProfilingBase {
  AbstractPairReaction() = default;

  virtual ~AbstractPairReaction();

public:
  virtual void calculate_rates(
      NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>
          &pair_list,
      INT cell_idx_start, INT cell_idx_end) = 0;

  virtual void
  apply(NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>
            &pair_list,
        INT cell_idx_start, INT cell_idx_end, double dt,
        NP::ParticleGroupSharedPtr child_group) = 0;

  virtual const NP::LocalArraySharedPtr<REAL> &get_device_rate_buffer() = 0;
  virtual REAL get_sigma_v_bound(REAL relative_vel) = 0;
  virtual std::vector<INT> get_in_states() = 0;

  virtual std::vector<INT> get_out_states() = 0;

  /**
   * @brief Set the maximum size for data buffers on this reaction
   *
   * @param max_size Maximum size (per dimension) of data buffers on this
   * reaction
   */
  virtual void set_max_buffer_size(size_t max_size) = 0;
};

/**
 * @brief Calculator-independent template implementation base for binary
 * reactions based on the Stochastic Weighted Particle Method.
 *
 * A thinner implementation version of SWPMReaction (the open-ended DATA_CALC_T
 * template parameter is omitted here.) Holds the DATA_CALC_T-independent
 * members and behaviour.
 *
 * @tparam num_products The number of products produced per pair of reactants.
 * @tparam REACTION_DATA_T typename for reaction_data constructor argument
 * @tparam REACTION_KERNELS_T template class for reaction_kernels constructor
 * argument
 */
template <int num_products, typename REACTION_DATA_T,
          typename REACTION_KERNELS_T>
struct SWPMReactionImpl : AbstractPairReaction {
  static_assert(
      is_loop_reaction_data<REACTION_DATA_T,
                            PairReactionDataArgumentPack>::value,
      "SWPM reaction rates require zero-input AbstractReactionData with "
      "PairReactionDataArgumentPack and std::array<REAL, DIM> output.");
  static_assert(REACTION_DATA_T::DIM == 1,
                "SWPM reaction rates require scalar data (DIM == 1).");
  static_assert(
      is_pair_reaction_kernel<REACTION_KERNELS_T>::value,
      "Pair reaction kernels must derive from PairReactionKernelsBase.");
  static_assert(REACTION_KERNELS_T::NUM_PRODUCTS == num_products,
                "Pair reaction and kernel product counts must agree.");
  SWPMReactionImpl() = default;

  /**
   * @brief Constructor for SWPMReactionImpl.
   *
   * @param sycl_target  Compute device used by the instance. This must be the
   * same sycl_target that is assigned to the particle group(s) from which pairs
   * acted on by this reaction are derived.
   * @param reactants The reactant species IDs
   * @param products Product species IDs of the descendants produced by this
   * reaction
   * @param reaction_data Reaction data object derived from CSPairData, used to
   * calculate the reaction rate (sigma * v_rel) associated with individual
   * pairs
   * @param reaction_kernels PairReactionKernels object defining the properties
   * of the products and the feedback on the parent particles and fields
   * @param properties_map (Optional) A PropertiesMap object used
   * when remapping property names (tot_reaction_rate,weight_change)
   */
  SWPMReactionImpl(NP::SYCLTargetSharedPtr sycl_target,
                   std::array<INT, 2> reactants,
                   std::array<INT, num_products> products,
                   REACTION_DATA_T reaction_data,
                   REACTION_KERNELS_T reaction_kernels,
                   const PropertiesMap properties_map = PropertiesMap())
      : reactants(reactants), products(products),
        reaction_data(std::move(reaction_data)),
        reaction_kernels(std::move(reaction_kernels)),
        sycl_target_stored(sycl_target),
        device_rate_buffer(
            std::make_shared<NP::LocalArray<REAL>>(sycl_target, 0, 0.0)),
        pre_req_data(
            std::make_shared<NP::NDLocalArray<REAL, 2>>(sycl_target, 0, 0)),
        max_buffer_size(16384 *
                        NP::get_env_size_t("REACTIONS_CELL_BLOCK_SIZE", 256)) {

    this->total_reaction_rate =
        NP::Sym<REAL>(properties_map.at(default_properties.tot_reaction_rate));
    this->weight_change_sym =
        NP::Sym<REAL>(properties_map.at(default_properties.weight_change));

    // These assertions are necessary since the typenames for REACTION_DATA_T
    // and REACTION_KERNELS_T could be any type and for calculate_rates and
    // apply to operate correctly, REACTION_DATA_T and
    // REACTION_KERNELS_T have to be derived from CSPairData and
    // PairReactionKernelsBase respectively
    static_assert(std::is_base_of_v<
                      CSPairData<REACTION_DATA_T::VEL_NDIM,
                                 typename REACTION_DATA_T::CROSS_SECTION_TYPE>,
                      REACTION_DATA_T>,
                  "Template parameter REACTION_DATA_T is not derived from "
                  "CSPairData...");

    this->calculate_rates_int_syms_a =
        this->reaction_data.get_arg_pack().required_int_props_a.to_sym_vector();

    this->calculate_rates_real_syms_a =
        this->reaction_data.get_arg_pack()
            .required_real_props_a.to_sym_vector();

    this->calculate_rates_int_syms_b =
        this->reaction_data.get_arg_pack().required_int_props_b.to_sym_vector();

    this->calculate_rates_real_syms_b =
        this->reaction_data.get_arg_pack()
            .required_real_props_b.to_sym_vector();

    this->apply_int_syms_a = this->reaction_kernels.get_arg_pack()
                                 .required_int_props_a.to_sym_vector();

    this->apply_real_syms_a = this->reaction_kernels.get_arg_pack()
                                  .required_real_props_a.to_sym_vector();

    this->apply_int_syms_b = this->reaction_kernels.get_arg_pack()
                                 .required_int_props_b.to_sym_vector();

    this->apply_real_syms_b = this->reaction_kernels.get_arg_pack()
                                  .required_real_props_b.to_sym_vector();

    auto descendant_matrix_spec_a =
        this->reaction_kernels.get_descendant_matrix_spec_a();

    auto descendant_matrix_spec_b =
        this->reaction_kernels.get_descendant_matrix_spec_b();

    this->descendant_particles_a = std::make_shared<NP::DescendantProducts>(
        this->get_sycl_target(), descendant_matrix_spec_a,
        this->reaction_kernels.get_num_products_a());

    this->descendant_particles_b = std::make_shared<NP::DescendantProducts>(
        this->get_sycl_target(), descendant_matrix_spec_b,
        this->reaction_kernels.get_num_products_b());
  }

  virtual ~SWPMReactionImpl() = default;

public:
  /**
   * @brief Calculates the pairwise reaction rate (sigma * v_rel) for each pair
   * in a pair list, and for a given cell block. Stores the reaction rate in the
   * on-reaction buffer, updates the per-particle total rate, and calls the
   * function to update the maximum encountered rates per collision cell.
   *
   * @param pair_list Pair list for which the rates are computed
   * @param cell_idx_start The index of the first cell over which to run the
   * pair loop
   * @param cell_idx_end The index up to which to run the loop over
   */
  template <typename TARGET_T, typename PAIR_LIST_T>
  void calculate_rates_v(
      NP::CellwisePairListAbsolute<TARGET_T, PAIR_LIST_T> &pair_list,
      INT cell_idx_start, INT cell_idx_end) {
    NESOASSERT(pair_list.A != nullptr && pair_list.B != nullptr &&
                   pair_list.pair_list != nullptr,
               "pair_list groups and underlying pair_list must not be null.");
    NESOASSERT(pair_list.A->sycl_target == sycl_target_stored &&
                   pair_list.B->sycl_target == sycl_target_stored,
               "sycl_target assigned to particle_group is not the same as "
               "the sycl_target passed to Reaction object...");

    auto reaction_data_on_device = this->reaction_data.get_on_device_obj();

    INT npart_block =
        pair_list.pair_list->get_num_pairs_range(cell_idx_start, cell_idx_end);
    NESOASSERT(npart_block >= 0, "Block pair count must be non-negative.");
    this->adaptive_flush_buffer(static_cast<size_t>(npart_block));

    auto calc_rate_loop = NP::particle_pair_loop(
        "pair_data_calc_loop", pair_list,
        [=](auto pair_index, auto req_int_props_a, auto req_real_props_a,
            auto req_int_props_b, auto req_real_props_b, auto tot_rate,
            auto buffer, auto kernel) {
          INT current_count = pair_index.get_loop_linear_index();
          auto accessors = PairReactionDataAccessors(
              pair_index, req_int_props_a, req_real_props_a, req_int_props_b,
              req_real_props_b);
          std::array<REAL, 1> rate =
              reaction_data_on_device.calc_data(accessors, kernel);
          buffer[current_count] = rate[0];
          tot_rate[0] += rate[0];
        },
        NP::Access::read(NP::ParticlePairLoopIndex{}),
        NP::Access::A(NP::Access::write(NP::sym_vector<INT>(
            pair_list.A, this->calculate_rates_int_syms_a))),
        NP::Access::A(NP::Access::read(NP::sym_vector<REAL>(
            pair_list.A, this->calculate_rates_real_syms_a))),
        NP::Access::B(NP::Access::write(NP::sym_vector<INT>(
            pair_list.B, this->calculate_rates_int_syms_b))),
        NP::Access::B(NP::Access::read(NP::sym_vector<REAL>(
            pair_list.B, this->calculate_rates_real_syms_b))),
        NP::Access::A(NP::Access::write(this->total_reaction_rate)),
        NP::Access::write(this->device_rate_buffer),
        NP::Access::read(reaction_data.get_rng_kernel()));

    calc_rate_loop->execute(cell_idx_start, cell_idx_end);
  }

  void calculate_rates(
      NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>
          &pair_list,
      INT cell_idx_start, INT cell_idx_end) override {
    auto r0 = this->start_profiling_region(this->sycl_target_stored,
                                           "calculate_rates_SWPM");
    this->calculate_rates_v(pair_list, cell_idx_start, cell_idx_end);
    this->end_profiling_region(sycl_target_stored, r0);
  }

  /**
   * @brief Set the maximum size for data buffers on this reaction
   *
   * @param max_size Maximum size (per dimension) of data buffers on this
   * reaction
   */
  void set_max_buffer_size(size_t max_size) override {
    this->max_buffer_size = max_size;
  }

  /**
   * @brief Creates an empty rate buffer of a specified size
   *
   * @param buffer_size Size of the empty buffer that needs to be created and
   * stored.
   */
  void flush_buffer(size_t buffer_size) {
    auto empty_device_rate_buffer = std::make_shared<NP::LocalArray<REAL>>(
        this->sycl_target_stored, buffer_size, 0);
    this->device_rate_buffer = empty_device_rate_buffer;
  }

  /**
   * @brief Flush the rate buffer to a requested size, allocating extra memory
   * if necessary
   *
   * @param requested_size Requested size of the buffer
   */
  void adaptive_flush_buffer(size_t requested_size) {
    const size_t device_rate_buffer_size = this->device_rate_buffer->size;
    const size_t target_capacity = utils::select_reaction_buffer_capacity(
        device_rate_buffer_size, requested_size, this->get_max_buffer_size());
    if (target_capacity != device_rate_buffer_size) {
      this->flush_buffer(target_capacity);
    }
  }

  /**
   * @brief Flushes the stored pre_req_data by setting all values to 0.0.
   */
  void flush_pre_req_data() { this->get_pre_req_data()->fill(0.0); }

  /**
   * @brief Creates an empty pre_req_data buffer of a specified size, keeping
   * the current number of columns
   *
   * @param buffer_size Number of the empty buffer rows that need to be
   * created and stored.
   */
  void flush_pre_req_data(size_t buffer_size) {
    auto shape = this->pre_req_data->index.shape;
    auto empty_pre_req_data = std::make_shared<NP::NDLocalArray<REAL, 2>>(
        this->sycl_target_stored, buffer_size, shape[1]);
    empty_pre_req_data->fill(0);
    this->pre_req_data = empty_pre_req_data;
  }

  /**
   * @brief Flushes the pre_req_data buffer adaptively, allocating extra memory
   * if necessary.
   *
   * @param requested_size Requested size of the buffer
   */
  void adaptive_flush_pre_req_data(size_t requested_size) {
    const size_t pre_req_buffer_size = this->pre_req_data->index.shape[0];
    const size_t target_capacity = utils::select_reaction_buffer_capacity(
        pre_req_buffer_size, requested_size, this->get_max_buffer_size());
    if (target_capacity != pre_req_buffer_size) {
      this->flush_pre_req_data(target_capacity);
    }
  }

  std::vector<INT> get_out_states() override {
    return std::vector<INT>(this->products.begin(), this->products.end());
  }

  std::vector<INT> get_in_states() override {
    return std::vector<INT>(this->reactants.begin(), this->reactants.end());
  }

  NP::LocalArraySharedPtr<REAL> &get_device_rate_buffer() override {
    return this->device_rate_buffer;
  }

  REAL get_sigma_v_bound(REAL relative_vel) override {
    return this->reaction_data.get_cs_max_rate_val(relative_vel);
  }

protected:
  const NP::SYCLTargetSharedPtr &get_sycl_target() {
    return sycl_target_stored;
  }

  const NP::NDLocalArraySharedPtr<REAL, 2> &get_pre_req_data() {
    return pre_req_data;
  }

  size_t get_max_buffer_size() { return this->max_buffer_size; }

  NP::Sym<REAL> total_reaction_rate;
  NP::LocalArraySharedPtr<REAL> device_rate_buffer;
  NP::SYCLTargetSharedPtr sycl_target_stored;
  NP::NDLocalArraySharedPtr<REAL, 2>
      pre_req_data; //!< Real-valued local matrix for storing
                    //!< any pre-requisite data relating to a
                    //!< derived reaction.
  NP::Sym<REAL> weight_change_sym;
  size_t max_buffer_size{
      0}; //!< max buffer size for data on the reactions object
  std::array<INT, 2> reactants{};
  std::array<INT, num_products> products{};
  REACTION_DATA_T reaction_data;
  REACTION_KERNELS_T reaction_kernels;
  std::shared_ptr<NP::DescendantProducts> descendant_particles_a;
  std::shared_ptr<NP::DescendantProducts> descendant_particles_b;

  std::vector<NP::Sym<INT>> calculate_rates_int_syms_a;
  std::vector<NP::Sym<REAL>> calculate_rates_real_syms_a;
  std::vector<NP::Sym<INT>> calculate_rates_int_syms_b;
  std::vector<NP::Sym<REAL>> calculate_rates_real_syms_b;

  std::vector<NP::Sym<INT>> apply_int_syms_a;
  std::vector<NP::Sym<REAL>> apply_real_syms_a;
  std::vector<NP::Sym<INT>> apply_int_syms_b;
  std::vector<NP::Sym<REAL>> apply_real_syms_b;
};

/**
 * @brief Class for binary reactions based on the Stochastic Weighted Particle
 * Method
 *
 * @tparam num_products The number of products produced per pair of reactants.
 * @tparam REACTION_DATA_T typename for reaction_data constructor argument
 * @tparam REACTION_KERNELS_T typename for reaction_kernels constructor
 * argument
 * @tparam DATA_CALC_T typename for data_calculator constructor argument
 */
template <int num_products, typename REACTION_DATA_T,
          typename REACTION_KERNELS_T,
          typename DATA_CALC_T = PairDataCalculator<>>
struct SWPMReaction
    : SWPMReactionImpl<num_products, REACTION_DATA_T, REACTION_KERNELS_T> {
  SWPMReaction() = default;

  /**
   * @brief Constructor for SWPMReaction
   *
   * @param sycl_target  Compute device used by the instance. This must be the
   * same sycl_target that is assigned to the particle group(s) from which pairs
   * acted on by this reaction are derived.
   * @param reactants The reactant species IDs
   * @param products Product species IDs of the descendants produced by this
   * reaction
   * @param reaction_data Reaction data object derived from CSPairData, used to
   * calculate the reaction rate (sigma * v_rel) associated with individual
   * pairs
   * @param reaction_kernels PairReactionKernels object defining the properties
   * of the products and the feedback on the parent particles and fields
   * @param data_calculator PairDataCalculator object defining any additional
   * required data for the kernels
   * @param properties_map (Optional) A PropertiesMap object used
   * when remapping property names (tot_reaction_rate,weight_change)
   */
  SWPMReaction(NP::SYCLTargetSharedPtr sycl_target,
               std::array<INT, 2> reactants,
               std::array<INT, num_products> products,
               REACTION_DATA_T reaction_data,
               REACTION_KERNELS_T reaction_kernels, DATA_CALC_T data_calculator,
               const PropertiesMap properties_map = PropertiesMap())
      : SWPMReactionImpl<num_products, REACTION_DATA_T, REACTION_KERNELS_T>(
            sycl_target, reactants, products, std::move(reaction_data),
            std::move(reaction_kernels), properties_map),
        data_calculator(std::move(data_calculator)) {

    static_assert(std::is_base_of_v<AbstractPairDataCalculator, DATA_CALC_T>,
                  "Template parameter DATA_CALC_T is not derived from "
                  "AbstractPairDataCalculator...");
    NESOASSERT(
        this->data_calculator.get_data_size() ==
            this->reaction_kernels.get_pre_ndims(),
        "The total prerequisite data dimensionality in PairDataCalculator "
        "does not match the required number of dimensions for the "
        "provided PairReactionKernels object.");

    auto empty_pre_req_data = std::make_shared<NP::NDLocalArray<REAL, 2>>(
        this->get_sycl_target(), 0, this->data_calculator.get_data_size());
    empty_pre_req_data->fill(0);

    this->pre_req_data = empty_pre_req_data;
  }

  /**
   * \overload
   * @brief Constructor for SWPMReaction with no explicit PairDataCalculator
   *
   * @param sycl_target  Compute device used by the instance. This must be
   * the same sycl_target that is assigned to the particle group(s) from
   * which pairs acted on by this reaction are derived.
   * @param reactants The reactant species IDs
   * @param products Product species IDs of the descendants produced by this
   * reaction
   * @param reaction_data Reaction data object derived from CSPairData, used
   * to calculate the reaction rate (sigma * v_rel) associated with
   * individual pairs
   * @param reaction_kernels PairReactionKernels object defining the
   * properties of the products and the feedback on the parent particles and
   * fields
   * @param properties_map (Optional) A PropertiesMap object used when
   * remapping property names (tot_reaction_rate,weight_change)
   */
  template <typename U = DATA_CALC_T,
            std::enable_if_t<std::is_default_constructible_v<U>, int> = 0>
  SWPMReaction(NP::SYCLTargetSharedPtr sycl_target,
               std::array<INT, 2> reactants,
               std::array<INT, num_products> products,
               REACTION_DATA_T reaction_data,
               REACTION_KERNELS_T reaction_kernels,
               const PropertiesMap properties_map = PropertiesMap())
      : SWPMReaction(sycl_target, reactants, products, std::move(reaction_data),
                     std::move(reaction_kernels), DATA_CALC_T(),
                     properties_map) {}

  virtual ~SWPMReaction() = default;

public:
  /**
   * @brief Creates and processes any descendant products from the reaction and
   * modifies background fields and/or parent particles based on the reaction
   * kernel object.
   *
   * Unlike linear reactions, the weight change for each particle is assumed to
   * be calculated outside of the reaction, and the weight_change particle dat
   * set to that value.
   *
   * @param pair_list Pair list containing the reactants to which this reaction
   * should be applied
   * @param cell_idx_start The index of the first cell over which to run the
   * pair loop
   * @param cell_idx_end The index up to which to run the loop over
   * @param dt The current time step size.
   * @param child_group NP::ParticleGroupSharedPtr that contains a particle
   * group into which descendants are placed after generation.
   */
  template <typename TARGET_T, typename PAIR_LIST_T>
  void apply_v(NP::CellwisePairListAbsolute<TARGET_T, PAIR_LIST_T> &pair_list,
               INT cell_idx_start, INT cell_idx_end, double dt,
               NP::ParticleGroupSharedPtr child_group) {
    NESOASSERT(pair_list.A != nullptr && pair_list.B != nullptr &&
                   pair_list.pair_list != nullptr,
               "pair_list groups and underlying pair_list must not be null.");
    NESOASSERT(child_group != nullptr,
               "child_group passed to apply_v must not be null.");
    NESOASSERT(pair_list.A->sycl_target == this->sycl_target_stored &&
                   pair_list.B->sycl_target == this->sycl_target_stored,
               "sycl_target assigned to particle_group is not the same as "
               "the sycl_target passed to Reaction object...");
    NESOASSERT(child_group->sycl_target == this->sycl_target_stored,
               "sycl_target assigned to child_group is not the same as "
               "the sycl_target passed to Reaction object...");

    auto reaction_kernel_on_device = this->reaction_kernels.get_on_device_obj();

    std::array<INT, num_products> products = this->products;
    INT npart_block =
        pair_list.pair_list->get_num_pairs_range(cell_idx_start, cell_idx_end);
    NESOASSERT(npart_block >= 0, "Block pair count must be non-negative.");
    this->adaptive_flush_pre_req_data(static_cast<size_t>(npart_block));

    this->data_calculator.fill_buffer(this->pre_req_data, pair_list,
                                      cell_idx_start, cell_idx_end);
    auto application_loop = NP::particle_pair_loop(
        "descendant_products_loop", pair_list,
        [=](auto weight_change, auto descendant_particles_a,
            auto descendant_particles_b, auto particle_index_a,
            auto particle_index_b, auto pair_index, auto req_int_props_a,
            auto req_real_props_a, auto req_int_props_b, auto req_real_props_b,
            auto rate_buffer, auto pre_req_data, auto total_reaction_rate) {
          INT current_count = pair_index.get_loop_linear_index();
          REAL rate = rate_buffer.at(current_count);
          REAL total_rate = total_reaction_rate.at(0);

          REAL deltaweight = weight_change.at(0);
          REAL modified_weight =
              (total_rate > 0.0) ? deltaweight * (rate / total_rate) : 0.0;
          if (modified_weight > 0.0) {
            auto accessors = PairReactionKernelAccessors{particle_index_a,
                                                         particle_index_b,
                                                         pair_index,
                                                         req_int_props_a,
                                                         req_real_props_a,
                                                         req_int_props_b,
                                                         req_real_props_b,
                                                         descendant_particles_a,
                                                         descendant_particles_b,
                                                         pre_req_data};

            reaction_kernel_on_device.parent_kernel(accessors, products);

            reaction_kernel_on_device.scattering_kernel(
                modified_weight, accessors, products, dt);

            reaction_kernel_on_device.weight_kernel(modified_weight, accessors,
                                                    products, dt);

            reaction_kernel_on_device.transformation_kernel(
                modified_weight, accessors, products, dt);

            reaction_kernel_on_device.feedback_kernel(modified_weight,
                                                      accessors, products, dt);
          }
        },
        NP::Access::A(NP::Access::read(this->weight_change_sym)),
        NP::Access::write(this->descendant_particles_a),
        NP::Access::write(this->descendant_particles_b),
        NP::Access::A(NP::Access::read(NP::ParticlePairLoopIndex{})),
        NP::Access::B(NP::Access::read(NP::ParticlePairLoopIndex{})),
        NP::Access::read(NP::ParticlePairLoopIndex{}),
        NP::Access::A(NP::Access::write(
            NP::sym_vector<INT>(pair_list.A, this->apply_int_syms_a))),
        NP::Access::A(NP::Access::write(
            NP::sym_vector<REAL>(pair_list.A, this->apply_real_syms_a))),
        NP::Access::B(NP::Access::write(
            NP::sym_vector<INT>(pair_list.B, this->apply_int_syms_b))),
        NP::Access::B(NP::Access::write(
            NP::sym_vector<REAL>(pair_list.B, this->apply_real_syms_b))),
        NP::Access::read(this->device_rate_buffer),
        NP::Access::read(this->pre_req_data),
        NP::Access::A(NP::Access::read(this->total_reaction_rate)));

    this->descendant_particles_a->reset(npart_block);
    this->descendant_particles_b->reset(npart_block);

    application_loop->execute(cell_idx_start, cell_idx_end);

    child_group->add_particles_local(this->descendant_particles_a, pair_list.A);
    child_group->add_particles_local(this->descendant_particles_b, pair_list.B);

    return;
  }

  void apply(NP::CellwisePairListAbsolute<NP::ParticleGroup,
                                          NP::CellwisePairList> &pair_list,
             INT cell_idx_start, INT cell_idx_end, double dt,
             NP::ParticleGroupSharedPtr child_group) override {

    auto r0 =
        this->start_profiling_region(this->sycl_target_stored, "apply_SWPM");
    this->apply_v(pair_list, cell_idx_start, cell_idx_end, dt, child_group);
    this->end_profiling_region(this->sycl_target_stored, r0);
  }

private:
  DATA_CALC_T data_calculator;
};
}; // namespace VANTAGE::Reactions
#endif

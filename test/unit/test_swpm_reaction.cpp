#include "include/mock_particle_group.hpp"
#include <gtest/gtest.h>
#include <random>
#include <vector>

using namespace VANTAGE::Reactions;

TEST(SWPMReactions, simple_hs_scattering) {
  const int N_total = 800;

  auto [A, B] = create_test_particle_groups_pairs(N_total);

  NP::particle_loop(
      "set_vel_A", A,
      [=](auto vel) {
        vel[0] = 2;
        vel[1] = 0;
      },
      NP::Access::write(NP::Sym<REAL>("VELOCITY")))
      ->execute();

  NP::particle_loop(
      "set_vel_B", B,
      [=](auto vel) {
        vel[0] = 4;
        vel[1] = 0;
      },
      NP::Access::write(NP::Sym<REAL>("VELOCITY")))
      ->execute();

  int cell_count = A->domain->mesh->get_cell_count();

  auto cellwise_pair_list =
      std::make_shared<NP::CellwisePairListSimple>(A->sycl_target, cell_count);

  std::vector<int> c;
  std::vector<int> i;
  std::vector<int> j;

  int npart_cell = std::round(A->get_npart_local() /
                              (double)A->domain->mesh->get_cell_count());
  c.reserve(cell_count * npart_cell);
  i.reserve(cell_count * npart_cell);
  j.reserve(cell_count * npart_cell);

  std::mt19937 rng(9124234 + A->sycl_target->comm_pair.rank_parent);

  for (int cellx = 0; cellx < cell_count; cellx++) {
    std::vector<int> pairs(npart_cell);
    std::iota(pairs.begin(), pairs.end(), 0);
    std::shuffle(pairs.begin(), pairs.end(), rng);
    for (int px = 0; px < npart_cell; px++) {
      c.push_back(cellx);
      i.push_back(pairs.at(px));
      j.push_back(pairs.at(px));
    }
  }

  cellwise_pair_list->push_back(c, i, j);

  auto pair_list =
      NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>(
          A, B, cellwise_pair_list);

  auto cs_data =
      CSPairData<2, ConstantCrossSection>(ConstantCrossSection(0.05, 1.0));

  auto rng_lambda = [&]() -> REAL { return 0.125; };

  auto rng_kernel = NP::host_atomic_block_kernel_rng<REAL>(rng_lambda, 2);

  // Mocking the species to test the correct reduced mass effects
  auto species_1 = Species("ION", 1.2, 0.0, 0);
  auto species_2 = Species("ION2", 2.0, 0.0, 1);
  auto scattering_data = HSScatteringData<2>(species_1, species_2, rng_kernel);
  auto pair_data_calculator = PairDataCalculator(scattering_data);

  auto scattering_kernels = PairScatteringKernels<2>();

  auto swpm_reaction =
      SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                   decltype(pair_data_calculator)>(
          A->sycl_target, std::array<INT, 2>{0, 0}, std::array<INT, 2>{1, 2},
          cs_data, scattering_kernels, pair_data_calculator);

  for (int i = 0; i < cell_count; i++) {
    swpm_reaction.calculate_rates(pair_list, i, i + 1);
  }
  NP::particle_loop(
      "copy_weight_change_test", A,
      [=](auto tot_rate, auto weight_change) {
        weight_change[0] = tot_rate[0];
      },
      NP::Access::read(NP::Sym<REAL>("TOT_REACTION_RATE")),
      NP::Access::write(NP::Sym<REAL>("WEIGHT_CHANGE")))
      ->execute();

  auto descendant_particles = std::make_shared<NP::ParticleGroup>(
      A->domain, A->get_particle_spec(), A->sycl_target);

  for (int i = 0; i < cell_count; i++) {
    swpm_reaction.apply(pair_list, i, i + 1, 1.0, descendant_particles);
  }
  A->add_particles_local(descendant_particles);

  // Expected velocities:
  // Centre-of-mass velocity: (1.2*2+2*4)/3.2 = 3.25
  // Relative velocity: 2
  // Random components: sample 0.125 leads to an angle of 45 degrees so
  // sqrt(2)/2 = a Final velocities:  [3.25 + 2 (rel_vel) * a * 2/3.2, 2 * a *
  // 2/3.2] (mass_b/tot_mass) for A and replacing a with -a and mass_b with
  // mass_a for
  // B

  REAL vel_com = 3.25;
  REAL expected_vel_random_a_y = 2 * std::sqrt(2) / 2 * 2 / 3.2;
  REAL expected_vel_random_b_y = 2 * std::sqrt(2) / 2 * 1.2 / 3.2;

  for (int i = 0; i < cell_count; i++) {

    auto weight = A->get_cell(NP::Sym<REAL>("WEIGHT"), i);
    auto velocity = A->get_cell(NP::Sym<REAL>("VELOCITY"), i);
    auto species_id = A->get_cell(NP::Sym<INT>("INTERNAL_STATE"), i);

    const int nrow = weight->nrow;

    for (int rowx = 0; rowx < nrow; rowx++) {
      if (species_id->at(rowx, 0) == 1) {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 0.1);
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 0),
                         vel_com + expected_vel_random_a_y);
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 1), expected_vel_random_a_y);
      } else if (species_id->at(rowx, 0) == 2) {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 0.1);
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 0),
                         vel_com - expected_vel_random_b_y);
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 1), -expected_vel_random_b_y);
      } else {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 0.9);
      }
    }
  }
  A->sycl_target->free();
  A->domain->mesh->free();
}

TEST(SWPMSpecification, SWPMDSMCSpecification) {

  const int N_total = 800;

  auto A = create_test_particle_group(N_total);

  auto particle_subgroup = NP::particle_sub_group(A);
  int cell_count = A->domain->mesh->get_cell_count();

  std::vector<int> subdivision_order(cell_count, 1);

  auto coll_cell_h = make_coll_cell_hierarchy<CartesianCollCellH>(
      A->sycl_target,
      std::dynamic_pointer_cast<NP::CartesianHMesh>(A->domain->mesh),
      subdivision_order);

  auto cc_manager = std::make_shared<CollisionCellManager>(
      A->sycl_target, coll_cell_h, std::vector<INT>{0});

  cc_manager->bin_particles(particle_subgroup);
  cc_manager->construct_cell_partition(particle_subgroup);
  auto rng_lambda = [&]() -> REAL { return 0.6; };

  auto rng_kernel = NP::host_atomic_block_kernel_rng<REAL>(rng_lambda, 1);
  auto spec = SWPMDSMCSpecification(rng_kernel);

  auto result_buffer =
      cc_manager->get_empty_coll_cellwise_data<REAL>(A->sycl_target);
  auto timestep_buffer =
      cc_manager->get_empty_coll_cellwise_data<REAL>(A->sycl_target);
  auto sigma_v_bound =
      cc_manager->get_empty_coll_cellwise_data<REAL>(A->sycl_target);
  sigma_v_bound->fill(2.0);

  spec.calculate_exponential_parameter(particle_subgroup, cc_manager, 0, 0,
                                       sigma_v_bound, result_buffer,
                                       timestep_buffer);

  auto npart_cell = A->get_npart_local() / cell_count;
  REAL expected = 2 * npart_cell * (npart_cell - 1) * 0.5 / 0.25;

  NP::NDHostArraySharedPtr<REAL, 2> host_result;
  result_buffer->get(host_result);
  for (int i = 0; i < cell_count; i++) {
    EXPECT_DOUBLE_EQ(host_result->at(i, 0), expected);
  }

  timestep_buffer->get(host_result);
  for (int i = 0; i < cell_count; i++) {
    EXPECT_DOUBLE_EQ(host_result->at(i, 0), 0.5 * npart_cell / expected);
  }

  auto cellwise_pair_listA =
      std::make_shared<NP::CellwisePairListSimple>(A->sycl_target, cell_count);

  std::vector<int> c;
  std::vector<int> i;
  std::vector<int> j;

  c.reserve(cell_count * npart_cell / 2);
  i.reserve(cell_count * npart_cell / 2);
  j.reserve(cell_count * npart_cell / 2);

  std::mt19937 rng(9124234 + A->sycl_target->comm_pair.rank_parent);

  for (int cellx = 0; cellx < cell_count; cellx++) {
    npart_cell = A->get_npart_cell(cellx);
    std::vector<int> pairs(npart_cell);
    std::iota(pairs.begin(), pairs.end(), 0);
    std::shuffle(pairs.begin(), pairs.end(), rng);
    for (int px = 0; px < (npart_cell / 2); px++) {
      c.push_back(cellx);
      i.push_back(pairs.at(2 * px));
      j.push_back(pairs.at(2 * px + 1));
    }
  }

  cellwise_pair_listA->push_back(c, i, j);
  auto pair_list =
      NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>(
          A, A, cellwise_pair_listA);

  NP::particle_pair_loop(
      "set_tot_reaction_rate", pair_list,
      [](auto a, auto b, auto id, auto id_b, auto w) {
        a[0] = 1.0 + id[0] % 2;
        b[0] = a[0];
        id_b[0] = id[0];
        w[0] = id[0] % 2 ? 0.5 : 1.0;
      },
      NP::Access::A(NP::Access::write(NP::Sym<REAL>("TOT_REACTION_RATE"))),
      NP::Access::B(NP::Access::write(NP::Sym<REAL>("TOT_REACTION_RATE"))),
      NP::Access::A(NP::Access::read(NP::Sym<INT>("ID"))),
      NP::Access::B(NP::Access::write(NP::Sym<INT>("ID"))),
      NP::Access::A(NP::Access::write(NP::Sym<REAL>("WEIGHT"))))
      ->execute(0, cell_count);

  spec.calculate_exponential_parameter(particle_subgroup, cc_manager, 0, 0,
                                       sigma_v_bound, result_buffer,
                                       timestep_buffer);

  spec.calculate_weight_transfer(pair_list, 0, cell_count);

  for (int i = 0; i < cell_count; i++) {
    auto weight_change = A->get_cell(NP::Sym<REAL>("WEIGHT_CHANGE"), i);
    auto tot_reaction_rate = A->get_cell(NP::Sym<REAL>("TOT_REACTION_RATE"), i);
    auto id = A->get_cell(NP::Sym<INT>("ID"), i);

    const int nrow = weight_change->nrow;

    for (int rowx = 0; rowx < nrow; rowx++) {
      if (id->at(rowx, 0) % 2) {
        EXPECT_DOUBLE_EQ(weight_change->at(rowx, 0), 0.5);
      } else {
        EXPECT_DOUBLE_EQ(weight_change->at(rowx, 0), 0.0);
      }
    }
  }
}

TEST(SWPMReactions, variable_soft_sphere_scattering) {
  const int N_total = 3200;

  auto [A, B] = create_test_particle_groups_pairs<3>(N_total);

  NP::particle_loop(
      "set_vel_A", A,
      [=](auto vel) {
        vel[0] = 2;
        vel[1] = 0;
        vel[2] = 0;
      },
      NP::Access::write(NP::Sym<REAL>("VELOCITY")))
      ->execute();

  NP::particle_loop(
      "set_vel_B", B,
      [=](auto vel) {
        vel[0] = 4;
        vel[1] = 0;
        vel[2] = 0;
      },
      NP::Access::write(NP::Sym<REAL>("VELOCITY")))
      ->execute();

  int cell_count = A->domain->mesh->get_cell_count();

  auto cellwise_pair_list =
      std::make_shared<NP::CellwisePairListSimple>(A->sycl_target, cell_count);

  std::vector<int> c;
  std::vector<int> i;
  std::vector<int> j;

  int npart_cell = std::round(A->get_npart_local() /
                              (double)A->domain->mesh->get_cell_count());
  c.reserve(cell_count * npart_cell);
  i.reserve(cell_count * npart_cell);
  j.reserve(cell_count * npart_cell);

  std::mt19937 rng(9124234 + A->sycl_target->comm_pair.rank_parent);

  for (int cellx = 0; cellx < cell_count; cellx++) {
    std::vector<int> pairs(npart_cell);
    std::iota(pairs.begin(), pairs.end(), 0);
    std::shuffle(pairs.begin(), pairs.end(), rng);
    for (int px = 0; px < npart_cell; px++) {
      c.push_back(cellx);
      i.push_back(pairs.at(px));
      j.push_back(pairs.at(px));
    }
  }

  cellwise_pair_list->push_back(c, i, j);

  auto pair_list =
      NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>(
          A, B, cellwise_pair_list);

  auto cs_data =
      CSPairData<3, IPLCrossSection>(IPLCrossSection(0.05, 0.8, 0.5, 1.0));

  auto rng_lambda = [&]() -> REAL { return 0.125; };

  auto rng_kernel = NP::host_atomic_block_kernel_rng<REAL>(rng_lambda, 2);

  // Mocking the species to test the correct reduced mass effects
  auto species_1 = Species("ION", 1.2, 0.0, 0);
  auto species_2 = Species("ION2", 2.0, 0.0, 1);
  auto scattering_data =
      SSScatteringData<3>(species_1, species_2, 1.5, rng_kernel);
  auto pair_data_calculator = PairDataCalculator(scattering_data);

  auto scattering_kernels = PairScatteringKernels<3>();

  auto swpm_reaction =
      SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                   decltype(pair_data_calculator)>(
          A->sycl_target, std::array<INT, 2>{0, 0}, std::array<INT, 2>{1, 2},
          cs_data, scattering_kernels, pair_data_calculator);

  for (int i = 0; i < cell_count; i++) {
    swpm_reaction.calculate_rates(pair_list, i, i + 1);
  }
  NP::particle_loop(
      "copy_weight_change_test", A,
      [=](auto tot_rate, auto weight_change) {
        weight_change[0] = tot_rate[0];
      },
      NP::Access::read(NP::Sym<REAL>("TOT_REACTION_RATE")),
      NP::Access::write(NP::Sym<REAL>("WEIGHT_CHANGE")))
      ->execute();

  auto descendant_particles = std::make_shared<NP::ParticleGroup>(
      A->domain, A->get_particle_spec(), A->sycl_target);

  for (int i = 0; i < cell_count; i++) {
    swpm_reaction.apply(pair_list, i, i + 1, 1.0, descendant_particles);
  }
  A->add_particles_local(descendant_particles);

  // Expected velocities:
  // Centre-of-mass velocity: (1.2*2+2*4)/3.2 = 3.25
  // Relative velocity: 2
  // Random components: sample 0.125 leads to a phi angle of 45 degrees so
  // sqrt(2)/2 = a and a cos(theta) = 2 * 0.125^(1/1.5)
  // mass_b/tot_mass = 2/3.2, mass_a/tot_mass
  // Final velocities:  [3.25 + 2 (rel_vel) * a * sin(theta)* 2/3.2, sin(theta)
  // * 2 * a *2/3.2, 2 * cos(theta) * 2/3.2] (mass_b/tot_mass) for A and
  // replacing a with -a, cos(theta) with -cos(theta) and mass_b with mass_a
  // for B

  REAL costheta = 2 * std::pow(0.125, 1 / 1.5) - 1;
  REAL sintheta = std::sqrt(1 - costheta * costheta);
  REAL vel_com = 3.25;
  REAL expected_vel_random_a_x =
      vel_com + 2 * std::sqrt(2) / 2 * 2 / 3.2 * sintheta;
  REAL expected_vel_random_a_y = 2 * std::sqrt(2) / 2 * 2 / 3.2 * sintheta;
  REAL expected_vel_random_a_z = 2 * 2 / 3.2 * costheta;
  REAL expected_vel_random_b_x =
      vel_com - 2 * std::sqrt(2) / 2 * 1.2 / 3.2 * sintheta;
  REAL expected_vel_random_b_y = -2 * std::sqrt(2) / 2 * 1.2 / 3.2 * sintheta;
  REAL expected_vel_random_b_z = -2 * 1.2 / 3.2 * costheta;

  REAL expected_delta_w = 0.05 * std::pow(0.8 / 2.0, 0.5) * 2;
  for (int i = 0; i < cell_count; i++) {

    auto weight = A->get_cell(NP::Sym<REAL>("WEIGHT"), i);
    auto velocity = A->get_cell(NP::Sym<REAL>("VELOCITY"), i);
    auto species_id = A->get_cell(NP::Sym<INT>("INTERNAL_STATE"), i);

    const int nrow = weight->nrow;

    for (int rowx = 0; rowx < nrow; rowx++) {
      if (species_id->at(rowx, 0) == 1) {
        EXPECT_NEAR(weight->at(rowx, 0), expected_delta_w, 1e-12);
        EXPECT_NEAR(velocity->at(rowx, 0), expected_vel_random_a_x, 1e-12);
        EXPECT_NEAR(velocity->at(rowx, 1), expected_vel_random_a_y, 1e-12);
        EXPECT_NEAR(velocity->at(rowx, 2), expected_vel_random_a_z, 1e-12);
      } else if (species_id->at(rowx, 0) == 2) {
        EXPECT_NEAR(weight->at(rowx, 0), expected_delta_w, 1e-12);
        EXPECT_NEAR(velocity->at(rowx, 0), expected_vel_random_b_x, 1e-12);
        EXPECT_NEAR(velocity->at(rowx, 1), expected_vel_random_b_y, 1e-12);
        EXPECT_NEAR(velocity->at(rowx, 2), expected_vel_random_b_z, 1e-12);
      } else {
        EXPECT_NEAR(weight->at(rowx, 0), 1 - expected_delta_w, 1e-12);
      }
    }
  }
  A->sycl_target->free();
  A->domain->mesh->free();
}

TEST(SWPMSpecification, RequiredOperationsContracts) {
  static_assert(std::is_abstract_v<AbstractPairReaction>);
  static_assert(std::is_abstract_v<AbstractSWPMSpecification<>>);
  static_assert(has_swpm_weight_transfer_v<SWPMDSMCSpecification>);

  struct MissingWeightTransferSpec : AbstractSWPMSpecification<> {
    using AbstractSWPMSpecification<>::AbstractSWPMSpecification;
    void calculate_q_hat(NP::ParticleSubGroupSharedPtr,
                         std::shared_ptr<CollisionCellManager> &, INT, INT,
                         NP::NDLocalArraySharedPtr<REAL, 2> &,
                         NP::NDLocalArraySharedPtr<REAL, 2> &) override {}
  };
  static_assert(!has_swpm_weight_transfer_v<MissingWeightTransferSpec>);
  SUCCEED();
}

TEST(SWPMReactions, zero_rate_and_zero_total_rate_guards) {
  const int N_total = 32;
  auto [A, B] = create_test_particle_groups_pairs(N_total);
  const int cell_count = A->domain->mesh->get_cell_count();
  auto cellwise_pair_list =
      std::make_shared<NP::CellwisePairListSimple>(A->sycl_target, cell_count);

  std::vector<int> c, i, j;
  for (int cellx = 0; cellx < cell_count; cellx++) {
    const int npart_cell = A->get_npart_cell(cellx);
    for (int px = 0; px < npart_cell; px++) {
      c.push_back(cellx);
      i.push_back(px);
      j.push_back(px);
    }
  }
  cellwise_pair_list->push_back(c, i, j);
  auto pair_list =
      NP::CellwisePairListAbsolute<NP::ParticleGroup, NP::CellwisePairList>(
          A, B, cellwise_pair_list);

  auto rng_kernel =
      NP::host_atomic_block_kernel_rng<REAL>([]() -> REAL { return 0.125; }, 2);
  auto species_1 = Species("ION", 1.2, 0.0, 0);
  auto species_2 = Species("ION2", 2.0, 0.0, 1);
  auto calc =
      PairDataCalculator(HSScatteringData<2>(species_1, species_2, rng_kernel));
  auto kernels = PairScatteringKernels<2>();

  auto zero_cs_data = CSPairData<2>(ConstantRateCrossSection(0.0));
  auto pos_cs_data = CSPairData<2>(ConstantRateCrossSection(0.2));

  auto zero_reaction = SWPMReaction<2, decltype(zero_cs_data),
                                    decltype(kernels), decltype(calc)>(
      A->sycl_target, std::array<INT, 2>{0, 0}, std::array<INT, 2>{1, 2},
      zero_cs_data, kernels, calc);
  auto pos_reaction =
      SWPMReaction<2, decltype(pos_cs_data), decltype(kernels), decltype(calc)>(
          A->sycl_target, std::array<INT, 2>{0, 0}, std::array<INT, 2>{3, 4},
          pos_cs_data, kernels, calc);

  auto descendants = std::make_shared<NP::ParticleGroup>(
      A->domain, A->get_particle_spec(), A->sycl_target);

  // 1. All-zero total rate even if weight_change is positive -> no products
  zero_reaction.calculate_rates(pair_list, 0, cell_count);
  NP::particle_loop(
      "set_pos_weight_change", A, [](auto wc) { wc[0] = 0.5; },
      NP::Access::write(NP::Sym<REAL>("WEIGHT_CHANGE")))
      ->execute();
  zero_reaction.apply(pair_list, 0, cell_count, 1.0, descendants);
  EXPECT_EQ(descendants->get_npart_local(), 0);

  // 2. Zero-rate reaction competing with a positive-rate reaction -> only
  //    positive-rate reaction spawns products
  pos_reaction.calculate_rates(pair_list, 0, cell_count);
  zero_reaction.apply(pair_list, 0, cell_count, 1.0, descendants);
  EXPECT_EQ(descendants->get_npart_local(), 0);
  pos_reaction.apply(pair_list, 0, cell_count, 1.0, descendants);
  EXPECT_EQ(descendants->get_npart_local(), 2 * A->get_npart_local());

  if (std::getenv("TEST_NESOASSERT") != nullptr) {
    auto other_target =
        std::make_shared<NP::SYCLTarget>(GPU_SELECTOR, MPI_COMM_WORLD);
    auto mismatched_children = std::make_shared<NP::ParticleGroup>(
        A->domain, A->get_particle_spec(), other_target);
    EXPECT_THROW(pos_reaction.apply(pair_list, 0, cell_count, 1.0, nullptr),
                 std::logic_error);
    EXPECT_THROW(
        pos_reaction.apply(pair_list, 0, cell_count, 1.0, mismatched_children),
        std::logic_error);
    other_target->free();
  }

  A->sycl_target->free();
  A->domain->mesh->free();
}

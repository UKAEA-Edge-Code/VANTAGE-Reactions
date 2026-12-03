#include "include/mock_particle_group.hpp"
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <vector>

using namespace VANTAGE::Reactions;

TEST(SWPMReactionController, single_reaction) {

  const int N_total = 800;

  auto test_rng_lambda = [=](auto dt, auto rng_val, size_t block_size = 256) {
    auto A = create_test_particle_group(N_total);
    auto B = create_test_particle_group(N_total);

    NP::particle_loop(
        "set_vels_ids_a", A,
        [=](auto vel, auto sp_id, auto id) {
          vel[0] = 2;
          vel[1] = 0;
        },
        NP::Access::write(NP::Sym<REAL>("VELOCITY")),
        NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")),
        NP::Access::read(NP::Sym<INT>("ID")))
        ->execute();

    NP::particle_loop(
        "set_vels_ids_b", B,
        [=](auto vel, auto sp_id, auto id) {
          sp_id[0] = 1;
          vel[0] = 4;
          vel[1] = 0;
        },
        NP::Access::write(NP::Sym<REAL>("VELOCITY")),
        NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")),
        NP::Access::read(NP::Sym<INT>("ID")))
        ->execute();

    A->add_particles_local(B);
    auto particle_subgroup = NP::particle_sub_group(A);

    int cell_count = A->domain->mesh->get_cell_count();
    std::vector<int> subdivision_order(cell_count, 1);

    auto coll_cell_h = make_coll_cell_hierarchy<CartesianCollCellH>(
        A->sycl_target,
        std::dynamic_pointer_cast<NP::CartesianHMesh>(A->domain->mesh),
        subdivision_order);

    auto cc_manager = std::make_shared<CollisionCellManager>(
        A->sycl_target, coll_cell_h, std::vector<INT>{0, 1});

    auto lambda_remove = [](auto target) {
      target->get_particle_group()->remove_particles(target);
    };

    auto lambda_marker = [](auto w) { return w[0] < 1e-12; };
    auto accessor = NP::Access::read(NP::Sym<REAL>("WEIGHT"));
    auto test_removal_wrapper = std::make_shared<TransformationWrapper>(
        std::vector<std::shared_ptr<MarkingStrategy>>{
            make_direct_marking_strategy("small", lambda_marker, accessor)},
        make_lambda_transformation_strategy("remove", lambda_remove));

    std::mt19937 rng_state(52234234);
    std::uniform_real_distribution<> rng_dist(0.0, 1.0);
    auto rng_lambda_sampler = [&]() -> REAL { return rng_dist(rng_state); };

    auto rng_function = std::make_shared<NP::HostRNGGenerationFunction<REAL>>(
        rng_lambda_sampler);
    // Mocking the species to test the correct reduced mass effects
    auto species_1 = Species("ION", 1.2, 0.0, 0);
    auto species_2 = Species("ION2", 2.0, 0.0, 1);

    auto rng_lambda = [&]() -> REAL { return rng_val; };

    auto rng_kernel = NP::host_atomic_block_kernel_rng<REAL>(rng_lambda, 1);
    auto spec = std::make_shared<SWPMDSMCSpecification>(rng_kernel);
    auto controller = SWPMReactionController(
        species_1.get_id(), species_2.get_id(), spec, rng_function, cc_manager,
        std::vector<std::shared_ptr<TransformationWrapper>>{
            test_removal_wrapper},
        std::vector<std::shared_ptr<TransformationWrapper>>{
            test_removal_wrapper});

    auto cs_data =
        CSPairData<2, ConstantCrossSection>(ConstantCrossSection(0.0061, 1.0));

    auto rng_lambda_hs = [&]() -> REAL { return 0.125; };

    auto rng_kernel_hs =
        NP::host_atomic_block_kernel_rng<REAL>(rng_lambda_hs, 1);
    auto hs_scattering_data =
        HSScatteringData<2>(species_1, species_2, rng_kernel_hs);
    auto pair_data_calculator = PairDataCalculator(hs_scattering_data);

    auto scattering_kernels = PairScatteringKernels<2>();

    auto swpm_reaction = std::make_shared<
        SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                     decltype(pair_data_calculator)>>(
        A->sycl_target,
        std::array<int, 2>{static_cast<int>(species_1.get_id()),
                           static_cast<int>(species_2.get_id())},
        std::array<int, 2>{2, 3}, cs_data, scattering_kernels,
        pair_data_calculator);

    controller.add_reaction(swpm_reaction);
    controller.set_cell_block_size(block_size);
    controller.apply(A, dt);

    return A;
  };

  auto A = test_rng_lambda(0.1, 0.1, 3); // Include a partial final block.
  int cell_count = A->domain->mesh->get_cell_count();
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
      SCOPED_TRACE(::testing::Message()
                   << "cell = " << i << ", row = " << rowx);
      EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 1.0);
      if (species_id->at(rowx, 0) == 2) {
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 0),
                         vel_com + expected_vel_random_a_y);
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 1), expected_vel_random_a_y);
      } else if (species_id->at(rowx, 0) == 3) {
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 0),
                         vel_com - expected_vel_random_b_y);
        EXPECT_DOUBLE_EQ(velocity->at(rowx, 1), -expected_vel_random_b_y);
      }
    }
  }
  auto child_subgroup = NP::particle_sub_group(
      A, [](auto IS) { return IS[0] == 2; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  // We expect 6-7 pairs per cell
  // 50 * 50 (particles) * 0.0061 (sigma_v) * 1.0 (q_hat) / 0.25
  // (volume)
  ASSERT_GE(child_subgroup->get_npart_local(), 6 * cell_count);
  ASSERT_LE(child_subgroup->get_npart_local(), 7 * cell_count);

  // Intentionally fail every rejection. With a wider size_t, an int index
  // would narrow this step to 3 and calculate rates in overlapping ranges.
  const size_t wide_block =
      size_t{std::numeric_limits<unsigned int>::max()} + 4;
  A = test_rng_lambda(0.1, 3.0, wide_block);
  child_subgroup = NP::particle_sub_group(
      A, [](auto IS) { return IS[0] == 2; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  ASSERT_EQ(child_subgroup->get_npart_local(), 0);
  bool sampled = false;
  for (int cell = 0; cell < cell_count; cell++) {
    auto rates = A->get_cell(NP::Sym<REAL>("TOT_REACTION_RATE"), cell);
    for (int row = 0; row < rates->nrow; row++) {
      sampled = sampled || rates->at(row, 0) > 0.0;
      EXPECT_LE(rates->at(row, 0), 0.0061 * 2.0 + 1e-14);
    }
  }
  EXPECT_TRUE(sampled);

  // Exhaust all parents
  A = test_rng_lambda(100.0, 0.1);
  child_subgroup = NP::particle_sub_group(
      A, [](auto IS) { return IS[0] == 2; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  ASSERT_EQ(child_subgroup->get_npart_local(), 50 * cell_count);

  auto parent_subgroup = NP::particle_sub_group(
      A, [](auto IS) { return IS[0] == 0; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  ASSERT_EQ(parent_subgroup->get_npart_local(), 0);
}

TEST(SWPMReactionController, multi_reaction) {

  const int N_total = 800;

  auto test_rng_lambda = [=](auto dt, auto rng_val) {
    auto A = create_test_particle_group(N_total);
    auto B = create_test_particle_group(N_total);

    NP::particle_loop(
        "set_vels_ids_a", A,
        [=](auto vel, auto sp_id, auto id) {
          vel[0] = 2;
          vel[1] = 0;
        },
        NP::Access::write(NP::Sym<REAL>("VELOCITY")),
        NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")),
        NP::Access::read(NP::Sym<INT>("ID")))
        ->execute();

    NP::particle_loop(
        "set_vels_ids_b", B,
        [=](auto vel, auto sp_id, auto id) {
          sp_id[0] = 1;
          vel[0] = 4;
          vel[1] = 0;
        },
        NP::Access::write(NP::Sym<REAL>("VELOCITY")),
        NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")),
        NP::Access::read(NP::Sym<INT>("ID")))
        ->execute();

    A->add_particles_local(B);
    auto particle_subgroup = NP::particle_sub_group(A);

    int cell_count = A->domain->mesh->get_cell_count();
    std::vector<int> subdivision_order(cell_count, 1);

    auto coll_cell_h = make_coll_cell_hierarchy<CartesianCollCellH>(
        A->sycl_target,
        std::dynamic_pointer_cast<NP::CartesianHMesh>(A->domain->mesh),
        subdivision_order);

    auto cc_manager = std::make_shared<CollisionCellManager>(
        A->sycl_target, coll_cell_h, std::vector<INT>{0, 1});

    auto lambda_remove = [](auto target) {
      target->get_particle_group()->remove_particles(target);
    };

    auto lambda_marker = [](auto w) { return w[0] < 1e-12; };
    auto accessor = NP::Access::read(NP::Sym<REAL>("WEIGHT"));
    auto test_removal_wrapper = std::make_shared<TransformationWrapper>(
        std::vector<std::shared_ptr<MarkingStrategy>>{
            make_direct_marking_strategy("small", lambda_marker, accessor)},
        make_lambda_transformation_strategy("remove", lambda_remove));

    std::mt19937 rng_state(52234234);
    std::uniform_real_distribution<> rng_dist(0.0, 1.0);
    auto rng_lambda_sampler = [&]() -> REAL { return rng_dist(rng_state); };

    auto rng_function = std::make_shared<NP::HostRNGGenerationFunction<REAL>>(
        rng_lambda_sampler);
    // Mocking the species to test the correct reduced mass effects
    auto species_1 = Species("ION", 1.2, 0.0, 0);
    auto species_2 = Species("ION2", 2.0, 0.0, 1);

    auto rng_lambda = [&]() -> REAL { return rng_val; };

    auto rng_kernel = NP::host_atomic_block_kernel_rng<REAL>(rng_lambda, 1);
    auto spec = std::make_shared<SWPMDSMCSpecification>(rng_kernel);
    auto controller = SWPMReactionController(
        species_1.get_id(), species_2.get_id(), spec, rng_function, cc_manager,
        std::vector<std::shared_ptr<TransformationWrapper>>{
            test_removal_wrapper},
        std::vector<std::shared_ptr<TransformationWrapper>>{
            test_removal_wrapper});

    auto cs_data =
        CSPairData<2, ConstantCrossSection>(ConstantCrossSection(0.0061, 1.0));

    auto rng_lambda_hs = [&]() -> REAL { return 0.125; };

    auto rng_kernel_hs =
        NP::host_atomic_block_kernel_rng<REAL>(rng_lambda_hs, 1);
    auto hs_scattering_data =
        HSScatteringData<2>(species_1, species_2, rng_kernel_hs);
    auto pair_data_calculator = PairDataCalculator(hs_scattering_data);

    auto scattering_kernels = PairScatteringKernels<2>();

    auto swpm_reaction = std::make_shared<
        SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                     decltype(pair_data_calculator)>>(
        A->sycl_target,
        std::array<int, 2>{static_cast<int>(species_1.get_id()),
                           static_cast<int>(species_2.get_id())},
        std::array<int, 2>{2, 3}, cs_data, scattering_kernels,
        pair_data_calculator);

    auto swpm_reaction_2 = std::make_shared<
        SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                     decltype(pair_data_calculator)>>(
        A->sycl_target,
        std::array<int, 2>{static_cast<int>(species_1.get_id()),
                           static_cast<int>(species_2.get_id())},
        std::array<int, 2>{4, 5}, cs_data, scattering_kernels,
        pair_data_calculator);

    controller.add_reaction(swpm_reaction);
    controller.add_reaction(swpm_reaction_2);

    controller.apply(A, dt);

    return A;
  };

  auto A = test_rng_lambda(0.1, 0.1);
  int cell_count = A->domain->mesh->get_cell_count();
  for (int i = 0; i < cell_count; i++) {

    auto weight = A->get_cell(NP::Sym<REAL>("WEIGHT"), i);
    auto velocity = A->get_cell(NP::Sym<REAL>("VELOCITY"), i);
    auto species_id = A->get_cell(NP::Sym<INT>("INTERNAL_STATE"), i);

    const int nrow = weight->nrow;

    for (int rowx = 0; rowx < nrow; rowx++) {
      SCOPED_TRACE(::testing::Message()
                   << "cell = " << i << ", row = " << rowx);
      if (species_id->at(rowx, 0) > 1) {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 0.5);
      } else {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 1.0);
      }
    }
  }
  auto child_subgroup = NP::particle_sub_group(
      A, [](auto IS) { return IS[0] == 2; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  // We expect 12-13 pairs per cell
  // 50 * 50 (particles) *  0.00122 (sigma_v sum) * 1.0 (q_hat) / 0.25
  // (volume)
  ASSERT_GE(child_subgroup->get_npart_local(), 12 * cell_count);
  ASSERT_LE(child_subgroup->get_npart_local(), 13 * cell_count);
}

TEST(SWPMReactionController, double_step) {

  const int N_total = 800;

  auto test_rng_lambda = [=](auto dt, auto rng_val) {
    auto A = create_test_particle_group(N_total);
    auto B = create_test_particle_group(N_total);

    NP::particle_loop(
        "set_vels_ids_a", A,
        [=](auto vel, auto sp_id, auto id) {
          vel[0] = 2;
          vel[1] = 0;
        },
        NP::Access::write(NP::Sym<REAL>("VELOCITY")),
        NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")),
        NP::Access::read(NP::Sym<INT>("ID")))
        ->execute();

    NP::particle_loop(
        "set_vels_ids_b", B,
        [=](auto vel, auto sp_id, auto id) {
          sp_id[0] = 1;
          vel[0] = 4;
          vel[1] = 0;
        },
        NP::Access::write(NP::Sym<REAL>("VELOCITY")),
        NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")),
        NP::Access::read(NP::Sym<INT>("ID")))
        ->execute();

    A->add_particles_local(B);
    auto particle_subgroup = NP::particle_sub_group(A);

    int cell_count = A->domain->mesh->get_cell_count();
    std::vector<int> subdivision_order(cell_count, 1);

    auto coll_cell_h = make_coll_cell_hierarchy<CartesianCollCellH>(
        A->sycl_target,
        std::dynamic_pointer_cast<NP::CartesianHMesh>(A->domain->mesh),
        subdivision_order);

    auto cc_manager = std::make_shared<CollisionCellManager>(
        A->sycl_target, coll_cell_h, std::vector<INT>{0, 1});

    auto lambda_remove = [](auto target) {
      target->get_particle_group()->remove_particles(target);
    };

    auto lambda_marker = [](auto w) { return w[0] < 1e-12; };
    auto accessor = NP::Access::read(NP::Sym<REAL>("WEIGHT"));
    auto test_removal_wrapper = std::make_shared<TransformationWrapper>(
        std::vector<std::shared_ptr<MarkingStrategy>>{
            make_direct_marking_strategy("small", lambda_marker, accessor)},
        make_lambda_transformation_strategy("remove", lambda_remove));

    std::mt19937 rng_state(52234234);
    std::uniform_real_distribution<> rng_dist(0.0, 1.0);
    auto rng_lambda_sampler = [&]() -> REAL { return rng_dist(rng_state); };

    auto rng_function = std::make_shared<NP::HostRNGGenerationFunction<REAL>>(
        rng_lambda_sampler);
    // Mocking the species to test the correct reduced mass effects
    auto species_1 = Species("ION", 1.2, 0.0, 0);
    auto species_2 = Species("ION2", 2.0, 0.0, 1);

    auto rng_lambda = [&]() -> REAL { return rng_val; };

    auto rng_kernel = NP::host_atomic_block_kernel_rng<REAL>(rng_lambda, 1);
    auto spec = std::make_shared<SWPMDSMCSpecification>(rng_kernel);
    auto controller = SWPMReactionController(
        species_1.get_id(), species_2.get_id(), spec, rng_function, cc_manager,
        std::vector<std::shared_ptr<TransformationWrapper>>{
            test_removal_wrapper},
        std::vector<std::shared_ptr<TransformationWrapper>>{
            test_removal_wrapper});

    auto cs_data =
        CSPairData<2, ConstantCrossSection>(ConstantCrossSection(0.0061, 1.0));

    auto rng_lambda_hs = [&]() -> REAL { return 0.125; };

    auto rng_kernel_hs =
        NP::host_atomic_block_kernel_rng<REAL>(rng_lambda_hs, 1);
    auto hs_scattering_data =
        HSScatteringData<2>(species_1, species_2, rng_kernel_hs);
    auto pair_data_calculator = PairDataCalculator(hs_scattering_data);

    auto scattering_kernels = PairScatteringKernels<2>();

    auto swpm_reaction = std::make_shared<
        SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                     decltype(pair_data_calculator)>>(
        A->sycl_target,
        std::array<int, 2>{static_cast<int>(species_1.get_id()),
                           static_cast<int>(species_2.get_id())},
        std::array<int, 2>{2, 3}, cs_data, scattering_kernels,
        pair_data_calculator);

    EXPECT_NO_THROW(controller.add_reaction(swpm_reaction));

    if (std::getenv("TEST_NESOASSERT") != nullptr) {
      EXPECT_THROW(controller.add_reaction(nullptr), std::logic_error);

      auto swapped_reaction = std::make_shared<
          SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                       decltype(pair_data_calculator)>>(
          A->sycl_target,
          std::array<int, 2>{static_cast<int>(species_2.get_id()),
                             static_cast<int>(species_1.get_id())},
          std::array<int, 2>{2, 3}, cs_data, scattering_kernels,
          pair_data_calculator);
      EXPECT_THROW(controller.add_reaction(swapped_reaction), std::logic_error);

      auto wrong_species_reaction = std::make_shared<
          SWPMReaction<2, decltype(cs_data), decltype(scattering_kernels),
                       decltype(pair_data_calculator)>>(
          A->sycl_target,
          std::array<int, 2>{static_cast<int>(species_1.get_id()), 99},
          std::array<int, 2>{2, 3}, cs_data, scattering_kernels,
          pair_data_calculator);
      EXPECT_THROW(controller.add_reaction(wrong_species_reaction),
                   std::logic_error);

      EXPECT_THROW(controller.set_cell_block_size(0), std::logic_error);
      EXPECT_THROW(controller.set_max_particles_per_cell(0), std::logic_error);
      controller.set_cell_block_size(2);
      EXPECT_THROW(controller.set_max_particles_per_cell(
                       std::numeric_limits<size_t>::max()),
                   std::logic_error);
      controller.set_cell_block_size(256);
    }

    controller.apply(A, dt);
    controller.apply(A, dt);

    return A;
  };

  auto A = test_rng_lambda(0.1, 0.1);
  int cell_count = A->domain->mesh->get_cell_count();
  auto child_subgroup = NP::particle_sub_group(
      A, [](auto IS) { return IS[0] == 2; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  // We expect 6-7 pairs per cell in the first step
  // 50 * 50 (particles) *  0.0061 (sigma_v) * 1.0 (q_hat) / 0.25
  // (volume)
  // We expect 9-10 pairs per cell in the second step
  // (44 or 43) * (44 or 43) (particles) *  0.0061 (sigma_v now updated)
  // * 1.0 (q_hat) / 0.25 (volume)
  ASSERT_GE(child_subgroup->get_npart_local(), 15 * cell_count);
  ASSERT_LE(child_subgroup->get_npart_local(), 17 * cell_count);
}

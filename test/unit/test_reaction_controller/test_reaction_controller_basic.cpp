#include "../include/mock_particle_group.hpp"
#include "../include/mock_reactions.hpp"
#include "../include/test_common.hpp"
#include "../include/test_reaction_controller_functors.hpp"
#include <limits>
#include <memory>
#include <utility>

using namespace VANTAGE::Reactions;

TEST(ReactionController, single_reaction_multi_apply) {
  const int N_total = 1600;

  auto particle_group = create_test_particle_group(N_total);

  auto cell_count = particle_group->domain->mesh->get_cell_count();

  auto child_transform =
      make_transformation_strategy<MergeTransformationStrategy<2>>();

  auto test_wrapper = std::make_shared<TransformationWrapper>(child_transform);
  auto reaction_controller = ReactionController(test_wrapper);
  reaction_controller.set_cell_block_size(3); // Include a partial final block.
  REAL test_rate = 5.0;

  const INT num_products_per_parent = 1;

  auto test_reaction = TestReaction<num_products_per_parent>(
      particle_group->sycl_target, test_rate, 0,
      std::array<int, num_products_per_parent>{1});

  reaction_controller.add_reaction(
      std::make_shared<TestReaction<num_products_per_parent>>(test_reaction));

  auto merged_group =
      particle_sub_group(particle_group, InternalStateEquals(1),
                         NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));

  auto reduction = std::make_shared<NP::CellDatConst<REAL>>(
      particle_group->sycl_target, cell_count, 1, 1);

  particle_loop(particle_group, WeightReducer{},
                NP::Access::read(NP::Sym<REAL>("WEIGHT")),
                NP::Access::add(reduction))
      ->execute();

  reaction_controller.apply(particle_group, 0.01);

  auto reduction_after = std::make_shared<NP::CellDatConst<REAL>>(
      particle_group->sycl_target, cell_count, 1, 1);

  particle_loop(particle_group, WeightReducer{},
                NP::Access::read(NP::Sym<REAL>("WEIGHT")),
                NP::Access::add(reduction_after))
      ->execute();

  for (int icell = 0; icell < cell_count; icell++) {
    SCOPED_TRACE(::testing::Message() << "icell = " << icell);
    EXPECT_EQ(merged_group->get_npart_cell(icell), 2);

    // Result can be out by as much as ULP>10 so EXPECT_DOUBLE_EQ is not
    // appropriate.
    EXPECT_NEAR(reduction_after->get_cell(icell)->at(0, 0),
                reduction->get_cell(icell)->at(0, 0), 1e-12);
  }

  // With a wider size_t, narrowing this step to int would produce 3 and
  // repeatedly process overlapping ranges instead of one whole-mesh block.
  const size_t wide_block =
      size_t{std::numeric_limits<unsigned int>::max()} + 4;
  reaction_controller.set_cell_block_size(wide_block);
  reaction_controller.apply(particle_group, 0.01);

  for (int icell = 0; icell < cell_count; icell++) {
    SCOPED_TRACE(::testing::Message() << "icell = " << icell);
    EXPECT_EQ(merged_group->get_npart_cell(icell), 4);

    // Result can be out by as much as ULP>10 so EXPECT_DOUBLE_EQ is not
    // appropriate.
    EXPECT_NEAR(reduction_after->get_cell(icell)->at(0, 0),
                reduction->get_cell(icell)->at(0, 0), 1e-12);
  }

  // check that the TOT_REACTION_RATE buffer has been flushed between
  // applications
  auto parent_subgroup =
      particle_sub_group(particle_group, InternalStateEquals(0),
                         NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));

  auto test_la = std::make_shared<NP::LocalArray<REAL>>(
      particle_group->sycl_target, parent_subgroup->get_npart_local(), 0);
  auto loop = particle_loop(
      "check_rate", parent_subgroup,
      [=](auto tot_reaction_rate, auto la, auto index) {
        auto idx = index.get_loop_linear_index();
        la.at(idx) = tot_reaction_rate[0];
      },
      NP::Access::read(NP::Sym<REAL>("TOT_REACTION_RATE")),
      NP::Access::write(test_la), NP::Access::read(NP::ParticleLoopIndex()));
  loop->execute();
  auto test_vec = test_la->get();
  for (auto rate : test_vec) {

    EXPECT_DOUBLE_EQ(rate, 5.0); //, 1e-12);
  }

  if (std::getenv("TEST_NESOASSERT") != nullptr) {
    EXPECT_THROW(reaction_controller.add_reaction(nullptr), std::logic_error);

    struct InspectableReaction : TestReaction<1> {
      std::vector<int> in_states;
      InspectableReaction(NP::SYCLTargetSharedPtr sycl_target,
                          std::vector<int> in_states)
          : TestReaction<1>(sycl_target, 1.0, 0, std::array<int, 1>{1}),
            in_states(std::move(in_states)) {}
      std::vector<int> get_in_states() override { return this->in_states; }
      size_t max_buffer_size() { return this->get_max_buffer_size(); }
    };
    EXPECT_THROW(
        reaction_controller.add_reaction(std::make_shared<InspectableReaction>(
            particle_group->sycl_target, std::vector<int>{})),
        std::logic_error);
    EXPECT_THROW(
        reaction_controller.add_reaction(std::make_shared<InspectableReaction>(
            particle_group->sycl_target, std::vector<int>{0, 1})),
        std::logic_error);

    auto valid_reaction = std::make_shared<InspectableReaction>(
        particle_group->sycl_target, std::vector<int>{0});
    EXPECT_NO_THROW(reaction_controller.add_reaction(valid_reaction));

    EXPECT_THROW(reaction_controller.set_cell_block_size(0), std::logic_error);
    EXPECT_THROW(reaction_controller.set_max_particles_per_cell(0),
                 std::logic_error);
    reaction_controller.set_cell_block_size(2);
    EXPECT_THROW(reaction_controller.set_max_particles_per_cell(
                     std::numeric_limits<size_t>::max()),
                 std::logic_error);
    EXPECT_NO_THROW(reaction_controller.set_max_particles_per_cell(3));
    EXPECT_EQ(valid_reaction->max_buffer_size(), 6u);
    EXPECT_THROW(reaction_controller.set_cell_block_size(
                     std::numeric_limits<size_t>::max()),
                 std::logic_error);
    EXPECT_EQ(valid_reaction->max_buffer_size(), 6u);
  }

  particle_group->sycl_target->free();
  particle_group->domain->mesh->free();
}

#include "../include/mock_particle_group.hpp"
#include "../include/mock_reactions.hpp"
#include "../include/test_common.hpp"

using namespace VANTAGE::Reactions;

TEST(LinearReactionBase, split_group_single_reaction) {
  const int N_total = 100;

  auto particle_group = create_test_particle_group(N_total);
  auto loop = particle_loop(
      "set_internal_state", particle_group,
      [=](auto internal_state) { internal_state[0] = 2; },
      NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")));

  auto particle_group_2 = create_test_particle_group(N_total);
  auto loop2 = particle_loop(
      "set_internal_state2", particle_group_2,
      [=](auto internal_state) { internal_state[0] = 3; },
      NP::Access::write(NP::Sym<INT>("INTERNAL_STATE")));

  loop->execute();
  loop2->execute();

  particle_group->add_particles_local(particle_group_2);

  auto test_reaction1 =
      TestReaction<0>(particle_group->sycl_target, 1, 2, std::array<int, 0>{});

  auto test_reaction2 =
      TestReaction<1>(particle_group->sycl_target, 2, 3, std::array<int, 1>{4});

  std::vector<std::shared_ptr<AbstractReaction>> reactions = {
      std::make_shared<TestReaction<0>>(test_reaction1),
      std::make_shared<TestReaction<1>>(test_reaction2)};
  std::vector<std::shared_ptr<NP::ParticleSubGroup>> subgroups;

  auto parent_particles = std::make_shared<NP::ParticleGroup>(
      particle_group->domain, particle_group->get_particle_spec(),
      particle_group->sycl_target);

  auto descendant_particles = std::make_shared<NP::ParticleGroup>(
      particle_group->domain, particle_group->get_particle_spec(),
      particle_group->sycl_target);

  int cell_count = particle_group->domain->mesh->get_cell_count();
  int num_reactions = static_cast<int>(reactions.size());
  for (int i = 0; i < cell_count; i++) {
    auto position = particle_group->get_cell(NP::Sym<REAL>("POSITION"), i);
    const int nrow = position->nrow;

    for (int reaction = 0; reaction < num_reactions; reaction++) {
      auto particle_subgroup = particle_sub_group(
          particle_group, [=](auto i) { return i[0] == reaction + 2; },
          NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
      subgroups.push_back(particle_subgroup);
    }

    for (int reaction = 0; reaction < num_reactions; reaction++) {
      reactions[reaction]->calculate_rates(subgroups[reaction], i, i + 1);
    }

    for (int reaction = 0; reaction < num_reactions; reaction++) {
      reactions[reaction]->apply(subgroups[reaction], i, i + 1, 0.1,
                                 descendant_particles);
    }

    auto internal_state =
        particle_group->get_cell(NP::Sym<INT>("INTERNAL_STATE"), i);
    auto weight = particle_group->get_cell(NP::Sym<REAL>("WEIGHT"), i);

    for (int rowx = 0; rowx < nrow; rowx++) {
      if (internal_state->at(rowx, 0) == 2) {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 0.9);
      } else if (internal_state->at(rowx, 0) == 3) {
        EXPECT_DOUBLE_EQ(weight->at(rowx, 0), 0.8);
      }
    }
  }

  if (std::getenv("TEST_NESOASSERT") != nullptr) {
    EXPECT_THROW(reactions[0]->apply(subgroups[0], 0, 1, 0.1, nullptr),
                 std::logic_error);
    EXPECT_THROW(reactions[0]->apply(subgroups[0], 0, 1, 0.1, particle_group_2),
                 std::logic_error);
  }

  particle_group->sycl_target->free();
  particle_group->domain->mesh->free();
  particle_group_2->sycl_target->free();
  particle_group_2->domain->mesh->free();
}

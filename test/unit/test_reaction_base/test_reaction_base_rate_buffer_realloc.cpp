#include "../include/mock_particle_group.hpp"
#include "../include/mock_reactions.hpp"
#include "../include/test_common.hpp"

using namespace VANTAGE::Reactions;

TEST(LinearReactionBase, device_rate_buffer_reallocation) {
  auto particle_group = create_test_particle_group(1600);

  struct TestDeviceRateBufferReaction
      : public LinearReactionBase<0, FixedRateData, IoniseReactionKernels<2>,
                                  DataCalculator<FixedRateData>> {

    TestDeviceRateBufferReaction(NP::ParticleGroupSharedPtr particle_group)
        : LinearReactionBase<0, FixedRateData, IoniseReactionKernels<2>,
                             DataCalculator<FixedRateData>>(
              particle_group->sycl_target, 0, std::array<int, 0>{},
              FixedRateData(1),
              IoniseReactionKernels<2>(Species("ION", 1.0, 1.0, 0),
                                       Species("ELECTRON"),
                                       Species("ELECTRON")),
              DataCalculator<FixedRateData>(FixedRateData(1))) {}

    using AbstractReaction::get_device_rate_buffer;
    using AbstractReaction::get_device_weight_buffer;
  };

  auto test_reaction = TestDeviceRateBufferReaction(particle_group);
  auto empty_subgroup = particle_sub_group(
      particle_group, [=](auto istate) { return istate[0] == 99; },
      NP::Access::read(NP::Sym<INT>("INTERNAL_STATE")));
  test_reaction.calculate_rates(empty_subgroup, 0, 1);
  test_reaction.apply(empty_subgroup, 0, 1, 0.25, particle_group);
  EXPECT_EQ(test_reaction.get_device_rate_buffer()->size, 0u);
  EXPECT_EQ(test_reaction.get_device_weight_buffer()->size, 0u);

  // Starting particle number in cell #0: 100
  test_reaction.blockwise_flush_buffer(particle_sub_group(particle_group), 0,
                                       1);
  EXPECT_EQ(test_reaction.get_device_rate_buffer()->size, 200u);
  EXPECT_EQ(test_reaction.get_device_weight_buffer()->size, 200u);

  // Subtract 70 particles
  std::vector<INT> cells;
  std::vector<INT> layers;
  cells.reserve(70);
  layers.reserve(70);

  for (int i = 0; i < 70; i++) {
    cells.push_back(0);
    layers.push_back(i);
  }

  particle_group->remove_particles(cells.size(), cells, layers);

  // Check resize of device_rate_buffer and device_weight_buffer to
  // n_part_cell*2 = 60
  test_reaction.blockwise_flush_buffer(particle_sub_group(particle_group), 0,
                                       1);
  EXPECT_EQ(test_reaction.get_device_rate_buffer()->size, 60u);
  EXPECT_EQ(test_reaction.get_device_weight_buffer()->size, 60u);

  particle_group->sycl_target->free();
  particle_group->domain->mesh->free();
}

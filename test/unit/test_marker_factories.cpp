#include "include/mock_particle_group_marking.hpp"
#include "include/test_common.hpp"

using namespace VANTAGE::Reactions;

TEST(MarkerFactories, comparison_markers_select_expected_particles) {
  const int N_total = 1000;

  auto particle_group = create_test_particle_group_marking(N_total);

  // In this test group, half the particles have weight 0.2 and ID 1, and the
  // other half have weight 1.0 and ID 2. All particles have
  // MOCK_SOURCE2D = (0.1, 0.2).
  const auto n_local = particle_group->get_npart_local();
  const auto n_half = n_local / 2;

  auto count = [&](std::shared_ptr<MarkingStrategy> marker) {
    auto sub_group = NP::particle_sub_group(particle_group);
    return marker->make_marker_subgroup(sub_group)->get_npart_local();
  };

  // Thresholds sit on data values, so each assertion fails for any wrong
  // functor wiring in the corresponding factory
  EXPECT_EQ(count(make_less_than_marker(NP::Sym<REAL>("WEIGHT"), REAL{0.2})),
            0);
  EXPECT_EQ(
      count(make_less_than_or_equal_marker(NP::Sym<REAL>("WEIGHT"), REAL{0.2})),
      n_half);
  EXPECT_EQ(count(make_greater_than_marker(NP::Sym<REAL>("WEIGHT"), REAL{0.2})),
            n_half);
  EXPECT_EQ(count(make_greater_than_or_equal_marker(NP::Sym<REAL>("WEIGHT"),
                                                    REAL{1.0})),
            n_half);
  EXPECT_EQ(count(make_equal_to_marker(NP::Sym<INT>("ID"), 2)), n_half);
  EXPECT_EQ(count(make_not_equal_to_marker(NP::Sym<INT>("ID"), 2)), n_half);

  // Component selection on a vector property
  EXPECT_EQ(count(make_greater_than_marker(NP::Sym<REAL>("MOCK_SOURCE2D"),
                                           REAL{0.15}, 1)),
            n_local);
  EXPECT_EQ(count(make_greater_than_marker(NP::Sym<REAL>("MOCK_SOURCE2D"),
                                           REAL{0.15}, 0)),
            0);

  // Property vs property: MOCK_SOURCE1D is constant 0.5 for all particles,
  // so only the weight-1.0 half compares greater, and only the weight-0.2
  // half compares less-than-or-equal
  EXPECT_EQ(count(make_greater_than_marker(NP::Sym<REAL>("WEIGHT"),
                                           NP::Sym<REAL>("MOCK_SOURCE1D"))),
            n_half);
  EXPECT_EQ(count(make_less_than_or_equal_marker(
                NP::Sym<REAL>("WEIGHT"), NP::Sym<REAL>("MOCK_SOURCE1D"))),
            n_half);

  // The profiling name derives from the comparison and the property
  EXPECT_EQ(make_less_than_marker(NP::Sym<REAL>("WEIGHT"), REAL{0.5})
                ->get_profiling_name(),
            "less_than:WEIGHT");
  EXPECT_EQ(make_greater_than_marker(NP::Sym<REAL>("WEIGHT"),
                                     NP::Sym<REAL>("MOCK_SOURCE1D"))
                ->get_profiling_name(),
            "greater_than:WEIGHT:MOCK_SOURCE1D");

  particle_group->sycl_target->free();
  particle_group->domain->mesh->free();
}

#include "../../include/reactions_lib/reaction_data/one_way_maxwellian_flux_sampler.hpp"

namespace VANTAGE::Reactions {

template class OneWayMaxwellianFluxSampler<true>;
template class OneWayMaxwellianFluxSampler<false>;

} // namespace VANTAGE::Reactions

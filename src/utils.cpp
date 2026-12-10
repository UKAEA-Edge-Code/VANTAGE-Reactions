#include "../include/reactions_lib/utils.hpp"

namespace VANTAGE::Reactions::utils {

size_t select_reaction_buffer_capacity(size_t current_size,
                                       size_t requested_size, size_t max_size) {
  NESOASSERT(requested_size <= max_size,
             "Requested reaction buffer size exceeds the maximum reaction "
             "buffer size.");
  const size_t target_resized_capacity =
      (requested_size <= max_size / 2) ? (requested_size * 2) : max_size;
  if (requested_size > current_size || requested_size < (current_size / 4)) {
    return target_resized_capacity;
  }
  return (current_size > max_size) ? max_size : current_size;
}

} // namespace VANTAGE::Reactions::utils

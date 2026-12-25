// leo_route_scatter: what the sorted MoE path needs of the routes sorted by expert, in one pass (Leo's own kernel).
//
// order u32 [R] (the stable argsort of ids), ids u32 [R] and route_weights f32 [R] in token-major route order, K
// routes per token -> inverse u32 [R] (inverse[order[i]] = i: order is a permutation, so every element is written
// once), and per sorted route its token u32 [R], expert u32 [R] and weight f32 [R]. One thread per route.
const uint i = thread_position_in_grid.x;
const uint r = order[i];
inverse[r] = i;
token[i] = r / uint(K);
expert[i] = ids[r];
weight[i] = route_weights[r];

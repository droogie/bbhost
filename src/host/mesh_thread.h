#pragma once

// The thread beside the draws, bb-meshes, that makes what they ask for once and can do without until it is there
// (host/mesh_thread.cpp): a vertex stage's recipe (host/recipe_table.h), a mesh cut into runs (host/mesh_table.h). Until then the
// draw goes to the GPU whole.

namespace mesh_thread {

// Any thread: work(with) there, in the order asked. It is made with the first.
void later(void (*work)(void*), void* with);
// Waits until all asked for has been done (tests).
void settle();

}  // namespace mesh_thread

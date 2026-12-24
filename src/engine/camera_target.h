#pragma once

// Registered before the game starts; queried without retaining actor pointers.
namespace camera_target {
using Callback = void* (*)(void*, void*);
inline Callback callback = nullptr;
inline void* context = nullptr;

inline bool register_callback(Callback fn, void* user) {
    if (!fn || callback) return false;
    context = user;
    callback = fn;
    return true;
}

// Taken away again: one of a plugin that is not to be loaded.
inline void drop() { callback = nullptr; }

inline void* get(void* character) {
    return character && callback ? callback(character, context) : nullptr;
}
}  // namespace camera_target

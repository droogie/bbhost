#pragma once

// The scene renderer's switches that bbhost turns while the game runs.
//
// The renderer that draws a view of the world (GXSR::GXSceneContext) keeps a
// byte for each of its effects from +0x2968 on and asks them in every view;
// the debug menu's "Enable ..." rows are the same bytes. Its set-up
// (sub_26c39f0) makes an effect's targets where the renderer's capabilities
// (+0x48) hold the effect's bit, and turns the effect on beside them. Three of
// the switches follow a setting, and one is held off:
//
//   +0x2975 skin lighting (the menu's SSS): the light on skin, spread by two
//           blurs before it is laid over the picture
//   +0x2974 screen space reflections
//   +0x296e the shadows of dynamic lights
//   +0x2977 the water interaction (Water Vertex Interaction), held off: waves
//           on a height map of the water around the camera. The game gets none
//           onto it - what pushes the water goes to the surfaces whose box it
//           touches, and every surface is registered with an empty one - and
//           a surface draws a height of 0 as it draws no map at all
//           (docs/rendering.md)
//
// The reflections are the odd one: the set-up makes their targets, and nothing
// in the game but the debug menu turns them on. They read the half- and
// quarter-size depths, which a renderer without the effects that need them has
// not (+0x296f says whether they were made).
//
// While its setting is off a switch is cleared before every view: a set-up
// run again for another resolution turns it back on. When the setting comes
// back on, each renderer is given the switch once, as the game has it there;
// nothing writes it after that, so the debug menu's rows keep what they set.
//
// The rules are here, apart from the hook that runs them
// (engine/graphics_patch.cpp render_view_hook), so that
// tests/renderer_switches_test.cpp checks them without the game.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace renderer_switches {

enum Switch : unsigned { kSkinLighting, kReflections, kLightShadows, kWaterInteraction, kSwitches };

struct Place {
    std::size_t at;            // the switch in the renderer
    std::uint64_t capability;  // the bit its targets are made under, 0 for none
};
constexpr Place kPlaces[kSwitches] = {
    {0x2975, 0x400000},  // turned on at 0x26c4c68
    {0x2974, 0x800},     // nowhere; the targets at 0x26c427a
    {0x296e, 0},         // by the constructor, at 0x26c2532
    {0x2977, 0x10000},   // at 0x26c4fd0
};
constexpr std::size_t kCapabilitiesAt = 0x48, kSmallDepthsMade = 0x296f;
// A renderer whose capabilities ask for one makes a second at half its size
// (0x26c517a), with no shadows of dynamic lights (0x26c5266): the maker's
// +0x120, and in the second the maker at +0x1b90.
constexpr std::size_t kHalfSizeOne = 0x120, kMaker = 0x1b90;

// The value the game gives a switch in this renderer; the reflections': whether
// this renderer has what they need.
inline std::uint8_t own(const std::uint8_t* renderer, Switch s) {
    std::uint64_t capabilities = 0;
    std::memcpy(&capabilities, renderer + kCapabilitiesAt, sizeof(capabilities));
    if (kPlaces[s].capability && !(capabilities & kPlaces[s].capability)) return 0;
    if (s == kReflections) return renderer[kSmallDepthsMade] != 0;
    if (s == kLightShadows) {
        const std::uint8_t *maker = nullptr, *half = nullptr;
        std::memcpy(&maker, renderer + kMaker, sizeof(maker));
        if (maker) std::memcpy(&half, maker + kHalfSizeOne, sizeof(half));
        return half != renderer;
    }
    return 1;
}

class Switches {
public:
    // What the settings say, all four each time (the settings' listener).
    void want(const bool (&on)[kSwitches]) {
        std::uint32_t off = 0;
        for (unsigned s = 0; s < kSwitches; ++s) off |= on[s] ? 0u : 1u << s;
        const std::uint32_t was = off_.exchange(off, std::memory_order_acq_rel);
        for (unsigned s = 0; s < kSwitches; ++s) {
            if ((was & ~off) >> s & 1) turned_on_[s].fetch_add(1, std::memory_order_release);
        }
    }

    // Before each view, on the render thread.
    void view(std::uint8_t* renderer) {
        const std::uint32_t off = off_.load(std::memory_order_acquire);
        for (unsigned s = 0; s < kSwitches; ++s) {
            if (off >> s & 1) {
                renderer[kPlaces[s].at] = 0;
                continue;
            }
            const std::uint32_t times = turned_on_[s].load(std::memory_order_acquire);
            if (!times) continue;  // never off: it is as the game has it
            Given& g = given(renderer);
            if (g.times[s] == times) continue;
            renderer[kPlaces[s].at] = own(renderer, static_cast<Switch>(s));
            g.times[s] = times;
        }
    }

    // A renderer was constructed there, perhaps where another stood: it has
    // the constructor's switches (the render thread, before its first view).
    void made(const std::uint8_t* renderer) {
        for (Given& g : given_) {
            if (g.renderer == renderer) g = Given{};
        }
    }

private:
    // The renderers given their switches back, and how often each switch had
    // been turned on by then. Two or three live at a time, but one that went
    // keeps its slot: with none free the oldest goes, and a renderer that
    // loses its own is only given its switches once more.
    struct Given {
        const std::uint8_t* renderer;
        std::uint32_t times[kSwitches];
    };
    Given& given(const std::uint8_t* renderer) {
        Given* slot = nullptr;
        for (Given& g : given_) {
            if (g.renderer == renderer) return g;
            if (!g.renderer && !slot) slot = &g;
        }
        if (!slot) slot = &given_[next_++ % (sizeof(given_) / sizeof(given_[0]))];
        *slot = Given{};
        slot->renderer = renderer;
        return *slot;
    }

    std::atomic<std::uint32_t> off_{1u << kReflections | 1u << kWaterInteraction};  // a bit each; as the settings come
    std::atomic<std::uint32_t> turned_on_[kSwitches] = {};
    Given given_[16] = {};
    unsigned next_ = 0;
};

}  // namespace renderer_switches

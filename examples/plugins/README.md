# Example plugins

Plugins that show bbhost's plugin API at work, for anyone writing their own.
They are examples, not mods. bbhost's build compiles them beside bbhost
(`build/hello.so`, `build/shader_tint.so`, `build/render_probe.so`, or `.dll`
on Windows), never into `build/plugins/`, and no package carries them. So no
run lists or loads one until you copy it into a `plugins/` folder yourself.

| Example | What it shows | API |
|---|---|---|
| [`hello/`](hello/hello.c) | The basics, in C. It logs a config value, reads the game's image once it is loaded, hooks one of the game's functions and counts frames. It reads a param by the game's own name, then the character's level, echoes and an event flag, the world's flag changes, and where the player and the camera are. | 1-5 |
| [`frame_points/`](frame_points/frame_points.cpp) | The main loop's points, in C++ with `bbhost/sdk.hpp`. It registers `on_task` before and after every task group and logs what one frame was made of: the groups in their order, what each took, and in which of them the other callbacks came. | 32 |
| [`script_lines/`](script_lines/script_lines.cpp) | Lines of the game's scripts, in C++ with `bbhost/sdk.hpp`. It gives event scripts instructions (a banner, the game slowed over a few seconds, lines left out by chance) and conditions (the time of day, standing still), and talk scripts a function and a command. Scripts have to use them. | 32 |
| [`own_time/`](own_time/own_time.cpp) | A character's own time, in C++ with `bbhost/sdk.hpp`. With `on_chr_update` it gives everybody but the player, or the characters of one model, a speed of their own, or lets their time pass only while the player moves. | 33 |
| [`shader_tint/`](shader_tint/shader_tint.c) | Shader overrides. It takes one of the game's shaders' own HLSL (`shader_source`), patches it and hands it back (`shader_override`), turns it on and off while the game runs, and pulses its strength through the plugin's shader data. | 27 |
| [`render_probe/`](render_probe/render_probe.cpp) | Render hooks, in C++ with only Vulkan's headers. It uses `frame_info`, `on_render` before and after the upscale with the motion, and `aa_claim`, and checks each of them on the GPU. | 27 |

[`docs/plugins.md`](../../docs/plugins.md) is the guide to the API, and
[`include/bbhost_plugin.h`](../../include/bbhost_plugin.h) is the API itself.

## Building and trying one

`hello`, `frame_points`, `script_lines` and `own_time` build with bbhost. Build
the others by their targets:

```sh
cmake --build build --target shader_tint_probe render_probe
```

A plugin needs only the header, so you can also build it on its own; the
compiler lines are in [`docs/plugins.md`](../../docs/plugins.md#a-first-plugin).

To try one, copy it into `plugins/` next to bbhost or into `<data>/plugins`.
`hello`, `frame_points`, `script_lines` and `own_time` load at the next start.
`shader_tint` and `render_probe` are opt-in, so they also need turning on in
`bbhost.toml`:

```toml
[plugins]
shader_tint = true
```

The options each one takes are in the comment at the top of its source.
